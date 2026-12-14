// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements faithful fine-tuning datasets built from
// verified agent trials, with every exclusion accounted for, for its
// clients. If your team needs expertise in agent training data, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The supervised projection of verified successes: each admitted trial's
//! recorded model calls (or its trajectory, `portable-sft`) as one record,
//! hints and fork guidance taken out, bounded per task and by the target's
//! block, split by whole groups, every exclusion kept with its reason.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::json;
use splinter_core::factory::product::{DatasetProduct, TrialResult, WaterfallStep, DATASET_SCHEMA};
use splinter_data::{
    native_record, portable_record, Objective, Record, RecordBody, RecordMetadata, TrialSource,
};
use splinter_store::factory::products::Staging;

use super::super::corpus::{policy_calls, CALL_LOG};
use super::super::{io, stage_error, write_json, Factory, RunError};
use super::records::{
    file_ref, write_records, write_rows, RecordFiles, TRAIN_FILE, VALIDATION_FILE,
};
use super::{
    composition, control, group_of, held_out, provenance, remove_reasoning, report, selection,
    supervision, Accepted, Dataset, Excluded, COMPOSITION_FILE, TRAJECTORY,
};
use crate::ops::{Continued, Control, Supervise};
use crate::plan::PlannedStage;
use crate::view::{read_trials, DATASET_FILE};

/// A trial's record, the actions it supervises, their tools, the calls
/// answered with an error, and its trace's agent steps.
type Projection = (
    Record,
    usize,
    Vec<String>,
    BTreeSet<String>,
    provenance::StepIndex,
);

/// An admitted trial projected as its record.
pub(super) struct Admitted {
    /// The attempt stage that made it.
    pub(super) source: String,
    pub(super) trial: TrialResult,
    pub(super) record: Record,
    /// The actions the record supervises.
    pub(super) actions: usize,
    /// The actions the trial took, supervised or not.
    pub(super) taken: usize,
    /// The tools the supervised actions call, in order.
    pub(super) tools: Vec<String>,
    /// The agent steps of the trial's trace, which name the step each
    /// supervised message renders.
    pub(super) steps: provenance::StepIndex,
}

/// The record of one admitted trial under `projection`, or why it has none.
fn project(
    view: &Path,
    trial: &TrialResult,
    projection: &str,
) -> Result<Projection, (String, String)> {
    let dir = view.join(&trial.native_dir);
    let trace = std::fs::read(dir.join(TRAJECTORY))
        .map_err(|e| ("no_trajectory".to_owned(), format!("{TRAJECTORY}: {e}")))?;
    let trajectory: atif::Trajectory =
        serde_json::from_slice(&trace).map_err(|e| ("invalid_trace".to_owned(), e.to_string()))?;
    let projected = if projection == "portable-sft" {
        portable_record(&trajectory)
    } else {
        let log = std::fs::read(dir.join(CALL_LOG))
            .map_err(|e| ("no_native_calls".to_owned(), format!("{CALL_LOG}: {e}")))?;
        let policy = policy_calls(&log).map_err(|e| ("calls_unreadable".to_owned(), e))?;
        native_record(&trajectory, &policy)
    };
    let native = projected.map_err(|e| ("unprojectable".to_owned(), e.to_string()))?;
    let mut metadata = RecordMetadata::of(projection, Objective::Sft);
    metadata.group = Some(trial.task.clone());
    Ok((
        Record {
            body: native.record,
            metadata,
        },
        native.actions,
        native.tools,
        native.failed_calls,
        provenance::StepIndex::of(&trajectory),
    ))
}

/// The trials the dataset's review file rejects, by target and trace
/// digest, each with the reviewer's note; none when it reads no review file. The file is read
/// from the task repository and must be the one the run pinned.
fn rejected_in_review(
    factory: &Factory<'_>,
    dataset: &Dataset,
) -> Result<BTreeMap<(String, String), String>, String> {
    let Some((path, pinned)) = &dataset.reviews else {
        return Ok(BTreeMap::new());
    };
    let file = factory.resolved.repository.join(path);
    let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    if &splinter_core::digest::Digest::of(&bytes) != pinned {
        return Err(format!(
            "{path} changed since the run pinned it; resolve the recipe again to read the new decisions"
        ));
    }
    Ok(crate::review::rejected_trials(&String::from_utf8_lossy(
        &bytes,
    )))
}

/// The first message of `body` that holds a tool call whose arguments are
/// not JSON: a call the model wrote so and the agent sent back as written.
fn unreadable_call(body: &RecordBody) -> Option<usize> {
    let RecordBody::Chat { messages, .. } = body else {
        return None;
    };
    messages.iter().position(|m| {
        m.tool_calls.iter().any(|call| {
            serde_json::from_str::<serde_json::Value>(&call.function.arguments).is_err()
        })
    })
}

/// How many tasks the sources' passes were offered: the tasks of every
/// `tasks.pin` stage feeding them, each once.
fn tasks_offered(factory: &Factory<'_>, sources: &[String]) -> usize {
    let pins: std::collections::BTreeSet<&str> = sources
        .iter()
        .filter_map(|s| factory.resolved.plan.stage(s))
        .filter_map(|s| s.source("tasks"))
        .collect();
    pins.iter()
        .filter_map(|p| factory.collection(p))
        .map(|c| c.collection.tasks.len())
        .sum()
}

/// The `sft` dataset of `dataset`'s attempt stages, written into `staging`.
#[allow(clippy::too_many_lines)]
pub(super) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    staging: &Staging,
    dataset: &Dataset,
) -> Result<(), RunError> {
    let (mut raw, mut successes) = (0u64, 0u64);
    let mut projected: Vec<Admitted> = Vec::new();
    let mut failed_masked = 0u64;
    let mut excluded: Vec<Excluded> = Vec::new();
    let mut sources = Vec::new();
    let admitted_tasks: Option<BTreeSet<String>> = match &dataset.tasks {
        Some(pin) => Some(
            crate::view::tasks_of(&factory.view(pin))?
                .tasks
                .into_iter()
                .map(|t| t.id)
                .collect(),
        ),
        None => None,
    };
    // The tasks whose later steps, run on their own, solved them.
    let mut solved_alone: BTreeSet<String> = BTreeSet::new();
    for source in &dataset.solved_alone {
        sources.push(factory.product(source)?.1.digest());
        for trial in read_trials(&factory.view(source))? {
            let trial = trial?;
            if trial.verified_success() {
                solved_alone.insert(trial.task);
            }
        }
    }
    let rejected = rejected_in_review(factory, dataset).map_err(|e| stage_error(&stage.key, e))?;
    let mut in_tasks = 0u64;
    for source in &dataset.sources {
        sources.push(factory.product(source)?.1.digest());
        let view = factory.view(source);
        for trial in read_trials(&view)? {
            let trial = trial?;
            raw += 1;
            let exclude = |reason: String, detail: String| Excluded {
                pass: source.clone(),
                slot: trial.slot.to_string(),
                task: trial.task.clone(),
                reason,
                detail,
            };
            if let Some(tasks) = &admitted_tasks {
                if !tasks.contains(&trial.task) {
                    excluded.push(exclude(
                        "not_in_tasks".into(),
                        format!(
                            "{} is not a task of {}",
                            trial.task,
                            dataset.tasks.as_deref().unwrap_or_default()
                        ),
                    ));
                    continue;
                }
            }
            in_tasks += 1;
            let target =
                crate::review::trial_target(source, &trial.task, trial.slot.slot, trial.attempt);
            if let Some(note) = trial
                .trace
                .as_ref()
                .and_then(|t| rejected.get(&(target, t.digest.to_string())))
            {
                excluded.push(exclude("rejected_in_review".into(), note.clone()));
                continue;
            }
            if !trial.verified_success() {
                let status = serde_json::to_value(trial.grade.status)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned));
                let detail = trial
                    .grade
                    .cause
                    .as_ref()
                    .map(|c| c.message.clone())
                    .unwrap_or_else(|| {
                        format!(
                            "score {:?}, counted {}",
                            trial.grade.score, trial.grade.counted
                        )
                    });
                excluded.push(exclude(
                    format!("not_a_success:{}", status.unwrap_or_default()),
                    detail,
                ));
                continue;
            }
            successes += 1;
            let learned = project(&view, &trial, &dataset.projection).and_then(|mut found| {
                if let Some(at) = unreadable_call(&found.0.body) {
                    // The trainer reads every call's arguments as JSON and refuses a dataset
                    // that holds one it cannot read: the record is left out, not the dataset.
                    return Err((
                        "arguments_not_json".to_owned(),
                        format!("message {at} holds a tool call whose arguments are not JSON"),
                    ));
                }
                if let Some((hint, briefs)) = provenance::hint_of(factory, source) {
                    // Learned under the task's own instruction, from the
                    // tasks the run pinned.
                    let (instruction, shown) = crate::hint::material(
                        &provenance::pinned_view(factory, source).join(&trial.task),
                        &trial.task,
                        hint,
                        briefs.as_deref(),
                    )
                    .map_err(|e| ("hint_not_found".to_owned(), e))?;
                    crate::hint::unhint(&mut found.0.body, &instruction, hint, &shown)?;
                }
                if let Some(briefs) = provenance::fork_of(factory, source) {
                    // A continuation is learned without the turn it added.
                    let point = super::super::fork::fork_point(&briefs, &trial.task)
                        .map_err(|e| ("continuation_not_found".to_owned(), e))?;
                    super::super::fork::uncontinue(&mut found.0.body, &point.guidance)?;
                    if dataset.continued == Continued::Counterfactual {
                        if !solved_alone.contains(&trial.task) {
                            return Err((
                                "not_solved_alone".to_owned(),
                                "its steps after the correction were not shown to solve the task without the attempt before them".to_owned(),
                            ));
                        }
                        super::super::fork::counterfactual(&mut found.0.body)?;
                    }
                }
                Ok(found)
            });
            let learned = learned.and_then(|(record, taken, tools, failed, steps)| {
                if dataset.supervise == Supervise::All {
                    return Ok((record, taken, taken, tools, steps));
                }
                let (record, actions, masked) = supervision::productive(record, taken, &failed)?;
                failed_masked += masked as u64;
                let tools = supervision::supervised_tools(&record);
                Ok((record, actions, taken, tools, steps))
            });
            match learned {
                Ok((mut record, actions, taken, tools, steps)) => {
                    record.metadata.trial = Some(TrialSource {
                        pass: source.clone(),
                        slot: trial.slot.to_string(),
                        agent: trial.agent.name.clone(),
                        model: trial.model.clone(),
                        withheld: provenance::withheld(factory, source),
                        guided: trial.guided,
                        imported: trial.imported.clone(),
                        calibration: None,
                    });
                    projected.push(Admitted {
                        source: source.clone(),
                        trial,
                        record,
                        actions,
                        taken,
                        tools,
                        steps,
                    })
                }
                Err((reason, detail)) => excluded.push(exclude(reason, detail)),
            }
        }
    }
    let eligible = projected.len() as u64;
    let mut reasoning_removed = 0u64;
    if !dataset.thinking {
        reasoning_removed = remove_reasoning(projected.iter_mut().map(|a| &mut a.record));
    }
    if let (Some(limit), Some(trainer)) = (dataset.max_block, factory.services.trainer) {
        let lines: Vec<String> = projected
            .iter()
            .map(|a| splinter_data::dataset_line(Objective::Sft, &a.record))
            .collect::<Result<_, _>>()
            .map_err(|e| stage_error(&stage.key, e))?;
        let lengths = trainer
            .measure(&dataset.target, &lines)
            .map_err(|e| stage_error(&stage.key, e))?;
        let mut kept = Vec::new();
        for (admitted, tokens) in projected.into_iter().zip(lengths) {
            if tokens > limit {
                excluded.push(Excluded {
                    pass: admitted.source,
                    slot: admitted.trial.slot.to_string(),
                    task: admitted.trial.task.clone(),
                    reason: "longer_than_max_block".into(),
                    detail: format!(
                        "{tokens} tokens of {} where max_block is {limit}",
                        dataset.target
                    ),
                });
            } else {
                kept.push(admitted);
            }
        }
        projected = kept;
    }
    let mut waterfall_limited = None;
    if let Some((limit, prefer)) = dataset.per_task {
        projected =
            selection::limit_per_task(projected, limit, prefer, dataset.seed, &mut excluded);
        waterfall_limited = Some(projected.len() as u64);
    }
    if projected.is_empty() {
        let mut reasons: BTreeMap<&str, u64> = BTreeMap::new();
        for e in &excluded {
            *reasons.entry(e.reason.as_str()).or_default() += 1;
        }
        let first = excluded
            .iter()
            .find(|e| !e.reason.starts_with("not_a_success"))
            .map(|e| e.detail.as_str())
            .unwrap_or("");
        return Err(stage_error(
            &stage.key,
            format!("no trial of {raw} became a record; excluded: {reasons:?} {first}"),
        ));
    }
    // A record of the control keeps its own task (and so its side of the
    // split); only its request is another task's.
    let request_of = match dataset.control {
        Some(Control::ShuffledRequests) => Some(
            control::shuffle_requests(&mut projected, dataset.seed)
                .map_err(|e| stage_error(&stage.key, e))?,
        ),
        None => None,
    };
    let group_of = |trial: &TrialResult| group_of(factory, dataset, &trial.task);
    let groups: BTreeSet<String> = projected.iter().map(|a| group_of(&a.trial)).collect();
    let held = dataset
        .validation
        .as_ref()
        .map(|v| held_out(&groups, v.percent, dataset.seed))
        .unwrap_or_default();
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    let (mut accepted, mut supervision) = (Vec::new(), Vec::new());
    let mut tool_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut composition: BTreeMap<String, u64> = BTreeMap::new();
    let mut per_task: BTreeMap<String, u64> = BTreeMap::new();
    let mut supervised_actions = 0u64;
    for (
        at,
        Admitted {
            source,
            trial,
            record,
            actions,
            tools,
            steps,
            ..
        },
    ) in projected.iter().enumerate()
    {
        let split = if held.contains(&group_of(trial)) {
            "validation"
        } else {
            "train"
        };
        let line = splinter_data::dataset_line(Objective::Sft, record)
            .map_err(|e| stage_error(&stage.key, e))?;
        let target = if split == "train" {
            &mut train
        } else {
            &mut validation
        };
        let index = target.len();
        target.push(line);
        let supervised: Vec<usize> = match &record.body {
            RecordBody::Chat { messages, .. } => messages
                .iter()
                .enumerate()
                .filter(|(_, m)| m.train)
                .map(|(i, _)| i)
                .collect(),
            _ => Vec::new(),
        };
        let rendered = steps.steps_of(&record.body);
        let supervised_steps: Vec<Option<u64>> = supervised
            .iter()
            .map(|&i| rendered.get(i).copied().flatten())
            .collect();
        let mut line = json!({
            "split": split, "line": index, "pass": source, "slot": trial.slot.to_string(), "task": trial.task,
            "trace": trial.trace.as_ref().map(|t| &t.path), "supervised_messages": supervised,
            "supervised_steps": supervised_steps,
            "withheld": provenance::withheld(factory, source),
        });
        if let Some(request_of) = &request_of {
            line["request_of"] = json!(request_of[at]);
        }
        supervision.push(line);
        let agent = format!(
            "{}{} {}",
            if trial.guided { "guided " } else { "" },
            trial.agent.name,
            trial.agent.version.as_deref().unwrap_or("?")
        );
        accepted.push(Accepted {
            pass: source.clone(),
            slot: trial.slot.to_string(),
            task: trial.task.clone(),
            agent: agent.clone(),
            model: trial.model.clone(),
            actions: *actions,
            split: split.into(),
            guided: trial.guided,
        });
        for tool in tools {
            *tool_counts.entry(tool.clone()).or_default() += 1;
        }
        *composition
            .entry(format!(
                "{agent} / {}",
                trial.model.as_deref().unwrap_or("own model")
            ))
            .or_default() += 1;
        *per_task.entry(trial.task.clone()).or_default() += 1;
        supervised_actions += *actions as u64;
    }
    let leaked: Vec<&String> = {
        let train_groups: BTreeSet<String> = projected
            .iter()
            .map(|a| group_of(&a.trial))
            .filter(|g| !held.contains(g))
            .collect();
        held.iter().filter(|g| train_groups.contains(*g)).collect()
    };
    if !leaked.is_empty() {
        return Err(stage_error(
            &stage.key,
            format!("groups in both splits: {leaked:?}"),
        ));
    }
    write_records(staging, TRAIN_FILE, &train)?;
    write_records(staging, VALIDATION_FILE, &validation)?;
    write_rows(staging, &accepted, &excluded, &supervision)?;
    let make_up = composition::composition(
        &projected,
        &composition::Build {
            train_records: train.len(),
            validation_records: validation.len(),
            failed_actions_masked: failed_masked,
            supervise: json!(dataset.supervise).as_str().unwrap_or_default(),
            per_task: dataset.per_task.map(|(limit, _)| limit),
            control: dataset.control.map(Control::name),
        },
    );
    write_json(&staging.path().join(COMPOSITION_FILE), &make_up)?;
    let mut exclusions: BTreeMap<String, u64> = BTreeMap::new();
    for e in &excluded {
        *exclusions.entry(e.reason.clone()).or_default() += 1;
    }
    let mut waterfall = vec![WaterfallStep {
        step: "raw_trials".into(),
        remaining: raw,
    }];
    if dataset.tasks.is_some() {
        waterfall.push(WaterfallStep {
            step: "in_tasks".into(),
            remaining: in_tasks,
        });
    }
    waterfall.extend([
        WaterfallStep {
            step: "verified_successes".into(),
            remaining: successes,
        },
        WaterfallStep {
            step: "projected".into(),
            remaining: eligible,
        },
    ]);
    if let Some(remaining) = waterfall_limited {
        waterfall.push(WaterfallStep {
            step: "per_task".into(),
            remaining,
        });
    }
    waterfall.push(WaterfallStep {
        step: "accepted".into(),
        remaining: accepted.len() as u64,
    });
    let files = RecordFiles::pinned(staging)?;
    let product = DatasetProduct {
        schema: DATASET_SCHEMA.into(),
        name: dataset.name.clone(),
        objective: dataset.objective.clone(),
        projection: dataset.projection.clone(),
        admission: dataset.admission.clone(),
        target: dataset.target.to_string(),
        sources,
        train: files.train,
        validation: files.validation,
        accepted: files.accepted,
        excluded: files.excluded,
        supervision: files.supervision,
        waterfall: waterfall.clone(),
        exclusions: exclusions.clone(),
        thinking: dataset.thinking,
        control: dataset.control.map(|c| c.name().to_owned()),
        composition: Some(file_ref(staging, COMPOSITION_FILE)?),
        sessions: BTreeMap::new(),
        terms: None,
        block: None,
        record_kind: None,
    };
    write_json(&staging.path().join(DATASET_FILE), &product)?;
    let report = report::Report {
        thinking: dataset.thinking,
        reasoning_removed,
        name: &dataset.name,
        waterfall: &waterfall,
        exclusions: &exclusions,
        supervised_actions,
        train: train.len(),
        validation: validation.len(),
        tools: &tool_counts,
        composition: &composition,
        per_task: &per_task,
        tasks: tasks_offered(factory, &dataset.sources),
        failed_masked: (dataset.supervise == Supervise::Productive).then_some(failed_masked),
        control: dataset.control.map(Control::name),
        make_up: &make_up,
    };
    std::fs::write(staging.path().join("report.md"), report.render()).map_err(io(staging.path()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_whose_arguments_are_not_json_is_found_wherever_it_is() {
        let record = |arguments: &str| -> RecordBody {
            serde_json::from_value(json!({ "shape": "chat", "messages": [
                { "role": "user", "content": "Do it.", "train": false },
                { "role": "assistant", "content": "", "train": false, "tool_calls": [
                    { "id": "c1", "type": "function", "function": { "name": "shell", "arguments": arguments } } ] },
                { "role": "tool", "content": "done", "tool_call_id": "c1", "train": false },
                { "role": "assistant", "content": "Done.", "train": true },
            ] }))
            .unwrap()
        };
        assert_eq!(
            unreadable_call(&record("{\"shell_command\": \"ls\"}")),
            None
        );
        assert_eq!(
            unreadable_call(&record("{\"shell_command\": \"ls")),
            Some(1)
        );
    }
}
