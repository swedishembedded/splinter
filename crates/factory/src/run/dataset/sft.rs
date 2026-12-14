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

use serde_json::json;
use splinter_core::factory::product::{DatasetProduct, TrialResult, WaterfallStep, DATASET_SCHEMA};
use splinter_data::{Objective, Record, RecordBody};
use splinter_store::factory::products::Staging;

use super::super::{io, stage_error, write_json, Factory, RunError};
use super::records::{
    file_ref, write_records, write_rows, RecordFiles, TRAIN_FILE, VALIDATION_FILE,
};
use super::trial_record::{project_trial, Refining, Settings};
use super::{
    composition, control, group_of, held_out, provenance, report, selection, Accepted, Dataset,
    Excluded, COMPOSITION_FILE,
};
use crate::ops::{Control, Supervise};
use crate::plan::PlannedStage;
use crate::refine::{AnnotationLog, DerivedTrajectory, EvidenceClass};
use crate::view::{read_trials, DATASET_FILE};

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
    /// The derived trajectory whose refinement the record applies, with
    /// the annotation revision it was made from and its evidence class.
    pub(super) derived: Option<(
        splinter_core::digest::Digest,
        Option<splinter_core::digest::Digest>,
        EvidenceClass,
    )>,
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

/// The dataset's annotation file, read from the task repository and
/// required to be the one the run pinned; none when it reads none.
fn annotations_of(
    factory: &Factory<'_>,
    dataset: &Dataset,
) -> Result<Option<AnnotationLog>, String> {
    let Some((path, pinned)) = &dataset.annotations else {
        return Ok(None);
    };
    let file = factory.resolved.repository.join(path);
    let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    if &splinter_core::digest::Digest::of(&bytes) != pinned {
        return Err(format!(
            "{path} changed since the run pinned it; resolve the recipe again to read the new annotations"
        ));
    }
    AnnotationLog::parse(&file, &String::from_utf8_lossy(&bytes))
        .map(Some)
        .map_err(|e| e.to_string())
}

/// The derived trajectory the trace `trace` was last committed as in
/// `log`, read from the task repository, and whether a replay of it was
/// verified; none when it was never committed.
fn committed(
    factory: &Factory<'_>,
    log: &AnnotationLog,
    trace: &splinter_core::digest::Digest,
) -> Result<Option<(DerivedTrajectory, bool)>, String> {
    let Some((id, _)) = log.latest_commit(trace) else {
        return Ok(None);
    };
    let repository = &factory.resolved.repository;
    let derived = DerivedTrajectory::load(repository, id)?;
    if &derived.source.trace != trace {
        return Err(format!(
            "the derived trajectory {id} was made from {}, not this trial's trace {trace}",
            derived.source.trace
        ));
    }
    let passed = log
        .replays(id)
        .any(|event| crate::refine::replay::verified(repository, event).is_ok_and(|ok| ok));
    Ok(Some((derived, passed)))
}

/// The exclusion reason of a trial that is not a verified success.
fn not_a_success(trial: &TrialResult) -> String {
    let status = serde_json::to_value(trial.grade.status)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned));
    format!("not_a_success:{}", status.unwrap_or_default())
}

/// How a trial that is not a verified success ended, for a person.
fn failure_detail(trial: &TrialResult) -> String {
    trial
        .grade
        .cause
        .as_ref()
        .map(|c| c.message.clone())
        .unwrap_or_else(|| {
            format!(
                "score {:?}, counted {}",
                trial.grade.score, trial.grade.counted
            )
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
    let annotations = annotations_of(factory, dataset).map_err(|e| stage_error(&stage.key, e))?;
    let plan = provenance::RunPlan {
        plan: &factory.resolved.plan,
        run: &factory.run,
    };
    let settings = Settings {
        projection: &dataset.projection,
        supervise: dataset.supervise,
        continued: dataset.continued,
        thinking: dataset.thinking,
    };
    let mut reasoning_removed = 0u64;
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
            let derived = match (&annotations, &trial.trace) {
                (Some(log), Some(trace)) => match committed(factory, log, &trace.digest) {
                    Ok(found) => found,
                    Err(detail) => {
                        excluded.push(exclude("derived_unreadable".into(), detail));
                        continue;
                    }
                },
                _ => None,
            };
            let replayed = derived.as_ref().is_some_and(|(_, passed)| *passed);
            if !trial.verified_success() && !replayed {
                excluded.push(exclude(not_a_success(&trial), failure_detail(&trial)));
                continue;
            }
            successes += 1;
            let refining = derived.as_ref().map(|(d, passed)| Refining {
                refinement: &d.refinement,
                replay_passed: *passed,
            });
            let learned = project_trial(
                plan,
                &view,
                source,
                &trial,
                &settings,
                solved_alone.contains(&trial.task),
                refining,
            );
            let projected_trial = match learned {
                Ok(found) => found,
                Err((reason, detail)) => {
                    excluded.push(exclude(reason, detail));
                    continue;
                }
            };
            let evidence = projected_trial
                .refined
                .as_ref()
                .map_or(EvidenceClass::Original, |r| r.evidence);
            if let Some(refined) = projected_trial
                .refined
                .as_ref()
                .filter(|r| !r.problems.is_empty())
            {
                let problems: Vec<String> = refined
                    .problems
                    .iter()
                    .map(|p| match p.message {
                        Some(at) => format!("message {at}: {}", p.problem),
                        None => p.problem.clone(),
                    })
                    .collect();
                excluded.push(exclude("invalid_refinement".into(), problems.join("; ")));
                continue;
            }
            if !trial.verified_success() && evidence != EvidenceClass::VerifiedDerived {
                // A replay upgrades only a refinement that changed what ran.
                excluded.push(exclude(not_a_success(&trial), failure_detail(&trial)));
                continue;
            }
            if !dataset.admit.contains(&evidence) {
                excluded.push(exclude(
                    format!("not_admitted:{evidence}"),
                    format!(
                        "its evidence class is {evidence}; the dataset admits {}",
                        dataset
                            .admit
                            .iter()
                            .map(|c| c.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
                continue;
            }
            failed_masked += projected_trial.failed_masked as u64;
            reasoning_removed += projected_trial.reasoning_removed;
            projected.push(Admitted {
                source: source.clone(),
                trial,
                record: projected_trial.record,
                actions: projected_trial.actions,
                taken: projected_trial.taken,
                tools: projected_trial.tools,
                steps: projected_trial.steps,
                derived: derived.map(|(d, _)| (d.id(), d.revision.clone(), evidence)),
            });
        }
    }
    let eligible = projected.len() as u64;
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
            derived,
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
            "withheld": plan.withheld(source),
        });
        if let Some((id, revision, evidence)) = derived {
            line["derived"] = json!(id);
            line["revision"] = json!(revision);
            line["evidence"] = json!(evidence);
        }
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
        annotations: dataset.annotations.as_ref().map(|(_, d)| d.clone()),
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
