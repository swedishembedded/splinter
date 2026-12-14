// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements faithful fine-tuning datasets built from
// verified agent trials, with every exclusion accounted for, for its
// clients. If your team needs expertise in agent training data, you can
// procure our services by sending an email to info@swedishembedded.com.

//! One trial projected as its SFT record: the one function both a dataset
//! build and a projection preview call, so a preview is the record the
//! build writes.
//!
//! The trial's recorded model calls (or its trajectory, `portable-sft`)
//! become the record; a hint and a fork's guidance are taken out; under
//! `supervise: productive` an action made only of failed calls is context;
//! a person's refinement (dispositions and edits) is applied over that; the
//! record names its trial; a no-think target's record holds no reasoning.

use std::collections::BTreeSet;
use std::path::Path;

use splinter_core::factory::product::TrialResult;
use splinter_data::refine::{refine, structural_problems, Origin, StructuralProblem};
use splinter_data::{
    native_record, portable_record, Objective, Record, RecordBody, RecordMetadata, TrialSource,
};

use super::super::corpus::{policy_calls, CALL_LOG};
use super::provenance::{RunPlan, StepIndex};
use super::{remove_reasoning, supervision, TRAJECTORY};
use crate::ops::{Continued, Supervise};
use crate::refine::{causal, CausalReport, EvidenceClass, Refinement};

/// How an SFT dataset projects a trial.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings<'a> {
    /// `native-sft` or `portable-sft`.
    pub(crate) projection: &'a str,
    /// Which actions are supervised.
    pub(crate) supervise: Supervise,
    /// How a continued attempt is written.
    pub(crate) continued: Continued,
    /// Whether the record keeps the target's reasoning.
    pub(crate) thinking: bool,
}

/// The attempt stage a trial was made by: the run it is in, its key there,
/// and the pass name its record gives it (the key itself for a dataset of
/// the run's own stages; the run and the key for one built across runs).
#[derive(Clone, Copy)]
pub(crate) struct Attempted<'a> {
    pub(crate) plan: RunPlan<'a>,
    pub(crate) stage: &'a str,
    pub(crate) pass: &'a str,
}

impl Attempted<'_> {
    /// The readable view of the stage.
    pub(crate) fn view(&self) -> std::path::PathBuf {
        self.plan.run.join(self.stage)
    }
}

/// A refinement to apply to a trial's record, and whether a replay of it
/// was verified.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Refining<'a> {
    pub(crate) refinement: &'a Refinement,
    pub(crate) replay_passed: bool,
}

/// What a refinement made of a record.
#[derive(Clone, Debug)]
pub(crate) struct Refined {
    /// The record before it.
    pub(crate) before: Record,
    /// Where each message of the refined record came from.
    pub(crate) origins: Vec<Origin>,
    /// The refined record's structural problems.
    pub(crate) problems: Vec<StructuralProblem>,
    /// Its causal validation.
    pub(crate) causal: CausalReport,
    /// Its evidence class.
    pub(crate) evidence: EvidenceClass,
}

/// A trial projected as its record.
#[derive(Clone, Debug)]
pub(crate) struct ProjectedTrial {
    pub(crate) record: Record,
    /// The actions the record supervises.
    pub(crate) actions: usize,
    /// The actions the trial took, supervised or not.
    pub(crate) taken: usize,
    /// The tools the supervised actions call, in order.
    pub(crate) tools: Vec<String>,
    /// The agent steps of the trial's trace.
    pub(crate) steps: StepIndex,
    /// Actions `supervise: productive` took out of the loss.
    pub(crate) failed_masked: usize,
    /// Turns whose reasoning was taken out.
    pub(crate) reasoning_removed: u64,
    /// What a refinement made of it, when one was applied.
    pub(crate) refined: Option<Refined>,
}

/// The trial's own record under `projection`, its actions and tools, the
/// calls answered with an error, its trajectory and its trace's agent steps.
type Native = (
    Record,
    usize,
    Vec<String>,
    BTreeSet<String>,
    atif::Trajectory,
);

fn native(view: &Path, trial: &TrialResult, projection: &str) -> Result<Native, (String, String)> {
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
        trajectory,
    ))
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

/// The assistant messages `body` supervises.
fn supervised_actions(body: &RecordBody) -> usize {
    match body {
        RecordBody::Chat { messages, .. } => messages
            .iter()
            .filter(|m| m.role == "assistant" && m.train)
            .count(),
        _ => 0,
    }
}

/// The record of the trial `trial` of the attempt stage `source`, under
/// `settings`, refined by `refining`;
/// `solved_alone` says whether the trial's task was solved by its later
/// steps alone (what a counterfactual continuation needs).
///
/// # Errors
/// `(reason, detail)`: why the trial makes no record.
pub(crate) fn project_trial(
    attempted: &Attempted<'_>,
    trial: &TrialResult,
    settings: &Settings<'_>,
    solved_alone: bool,
    refining: Option<Refining<'_>>,
) -> Result<ProjectedTrial, (String, String)> {
    let (plan, source) = (attempted.plan, attempted.stage);
    let (mut record, taken, tools, failed, trajectory) =
        native(&attempted.view(), trial, settings.projection)?;
    if let Some(at) = unreadable_call(&record.body) {
        // The trainer reads every call's arguments as JSON and refuses a dataset
        // that holds one it cannot read: the record is left out, not the dataset.
        return Err((
            "arguments_not_json".to_owned(),
            format!("message {at} holds a tool call whose arguments are not JSON"),
        ));
    }
    if let Some((hint, briefs)) = plan.hint_of(source) {
        // Learned under the task's own instruction, from the tasks the run
        // pinned.
        let (instruction, shown) = crate::hint::material(
            &plan.pinned_view(source).join(&trial.task),
            &trial.task,
            hint,
            briefs.as_deref(),
        )
        .map_err(|e| ("hint_not_found".to_owned(), e))?;
        crate::hint::unhint(&mut record.body, &instruction, hint, &shown)?;
    }
    if let Some(briefs) = plan.fork_of(source) {
        // A continuation is learned without the turn it added.
        let point = super::super::fork::fork_point(&briefs, &trial.task)
            .map_err(|e| ("continuation_not_found".to_owned(), e))?;
        super::super::fork::uncontinue(&mut record.body, &point.guidance)?;
        if settings.continued == Continued::Counterfactual {
            if !solved_alone {
                return Err((
                    "not_solved_alone".to_owned(),
                    "its steps after the correction were not shown to solve the task without the attempt before them".to_owned(),
                ));
            }
            super::super::fork::counterfactual(&mut record.body)?;
        }
    }
    let steps = StepIndex::of(&trajectory);
    let (mut record, mut actions, mut tools, failed_masked) = match settings.supervise {
        Supervise::All => (record, taken, tools, 0),
        Supervise::Productive => {
            let (record, actions, masked) = supervision::productive(record, taken, &failed)?;
            let tools = supervision::supervised_tools(&record);
            (record, actions, tools, masked)
        }
    };
    let mut refined = match refining.filter(|r| !r.refinement.is_empty()) {
        None => None,
        Some(refining) => {
            let before = record.clone();
            let at = steps.message_steps(&record.body);
            let origins = refine(&mut record.body, &at, refining.refinement)
                .map_err(|refused| ("refinement_refused".to_owned(), refused.join("; ")))?;
            let problems = structural_problems(&record.body);
            let causal = causal::analyse(&trajectory, refining.refinement);
            let evidence = EvidenceClass::of(problems.is_empty(), &causal, refining.replay_passed);
            actions = supervised_actions(&record.body);
            tools = supervision::supervised_tools(&record);
            Some(Refined {
                before,
                origins,
                problems,
                causal,
                evidence,
            })
        }
    };
    let source_of = TrialSource {
        pass: attempted.pass.to_owned(),
        slot: trial.slot.to_string(),
        agent: trial.agent.name.clone(),
        model: trial.model.clone(),
        withheld: plan.withheld(source),
        guided: trial.guided,
        imported: trial.imported.clone(),
        calibration: None,
    };
    if let Some(refined) = &mut refined {
        // The record before the refinement, finished as the record is.
        refined.before.metadata.trial = Some(source_of.clone());
        if !settings.thinking {
            remove_reasoning(std::iter::once(&mut refined.before));
        }
    }
    record.metadata.trial = Some(source_of);
    let reasoning_removed = if settings.thinking {
        0
    } else {
        remove_reasoning(std::iter::once(&mut record))
    };
    Ok(ProjectedTrial {
        record,
        actions,
        taken,
        tools,
        steps,
        failed_masked,
        reasoning_removed,
        refined,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
