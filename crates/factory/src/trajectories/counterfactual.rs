// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Counterfactuals of a project's recorded trials: made, listed, compared
//! side by side with their source, and chosen to train or not
//! ([`crate::refine::counterfactual`] holds the format).
//!
//! - [`check_derive`] and [`derive`]: a transformation of a trial's trajectory kept as a
//!   counterfactual (`trajectories/HEX.json`) and named by a
//!   `counterfactual` annotation event; the trial is not changed. It is run
//!   by [`super::replay`].
//! - [`counterfactuals`]: every counterfactual of a trial with its runs,
//!   evidence class and which side trains.
//! - [`compare`]: the original and the derived execution side by side:
//!   actions, messages, tokens and verification.
//! - [`choose`]: which of them trains, written as review decisions of both
//!   trials in the project's review file (a dataset honours them through its
//!   `reviews`); every earlier choice stays in the file.

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::{annotation_file, read_log, recorded, run_name, Committed, RefineError, TrialName};
use crate::refine::annotations::{self, Annotation, AnnotationEvent, AnnotationLog};
use crate::refine::derived::SourceTrial;
use crate::refine::replay::{run_dir, verified};
use crate::refine::{DerivedTrajectory, EvidenceClass, Transformation, TransformationKind};
use crate::review::{self, Decision, Review, PROJECT_REVIEWS};

/// A counterfactual to make of a trial's trajectory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterfactualRequest {
    /// The trial.
    pub trial: TrialName,
    /// What is done to its trajectory.
    pub transformation: Transformation,
    /// Why.
    pub reason: String,
    /// Who decides.
    pub author: String,
    /// The proposal it applies, when a model proposed it.
    #[serde(default)]
    pub proposal: Option<Digest>,
}

/// The counterfactual `request` asks of its trial's trajectory, laid out
/// and checked: the recorded trace it is of and the derived trajectory,
/// nothing written.
fn laid_out(
    request: &CounterfactualRequest,
    project: &Path,
) -> Result<(Digest, DerivedTrajectory), RefineError> {
    let found = recorded(&request.trial)?;
    if request.transformation.kind() == TransformationKind::GenerateCorrection
        && found.trial.verified_success()
    {
        return Err(RefineError::one(
            "the trial passed its verifier: a generated correction corrects a failed attempt",
        ));
    }
    let source = SourceTrial {
        run: run_name(project, &request.trial.run),
        stage: request.trial.stage.clone(),
        slot: request.trial.slot.clone(),
        task: found.trial.task.clone(),
        trace: found.trace.clone(),
    };
    let derived = DerivedTrajectory::counterfactual(
        source,
        request.transformation.clone(),
        &request.reason,
        request.proposal.clone(),
        &found.trajectory,
    )
    .map_err(RefineError::Refused)?;
    Ok((found.trace, derived))
}

/// Checks the counterfactual `request` asks of its trial's trajectory as
/// [`derive`] does, without keeping anything.
///
/// # Errors
/// As [`derive`], but for writing.
pub fn check_derive(project: &Path, request: &CounterfactualRequest) -> Result<(), RefineError> {
    laid_out(request, project).map(|_| ())
}

/// Makes the counterfactual `request` asks of its trial's trajectory, kept
/// in the project and named by a `counterfactual` event in its annotation
/// file; the recorded trajectory is not changed.
///
/// # Errors
/// The trial cannot be read; a generated correction of a trial that passed
/// (it corrects a failed step); the transformation cannot apply
/// ([`DerivedTrajectory::counterfactual`]); the files cannot be written.
pub fn derive(project: &Path, request: &CounterfactualRequest) -> Result<Committed, RefineError> {
    let (trace, derived) = laid_out(request, project)?;
    let id = derived.store(project).map_err(RefineError::one)?;
    let made = derived.counterfactual.as_ref().map(|c| c.branch_point);
    let event = AnnotationEvent::now(
        trace,
        Annotation::Counterfactual {
            derived: id.clone(),
            transformation: request.transformation.kind(),
            branch_point: made.flatten(),
            reason: request.reason.trim().to_owned(),
        },
        &request.author,
    );
    annotations::append(&annotation_file(project), &event).map_err(RefineError::one)?;
    Ok(Committed {
        path: DerivedTrajectory::path(project, &id),
        id,
        derived,
    })
}

/// One run of a counterfactual.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Execution {
    /// Its run, as the project names it.
    pub run: String,
    /// Its attempt stage.
    pub stage: String,
    /// Its slot; empty when the run made no trial.
    pub slot: String,
    /// Whether the run records it as passed by the task's verifier.
    pub passed: bool,
    /// Whether its run backs that pass (its trial read again).
    pub verified: bool,
    /// How it ended.
    pub detail: String,
}

/// Which side of a counterfactual trains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Trains {
    /// The recorded trial alone.
    Original,
    /// The derived execution alone.
    Derived,
    /// Both.
    Both,
}

impl Trains {
    /// Its name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Derived => "derived",
            Self::Both => "both",
        }
    }
}

/// A counterfactual of a trial as it stands.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CounterfactualStatus {
    /// Its content identifier.
    pub id: Digest,
    /// The derived trajectory.
    pub derived: DerivedTrajectory,
    /// Who made it, and when (Unix seconds).
    pub author: String,
    /// When it was made.
    pub at: u64,
    /// Its runs, in order.
    pub executions: Vec<Execution>,
    /// Its evidence class: verified derived execution once a run its trial
    /// backs passed the task's verifier, unverified synthetic until then.
    pub evidence: EvidenceClass,
    /// Which side the project's review file trains, when a choice was made.
    pub trains: Option<Trains>,
}

impl CounterfactualStatus {
    /// Its latest run its trial backs as passed, else its latest run.
    #[must_use]
    pub fn execution(&self) -> Option<&Execution> {
        self.executions
            .iter()
            .rev()
            .find(|e| e.verified)
            .or_else(|| self.executions.last())
    }
}

fn executions(project: &Path, log: &AnnotationLog, id: &Digest) -> Vec<Execution> {
    log.replays(id)
        .filter_map(|event| match &event.annotation {
            Annotation::Replay {
                run,
                stage,
                slot,
                passed,
                detail,
                ..
            } => Some(Execution {
                run: run.clone(),
                stage: stage.clone(),
                slot: slot.clone(),
                passed: *passed,
                verified: verified(project, event).is_ok_and(|ok| ok),
                detail: detail.clone(),
            }),
            _ => None,
        })
        .collect()
}

fn status_of(
    project: &Path,
    log: &AnnotationLog,
    event: &AnnotationEvent,
    id: &Digest,
) -> Result<CounterfactualStatus, RefineError> {
    let derived = DerivedTrajectory::load(project, id).map_err(RefineError::one)?;
    let executions = executions(project, log, id);
    let evidence = if executions.iter().any(|e| e.verified) {
        EvidenceClass::VerifiedDerived
    } else {
        EvidenceClass::UnverifiedSynthetic
    };
    let mut status = CounterfactualStatus {
        id: id.clone(),
        derived,
        author: event.author.clone(),
        at: event.at,
        executions,
        evidence,
        trains: None,
    };
    status.trains = trains_of(project, &status)?;
    Ok(status)
}

/// Every counterfactual of the trial `trial`, in the order made.
///
/// # Errors
/// The trial or the annotation file cannot be read; a counterfactual it
/// names is missing or was changed.
pub fn counterfactuals(
    project: &Path,
    trial: &TrialName,
) -> Result<Vec<CounterfactualStatus>, RefineError> {
    let found = recorded(trial)?;
    let log = read_log(project)?;
    log.counterfactuals(&found.trace)
        .into_iter()
        .filter_map(|event| match &event.annotation {
            Annotation::Counterfactual { derived, .. } => Some((event, derived)),
            _ => None,
        })
        .map(|(event, id)| status_of(project, &log, event, id))
        .collect()
}

/// The counterfactual `id` of the project as it stands.
///
/// # Errors
/// No `counterfactual` event names it, or it cannot be read.
pub fn counterfactual(project: &Path, id: &Digest) -> Result<CounterfactualStatus, RefineError> {
    let log = read_log(project)?;
    let event = log
        .events
        .iter()
        .find(|e| matches!(&e.annotation, Annotation::Counterfactual { derived, .. } if derived == id))
        .ok_or_else(|| RefineError::one(format!("{id} is not a counterfactual of this project")))?;
    status_of(project, &log, event, id)
}

/// One message of a side of a comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SideMessage {
    /// Its step id in its trajectory.
    pub step: u64,
    /// `user`, `agent` or `system`.
    pub role: String,
    /// What it says: its first line.
    pub text: String,
    /// The tools it calls.
    pub calls: Vec<String>,
    /// Whether a call of it was not executed: its result is an injected
    /// fault the trace marks `extra.sven.pinned`.
    pub pinned: bool,
}

/// One side of a comparison.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Side {
    /// Its trial: run, stage and slot.
    pub trial: TrialName,
    /// Its agent's actions: steps that call a tool.
    pub actions: usize,
    /// Its messages.
    pub messages: usize,
    /// Its prompt and completion tokens as the attempt recorded them;
    /// absent when it recorded none.
    pub tokens: Option<u64>,
    /// How the task's verifier judged it: `passed`, `failed`, or the
    /// status of a trial it did not grade.
    pub verification: String,
    /// Its messages, in order.
    pub steps: Vec<SideMessage>,
}

/// A counterfactual and its source side by side.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Comparison {
    /// The counterfactual.
    pub id: Digest,
    /// What was done.
    pub transformation: TransformationKind,
    /// The last recorded step it keeps, when it cuts the rest.
    pub branch_point: Option<u64>,
    /// The recorded trial.
    pub original: Side,
    /// Its derived execution: the run its trial backs as passed, else its
    /// latest; absent before it ran.
    pub derived: Option<Side>,
    /// Its evidence class.
    pub evidence: EvidenceClass,
    /// Which side trains, when chosen.
    pub trains: Option<Trains>,
}

fn first_line(text: &str) -> String {
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let cut: String = line.chars().take(120).collect();
    cut.trim().to_owned()
}

/// The ids of the calls whose results `trajectory` marks as pinned.
fn pinned_calls(trajectory: &atif::Trajectory) -> BTreeSet<&str> {
    trajectory
        .steps
        .iter()
        .filter_map(|s| s.observation.as_ref())
        .flat_map(|o| o.results.iter())
        .filter(|r| {
            r.extra
                .as_ref()
                .and_then(|e| e.pointer("/sven/pinned"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        })
        .filter_map(|r| r.source_call_id.as_deref())
        .collect()
}

fn side(trial: TrialName) -> Result<Side, RefineError> {
    let found = recorded(&trial)?;
    let pinned = pinned_calls(&found.trajectory);
    let steps: Vec<SideMessage> = found
        .trajectory
        .steps
        .iter()
        .filter(|s| crate::refine::derived::holds_message(s) || s.source != atif::StepOrigin::Agent)
        .map(|s| SideMessage {
            step: s.step_id,
            role: match s.source {
                atif::StepOrigin::System => "system",
                atif::StepOrigin::User => "user",
                atif::StepOrigin::Agent => "agent",
            }
            .to_owned(),
            text: first_line(s.message.as_text().unwrap_or_default()),
            calls: s
                .tool_calls
                .iter()
                .flatten()
                .map(|c| c.function_name.clone())
                .collect(),
            pinned: s
                .tool_calls
                .iter()
                .flatten()
                .any(|c| pinned.contains(c.tool_call_id.as_str())),
        })
        .collect();
    let usage = &found.trial.usage;
    let tokens = match (usage.prompt_tokens, usage.completion_tokens) {
        (None, None) => None,
        (p, c) => Some(p.unwrap_or(0) + c.unwrap_or(0)),
    };
    let grade = &found.trial.grade;
    let verification = match grade.passed {
        Some(true) => "passed".to_owned(),
        Some(false) => "failed".to_owned(),
        None => format!("{:?}", grade.status).to_lowercase(),
    };
    Ok(Side {
        trial,
        actions: steps.iter().filter(|s| !s.calls.is_empty()).count(),
        messages: steps.len(),
        tokens,
        verification,
        steps,
    })
}

fn source_trial(project: &Path, derived: &DerivedTrajectory) -> TrialName {
    TrialName {
        run: run_dir(project, &derived.source.run),
        stage: derived.source.stage.clone(),
        slot: derived.source.slot.clone(),
    }
}

fn execution_trial(project: &Path, execution: &Execution) -> Option<TrialName> {
    (!execution.slot.is_empty()).then(|| TrialName {
        run: run_dir(project, &execution.run),
        stage: execution.stage.clone(),
        slot: execution.slot.clone(),
    })
}

/// The counterfactual `id` and its source trial side by side.
///
/// # Errors
/// It is not a counterfactual of the project; a trial cannot be read.
pub fn compare(project: &Path, id: &Digest) -> Result<Comparison, RefineError> {
    let status = counterfactual(project, id)?;
    let made = status.derived.counterfactual.as_ref();
    let derived = match status.execution().and_then(|e| execution_trial(project, e)) {
        Some(trial) => Some(side(trial)?),
        None => None,
    };
    Ok(Comparison {
        id: id.clone(),
        transformation: made.map_or(TransformationKind::Branch, |c| c.transformation.kind()),
        branch_point: made.and_then(|c| c.branch_point),
        original: side(source_trial(project, &status.derived))?,
        derived,
        evidence: status.evidence,
        trains: status.trains,
    })
}

/// A choice of which side of a counterfactual trains.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Choice {
    /// The counterfactual.
    pub id: Digest,
    /// What trains.
    pub trains: Trains,
    /// The review file the decisions were appended to.
    pub review: std::path::PathBuf,
    /// The review lines written: the original's, then the derived
    /// execution's.
    pub lines: Vec<serde_json::Value>,
}

/// The review target of `trial` and the digest of its trace.
fn target_of(trial: &TrialName) -> Result<(String, String), RefineError> {
    let found = recorded(trial)?;
    Ok((
        review::trial_target(
            &trial.stage,
            &found.trial.task,
            found.trial.slot.slot,
            found.trial.attempt,
        ),
        found.trace.to_string(),
    ))
}

/// Whether the project's review file approves the trial `target` whose trace
/// is `trace`: its last approval or rejection naming that trace.
fn approved(file: &Path, target: &str, trace: &str) -> Option<bool> {
    review::decisions(file)
        .iter()
        .rev()
        .filter(|l| l["target"] == target && l["trace"] == trace)
        .find_map(|l| match l["decision"].as_str().and_then(Decision::parse) {
            Some(Decision::Approved) => Some(true),
            Some(Decision::Rejected) => Some(false),
            _ => None,
        })
}

fn trains_of(project: &Path, status: &CounterfactualStatus) -> Result<Option<Trains>, RefineError> {
    let file = project.join(PROJECT_REVIEWS);
    let Some(execution) = status.execution().and_then(|e| execution_trial(project, e)) else {
        return Ok(None);
    };
    let (original, original_trace) = target_of(&source_trial(project, &status.derived))?;
    let (derived, derived_trace) = target_of(&execution)?;
    Ok(
        match (
            approved(&file, &original, &original_trace),
            approved(&file, &derived, &derived_trace),
        ) {
            (Some(true), Some(true)) => Some(Trains::Both),
            (Some(false), Some(true)) => Some(Trains::Derived),
            (Some(true), Some(false)) => Some(Trains::Original),
            _ => None,
        },
    )
}

/// Chooses which side of the counterfactual `id` trains: an approval of
/// each side that trains and a rejection of each that does not, naming its
/// trace, appended to the project's review file by `author` with `reason`.
///
/// # Errors
/// It is not a counterfactual of the project; the derived side would train
/// and no run of it passed the task's verifier (a successful original says
/// nothing of its derivation); a trial cannot be read; the review file
/// cannot be written.
pub fn choose(
    project: &Path,
    id: &Digest,
    trains: Trains,
    reason: &str,
    author: &str,
) -> Result<Choice, RefineError> {
    if reason.trim().is_empty() {
        return Err(RefineError::one("say why: the reason is recorded with it"));
    }
    let status = counterfactual(project, id)?;
    let execution = status
        .execution()
        .ok_or_else(|| RefineError::one(format!("{id} has not run: run it first, then choose")))?;
    if trains != Trains::Original && !execution.verified {
        return Err(RefineError::one(format!(
            "no run of {id} passed the task's verifier, so the derived side is no evidence: it \
             cannot train"
        )));
    }
    let derived_trial = execution_trial(project, execution)
        .ok_or_else(|| RefineError::one(format!("the run of {id} made no trial")))?;
    let file = project.join(PROJECT_REVIEWS);
    let mut lines = Vec::new();
    for (trial, admitted) in [
        (
            source_trial(project, &status.derived),
            trains != Trains::Derived,
        ),
        (derived_trial, trains != Trains::Original),
    ] {
        let (target, trace) = target_of(&trial)?;
        let line = review::append_trial(
            &file,
            &Review {
                run: trial
                    .run
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned()),
                target,
                decision: if admitted {
                    Decision::Approved
                } else {
                    Decision::Rejected
                },
                note: format!(
                    "{} (counterfactual {id}, {} trains)",
                    reason.trim(),
                    trains.as_str()
                ),
                reviewer: author.to_owned(),
            },
            &trace,
        )
        .map_err(RefineError::one)?;
        lines.push(line);
    }
    Ok(Choice {
        id: id.clone(),
        trains,
        review: file,
        lines,
    })
}
