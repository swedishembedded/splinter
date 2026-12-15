// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Refining the trajectories a project's runs recorded: what a person, a
//! script or the workbench calls, over the recorded trial and the project's
//! annotation file ([`crate::refine`] holds the formats).
//!
//! - [`annotate`] and [`note`]: a disposition, or a note, of one or more
//!   messages of a trial's trajectory, appended to the annotation file;
//!   a disposition the trajectory cannot honour is refused with the reason.
//! - [`annotations`]: a trajectory's effective dispositions, with every
//!   event about it in order; [`refinement_status`]: where every annotated
//!   trajectory of the project stands, for a listing.
//! - [`commit`]: the effective dispositions, and messages replaced or
//!   added, committed as a derived trajectory.
//! - [`preview`]: a trajectory (original, its draft annotations, or a
//!   derived trajectory) projected by the dataset's own projection, with its
//!   validation and evidence class.
//! - [`list`]: every recorded trajectory of the project's runs, filtered
//!   and paged, with its verification, review, datasets and refinement.
//! - [`replay`]: a derived trajectory replayed through the continuation
//!   machinery and the task's verifier, the result recorded.
//! - [`derive`], [`counterfactuals`], [`compare`] and [`choose`]:
//!   counterfactuals of a trial (a branch, a corrected action, a removed
//!   action or instruction, an injected fault, a generated correction, ...)
//!   made at a branch point, run by [`replay`], set beside their source, and
//!   chosen to train or not.
//! - [`run_batch`], [`proposals`] and [`accept`]: a model's proposals, or a
//!   transformation that names no message, over a selection of
//!   trajectories, one factory item each and resumed without doing one
//!   twice; a proposal made a counterfactual only once a person accepts it.
//!
//! A trial is named as the query verbs name it: its run, attempt stage and
//! slot. Its recorded trajectory and run are never changed.

mod batch;
mod counterfactual;
mod list;
mod preview;
mod progress;
mod proposals;
mod replay;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::factory::product::TrialResult;

pub use crate::batch_progress::{BatchState, FailedItem};
pub use batch::{
    import_batch, import_batches, plan_batch, preview_batch, run_batch, BatchMode, BatchPlan,
    BatchReport, BatchRequest, BATCHES_DIR, BATCH_RUNS_DIR, DEFAULT_CONCURRENCY,
};
pub use counterfactual::{
    check_derive, choose, compare, counterfactual, counterfactuals, derive, Choice, Comparison,
    CounterfactualRequest, CounterfactualStatus, Execution, Side, SideMessage, Trains,
};
pub use list::{list, RefinementState, TrajectoryFilter, TrajectoryRow, FILTER_KEYS};
pub use preview::{
    preview, Preview, PreviewCall, PreviewError, PreviewMessage, PreviewRequest, PreviewSettings,
    Subject, TokenCounts, Validation,
};
pub use progress::{batch_progress, BatchKind, BatchProgress};
pub use proposals::{accept, proposals, AcceptRequest, ProposalStatus};
pub use replay::{check_replay, replay, ReplayRequest, Replayed, CORRECTIONS_DIR};

use crate::query::{self, Page, QueryError};
use crate::refine::annotations::{self, Annotation, AnnotationEvent, AnnotationLog, Marking};
use crate::refine::derived::{self, DerivedTrajectory, SourceTrial};
pub use crate::refine::TrialName;
use crate::refine::{Disposition, Edit, MessageId, Refinement, ANNOTATIONS_FILE};

/// Why a refinement operation is refused.
#[derive(Debug, thiserror::Error)]
pub enum RefineError {
    /// The trial cannot be read (sealed, outside the run, not there).
    #[error(transparent)]
    Query(#[from] QueryError),
    /// The request cannot be honoured; every reason, in order.
    #[error("{}", .0.join("; "))]
    Refused(Vec<String>),
}

impl RefineError {
    fn one(why: impl Into<String>) -> Self {
        Self::Refused(vec![why.into()])
    }
}

/// A trial with its recorded trajectory, read whole.
pub(crate) struct Recorded {
    pub(crate) trial: TrialResult,
    pub(crate) trace: Digest,
    pub(crate) trajectory: atif::Trajectory,
}

/// The trial `name` names, with its trajectory.
pub(crate) fn recorded(name: &TrialName) -> Result<Recorded, RefineError> {
    let detail = query::trial(&name.run, &name.stage, &name.slot, None, Page::new(0, 1)?)?;
    let trial = detail.row.trial;
    let file = trial.trace.as_ref().ok_or_else(|| {
        RefineError::one(format!(
            "{} {} has no trace: it recorded no trajectory",
            name.stage, name.slot
        ))
    })?;
    let path = crate::view::confined(&name.run, &format!("{}/{}", name.stage, file.path))
        .map_err(|e| RefineError::one(e.to_string()))?;
    let bytes = std::fs::read(&path).map_err(|e| QueryError::read(&path, e))?;
    if Digest::of(&bytes) != file.digest {
        return Err(RefineError::one(format!(
            "{} is not the trace the trial recorded (its digest differs)",
            path.display()
        )));
    }
    let trajectory: atif::Trajectory = serde_json::from_slice(&bytes)
        .map_err(|e| QueryError::read(&path, format!("not an ATIF trajectory: {e}")))?;
    Ok(Recorded {
        trace: file.digest.clone(),
        trial,
        trajectory,
    })
}

/// The item of the trial `trial` of `project`, as a model is shown it: its
/// recorded trajectory read whole and checked against its digest, its run
/// named relative to the project.
///
/// # Errors
/// The trial cannot be read or recorded no trajectory.
pub fn item_of(
    project: &Path,
    trial: &TrialName,
) -> Result<crate::curation::item::CurationItem, RefineError> {
    let found = recorded(trial)?;
    let name = TrialName {
        run: run_name(project, &trial.run).into(),
        ..trial.clone()
    };
    Ok(crate::curation::item::CurationItem::new(
        name,
        &found.trial,
        found.trace,
        found.trajectory,
    ))
}

/// The project's annotation file.
#[must_use]
pub fn annotation_file(project: &Path) -> PathBuf {
    project.join(ANNOTATIONS_FILE)
}

fn read_log(project: &Path) -> Result<AnnotationLog, RefineError> {
    AnnotationLog::read(&annotation_file(project)).map_err(|e| RefineError::one(e.to_string()))
}

/// The steps `messages` name, every one required to be a message of
/// `trace`.
fn steps_of(trace: &Digest, messages: &[MessageId]) -> Result<Vec<u64>, RefineError> {
    if messages.is_empty() {
        return Err(RefineError::one("name at least one message"));
    }
    let foreign: Vec<String> = messages
        .iter()
        .filter(|m| &m.trace != trace)
        .map(|m| format!("{m} is not a message of this trial's trace {trace}"))
        .collect();
    if !foreign.is_empty() {
        return Err(RefineError::Refused(foreign));
    }
    Ok(messages.iter().map(|m| m.step).collect())
}

/// The identifiers of the messages of steps `steps` of the trial `trial`'s
/// trajectory.
///
/// # Errors
/// The trial cannot be read, or its trajectory has no such step.
pub fn message_ids(trial: &TrialName, steps: &[u64]) -> Result<Vec<MessageId>, RefineError> {
    let recorded = recorded(trial)?;
    let missing: Vec<String> = steps
        .iter()
        .filter(|s| !recorded.trajectory.steps.iter().any(|t| t.step_id == **s))
        .map(|s| format!("the trajectory has no step {s}"))
        .collect();
    if !missing.is_empty() {
        return Err(RefineError::Refused(missing));
    }
    Ok(steps
        .iter()
        .map(|s| MessageId::new(recorded.trace.clone(), *s))
        .collect())
}

/// Where a trajectory's refinement stands, as the annotation file says.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RefinementStatus {
    /// Messages with an effective disposition.
    pub dispositions: usize,
    /// Notes written about its messages.
    pub notes: usize,
    /// The annotation revision, when it has dispositions or notes.
    pub revision: Option<Digest>,
    /// The derived trajectory it was last committed as.
    pub committed: Option<Digest>,
    /// Whether that commit was made from the current revision (no
    /// disposition or note since).
    pub committed_current: bool,
    /// Replays recorded of the committed derived trajectory.
    pub replays: usize,
    /// Of them, the passes a replay run backs.
    pub verified_replays: usize,
}

/// Where the refinement of every trace the project's annotation file names
/// stands, by trace digest: one read of the file for a listing of many
/// trajectories.
///
/// # Errors
/// The annotation file holds a line that is not an event.
pub fn refinement_status(
    project: &Path,
) -> Result<BTreeMap<Digest, RefinementStatus>, RefineError> {
    let log = read_log(project)?;
    let mut out: BTreeMap<Digest, RefinementStatus> = BTreeMap::new();
    for trace in log.events.iter().map(|e| &e.trace) {
        if out.contains_key(trace) {
            continue;
        }
        let revision = log.revision(trace);
        let committed = log
            .latest_commit(trace)
            .map(|(d, r)| (d.clone(), r.clone()));
        let (replays, verified_replays) = committed.as_ref().map_or((0, 0), |(id, _)| {
            let replays: Vec<&AnnotationEvent> = log.replays(id).collect();
            let verified = replays
                .iter()
                .filter(|e| crate::refine::replay::verified(project, e).is_ok_and(|ok| ok))
                .count();
            (replays.len(), verified)
        });
        out.insert(
            trace.clone(),
            RefinementStatus {
                dispositions: log.effective(trace).len(),
                notes: log
                    .of_trace(trace)
                    .filter(|e| matches!(e.annotation, Annotation::Note { .. }))
                    .count(),
                committed_current: committed
                    .as_ref()
                    .is_some_and(|(_, r)| Some(r) == revision.as_ref()),
                committed: committed.map(|(d, _)| d),
                revision,
                replays,
                verified_replays,
            },
        );
    }
    Ok(out)
}

/// A disposition of messages of a trial's trajectory.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, Serialize)]
pub struct AnnotateRequest {
    /// The trial.
    pub trial: TrialName,
    /// The messages, each by its identifier.
    pub messages: Vec<MessageId>,
    /// What they are set to.
    pub disposition: Marking,
    /// Why.
    pub reason: String,
    /// Who decides.
    pub author: String,
}

/// A trajectory's annotations as they stand.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrajectoryAnnotations {
    /// The trial.
    pub trial: TrialName,
    /// Its trace.
    pub trace: Digest,
    /// Each message's effective disposition, by identifier; a message not
    /// listed keeps the projection's own decision.
    pub effective: BTreeMap<MessageId, Disposition>,
    /// Every event about the trace, in the order written.
    pub history: Vec<AnnotationEvent>,
    /// The annotation revision: the digest of its dispositions and notes;
    /// none before the first.
    pub revision: Option<Digest>,
    /// The derived trajectory it was last committed as, and the revision
    /// that commit was made from.
    pub committed: Option<(Digest, Digest)>,
}

/// Sets the messages `request` names to its disposition, appended to the
/// project's annotation file; the trajectory's annotations after it.
///
/// # Errors
/// The trial cannot be read; a message is of another trace or not a step
/// the disposition can apply to (supervision or omission of what is not an
/// agent's action, a step that says and calls nothing); the file cannot be
/// written.
pub fn annotate(
    project: &Path,
    request: &AnnotateRequest,
) -> Result<TrajectoryAnnotations, RefineError> {
    let recorded = recorded(&request.trial)?;
    let steps = steps_of(&recorded.trace, &request.messages)?;
    if let Some(disposition) = request.disposition.disposition() {
        let asked = Refinement {
            dispositions: steps.iter().map(|s| (*s, disposition)).collect(),
            edits: Vec::new(),
        };
        let refused = derived::refusals(&recorded.trajectory, &asked);
        if !refused.is_empty() {
            return Err(RefineError::Refused(refused));
        }
    }
    let event = AnnotationEvent::now(
        recorded.trace.clone(),
        Annotation::Disposition {
            messages: request.messages.clone(),
            disposition: request.disposition,
            reason: request.reason.clone(),
        },
        &request.author,
    );
    annotations::append(&annotation_file(project), &event).map_err(RefineError::one)?;
    annotations(project, &request.trial)
}

/// Appends a note by `author` about `messages` of the trial `trial`; the
/// trajectory's annotations after it.
///
/// # Errors
/// The trial cannot be read; a message is of another trace; the note is
/// empty; the file cannot be written.
pub fn note(
    project: &Path,
    trial: &TrialName,
    messages: &[MessageId],
    text: &str,
    author: &str,
) -> Result<TrajectoryAnnotations, RefineError> {
    let recorded = recorded(trial)?;
    steps_of(&recorded.trace, messages)?;
    let event = AnnotationEvent::now(
        recorded.trace,
        Annotation::Note {
            messages: messages.to_vec(),
            text: text.to_owned(),
        },
        author,
    );
    annotations::append(&annotation_file(project), &event).map_err(RefineError::one)?;
    annotations(project, trial)
}

/// The annotations of the trial `trial` in the project's annotation file.
///
/// # Errors
/// The trial cannot be read, or the annotation file holds a line that is
/// not an event.
pub fn annotations(
    project: &Path,
    trial: &TrialName,
) -> Result<TrajectoryAnnotations, RefineError> {
    let recorded = recorded(trial)?;
    let log = read_log(project)?;
    let trace = recorded.trace;
    Ok(TrajectoryAnnotations {
        trial: trial.clone(),
        effective: log
            .effective(&trace)
            .into_iter()
            .map(|(step, d)| (MessageId::new(trace.clone(), step), d))
            .collect(),
        history: log.of_trace(&trace).cloned().collect(),
        revision: log.revision(&trace),
        committed: log
            .latest_commit(&trace)
            .map(|(d, r)| (d.clone(), r.clone())),
        trace,
    })
}

/// A commit of a trajectory's annotations.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, Serialize)]
pub struct CommitRequest {
    /// The trial.
    pub trial: TrialName,
    /// Messages replaced or added beside the dispositions.
    #[serde(default)]
    pub edits: Vec<Edit>,
    /// Who commits.
    pub author: String,
}

/// A committed derived trajectory.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Committed {
    /// Its content identifier.
    pub id: Digest,
    /// Where the project keeps it.
    pub path: PathBuf,
    /// The derived trajectory.
    pub derived: DerivedTrajectory,
}

/// The name a derived trajectory gives the run `run` of `project`: relative
/// to the project when inside it.
pub(crate) fn run_name(project: &Path, run: &Path) -> String {
    let absolute = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let (project, run) = (absolute(project), absolute(run));
    run.strip_prefix(&project)
        .unwrap_or(&run)
        .to_string_lossy()
        .into_owned()
}

/// Commits the trial's effective dispositions and `request.edits` as a
/// derived trajectory, kept in the project and named by a `commit` event;
/// the recorded trajectory is not changed.
///
/// # Errors
/// The trial cannot be read; there is nothing to commit; the refinement
/// asks what the trajectory cannot honour; the files cannot be written.
pub fn commit(project: &Path, request: &CommitRequest) -> Result<Committed, RefineError> {
    let recorded = recorded(&request.trial)?;
    let log = read_log(project)?;
    let refinement = Refinement {
        dispositions: log.effective(&recorded.trace),
        edits: request.edits.clone(),
    };
    if refinement.is_empty() {
        return Err(RefineError::one(
            "nothing to commit: the trajectory has no disposition and no edit",
        ));
    }
    let source = SourceTrial {
        run: run_name(project, &request.trial.run),
        stage: request.trial.stage.clone(),
        slot: request.trial.slot.clone(),
        task: recorded.trial.task.clone(),
        trace: recorded.trace.clone(),
    };
    let revision = log.revision(&recorded.trace);
    let derived =
        DerivedTrajectory::make(source, revision.clone(), refinement, &recorded.trajectory)
            .map_err(RefineError::Refused)?;
    let id = derived.store(project).map_err(RefineError::one)?;
    let event = AnnotationEvent::now(
        recorded.trace,
        Annotation::Commit {
            derived: id.clone(),
            revision: revision.unwrap_or_else(|| splinter_core::digest::digest_of(&request.edits)),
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
