// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Grading and curating the trajectories a project's runs recorded: what a
//! person, a script or the workbench calls, over the project's runs and its
//! curation records ([`crate::curation`] holds the formats).
//!
//! - [`grade_by_code`], [`grade_by_person`], [`grades`] and
//!   [`disagreements`]: grades kept apart from the verifier's verdict, a
//!   person's apart from the model's.
//! - [`record_example`] and [`examples`]: a person's review of a trajectory
//!   kept as a curation example.
//! - [`run_batch`]: a policy applied to a selection of trajectories by a
//!   factory run of `curation.grade` or `curation.propose`, one item per
//!   trajectory, each stored as it completes; an interrupted batch
//!   continues without asking again about a trajectory whose input did not
//!   change.
//! - [`batch_progress`]: where each batch run stands, read from its run
//!   state alone.
//! - [`calibrate`]: the decision model measured on a labelled collection
//!   none of its examples come from.
//! - [`queue`] and [`decide`]: where each trajectory stands, and a person's
//!   verdict on a proposal written through the review and annotation files.
//! - [`decision_dataset`] and [`compare_decision_models`]: reviewed
//!   examples projected into a training set for a separate decision model,
//!   and a candidate measured against the current one.
//! - [`plan_decision_training`] and [`release_decision_model`]: a decision
//!   model trained from the examples by a generated recipe, served from its
//!   adapter, calibrated, compared and released only when it meets every
//!   criterion.
//!
//! A trial is named as the query verbs name it ([`TrialName`]); its
//! recorded trajectory and run are never changed.

mod batch;
mod calibrate;
mod dataset;
mod decision_model;
mod grade;
mod progress;
mod review;

use std::path::{Path, PathBuf};

use serde::Serialize;

pub use batch::{
    import_batch, import_batches, plan_batch, preview_batch, run_batch, BatchKind, BatchPlan,
    BatchReport, BatchRequest, BATCH_RUNS_DIR, DEFAULT_CONCURRENCY,
};
pub use calibrate::{calibrate, calibrations, labels, CalibrateRequest};
pub use dataset::{
    compare_decision_models, decision_dataset, DatasetRequest, DecisionDataset, ModelComparison,
    DEFAULT_VALIDATION_SHARE,
};
pub use decision_model::{
    decision_models, decision_training, plan_decision_training, release_decision_model,
    released_decision_model, write_decision_dataset, DecisionModelOutcome, DecisionModelRelease,
    DecisionReleaseRequest, DecisionTraining, DecisionTrainingRequest, DECISION_MODELS_DIR,
    DECISION_RUNS_DIR,
};
pub use grade::{disagreements, grade_by_code, grade_by_person, grades, PersonGrade};
pub use progress::{
    batch_progress, BatchProgress, BatchState, FailedItem, MAX_BATCHES, MAX_FAILURES,
    MAX_REASON_CHARS,
};
pub use review::{
    accept_routine, check_decision, decide, examples, queue, record_example, ExampleRequest, Queue,
    QueueEntry, Verdict,
};

use crate::curation::grading::GradingPolicy;
use crate::curation::item::CurationItem;
use crate::curation::policy::{policy_path, CurationPolicy};
use crate::project_records::RecordError;
use crate::query::{self, Page, QueryError, TrialFilter};
use crate::refine::TrialName;
use crate::trajectories::{self, RefineError};

/// Why a curation operation is refused.
#[derive(Debug, thiserror::Error)]
pub enum CurateError {
    /// A trial or a run cannot be read.
    #[error(transparent)]
    Query(#[from] QueryError),
    /// A record cannot be kept or read.
    #[error(transparent)]
    Record(#[from] RecordError),
    /// The request cannot be honoured; every reason, in order.
    #[error("{}", .0.join("; "))]
    Refused(Vec<String>),
}

impl CurateError {
    pub(crate) fn one(why: impl Into<String>) -> Self {
        Self::Refused(vec![why.into()])
    }
}

impl From<RefineError> for CurateError {
    fn from(e: RefineError) -> Self {
        match e {
            RefineError::Query(q) => Self::Query(q),
            RefineError::Refused(why) => Self::Refused(why),
        }
    }
}

/// The item of the trial `trial` of `project`: its recorded trajectory
/// read whole and checked against its digest, its run named relative to
/// the project.
///
/// # Errors
/// The trial cannot be read or recorded no trajectory.
pub fn item_of(project: &Path, trial: &TrialName) -> Result<CurationItem, CurateError> {
    let recorded = trajectories::recorded(trial)?;
    let name = TrialName {
        run: trajectories::run_name(project, &trial.run).into(),
        ..trial.clone()
    };
    Ok(CurationItem::new(
        name,
        &recorded.trial,
        recorded.trace,
        recorded.trajectory,
    ))
}

/// The trial `name` names in `project`, with a run named relative to the
/// project resolved against it.
#[must_use]
pub fn in_project(project: &Path, name: &TrialName) -> TrialName {
    TrialName {
        run: if name.run.is_absolute() {
            name.run.clone()
        } else {
            project.join(&name.run)
        },
        ..name.clone()
    }
}

/// Every trial of the attempt stage `stage` of `run` that `filter`
/// matches, in slot order.
///
/// # Errors
/// The stage cannot be read.
pub fn select(
    run: &Path,
    stage: &str,
    filter: &TrialFilter,
) -> Result<Vec<TrialName>, CurateError> {
    let mut out = Vec::new();
    let mut offset = 0;
    loop {
        let page = query::trials(run, stage, Page::new(offset, query::MAX_PAGE_SIZE)?, filter)?;
        for row in &page.items {
            let slot = &row.trial.slot;
            out.push(TrialName {
                run: run.to_path_buf(),
                stage: stage.to_owned(),
                slot: format!("{}/{}/{}", slot.pass, slot.task, slot.slot),
            });
        }
        match page.next {
            Some(next) => offset = next,
            None => return Ok(out),
        }
    }
}

fn read_text(path: &Path) -> Result<String, CurateError> {
    std::fs::read_to_string(path).map_err(|e| CurateError::one(format!("{}: {e}", path.display())))
}

/// The curation policy `name` of `project` (`policies/NAME.yaml`, or a
/// path), with its text.
///
/// # Errors
/// It cannot be read or is not a valid policy.
pub fn curation_policy(
    project: &Path,
    name: &str,
) -> Result<(CurationPolicy, String), CurateError> {
    let path = policy_path(project, name);
    let text = read_text(&path)?;
    let policy = CurationPolicy::parse(&text).map_err(|why| {
        CurateError::Refused(
            why.into_iter()
                .map(|w| format!("{}: {w}", path.display()))
                .collect(),
        )
    })?;
    Ok((policy, text))
}

/// The grading policy `name` of `project`, with its text.
///
/// # Errors
/// It cannot be read or is not a valid policy.
pub fn grading_policy(project: &Path, name: &str) -> Result<(GradingPolicy, String), CurateError> {
    let path = policy_path(project, name);
    let text = read_text(&path)?;
    let policy = GradingPolicy::parse(&text).map_err(|why| {
        CurateError::Refused(
            why.into_iter()
                .map(|w| format!("{}: {w}", path.display()))
                .collect(),
        )
    })?;
    Ok((policy, text))
}

/// Every problem of the policy file `path`: a grading or a curation policy,
/// told apart by its `schema`; none when it is valid.
///
/// # Errors
/// It cannot be read, is not YAML, or names neither schema.
pub fn policy_problems(path: &Path) -> Result<Vec<String>, CurateError> {
    let text = read_text(path)?;
    policy_text_problems(&text)
        .map_err(|why| CurateError::one(format!("{}: {why}", path.display())))
}

/// What a policy text (YAML) is: a grading or a curation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyKind {
    /// `splinter.grading-policy/v1`.
    Grading,
    /// `splinter.curation-policy/v1`.
    Curation,
}

/// What the policy text `text` is, and every problem of it; none when it
/// is valid.
///
/// # Errors
/// It is not YAML, or names neither schema.
pub fn policy_text_problems(text: &str) -> Result<Vec<String>, String> {
    policy_text(text).map(|(_, problems)| problems)
}

fn policy_text(text: &str) -> Result<(PolicyKind, Vec<String>), String> {
    use crate::curation::grading::GRADING_POLICY_SCHEMA;
    use crate::curation::policy::CURATION_POLICY_SCHEMA;
    let doc: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
    match doc.get("schema").and_then(serde_yaml::Value::as_str) {
        Some(GRADING_POLICY_SCHEMA) => Ok((
            PolicyKind::Grading,
            GradingPolicy::parse(text).err().unwrap_or_default(),
        )),
        Some(CURATION_POLICY_SCHEMA) => Ok((
            PolicyKind::Curation,
            CurationPolicy::parse(text).err().unwrap_or_default(),
        )),
        other => Err(format!(
            "schema {} is neither {GRADING_POLICY_SCHEMA} nor {CURATION_POLICY_SCHEMA}",
            other.unwrap_or("(none)")
        )),
    }
}

/// A policy file of a project, as the workbench lists it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PolicyFile {
    /// Its name: the file's stem.
    pub name: String,
    /// The file, relative to the project.
    pub file: PathBuf,
    /// What it is, when it reads as either policy.
    pub kind: Option<PolicyKind>,
    /// Its version, when it states one.
    pub version: Option<u64>,
    /// Every problem; none when it is valid.
    pub problems: Vec<String>,
}

/// Every policy file of `project` (`policies/*.yaml`), by name.
#[must_use]
pub fn policy_files(project: &Path) -> Vec<PolicyFile> {
    let dir = project.join(crate::curation::POLICIES_DIR);
    let mut found: Vec<PolicyFile> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "yaml" || e == "yml"))
        .map(|path| {
            let name = path
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let file = path.strip_prefix(project).unwrap_or(&path).to_path_buf();
            let (kind, version, problems) = match std::fs::read_to_string(&path) {
                Err(e) => (None, None, vec![e.to_string()]),
                Ok(text) => {
                    let version = serde_yaml::from_str::<serde_yaml::Value>(&text)
                        .ok()
                        .and_then(|d| d.get("version").and_then(serde_yaml::Value::as_u64));
                    match policy_text(&text) {
                        Ok((kind, problems)) => (Some(kind), version, problems),
                        Err(why) => (None, version, vec![why]),
                    }
                }
            };
            PolicyFile {
                name,
                file,
                kind,
                version,
                problems,
            }
        })
        .collect();
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}
