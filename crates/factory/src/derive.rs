// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data curation in which every
// derived trajectory leads back to the trial it came from, for its clients.
// If your team needs expertise in curating agent trajectories for training,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What is derived from a run's trials, through the factory's own
//! mechanisms; the trials and their run are never changed.
//!
//! - [`exclude`]: a trial left out of every later dataset that reads the
//!   project's review file, by a rejection naming its trace's digest
//!   ([`crate::review::append_trial`]); a dataset honours it through its
//!   `reviews` parameter.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::digest::digest_of;

use crate::query::{self, Page, QueryError};
use crate::review::{self, Decision, Review, PROJECT_REVIEWS};

/// A trial a derivation starts from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TrialRef {
    /// Its run directory.
    pub run: PathBuf,
    /// Its attempt stage.
    pub stage: String,
    /// Its slot (`pass/task/index`).
    pub slot: String,
    /// Its task.
    pub task: String,
    /// The attempt that finished its slot.
    pub attempt: u32,
    /// The digest of its trace.
    pub trace: String,
}

/// A trial excluded from later datasets.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Exclusion {
    /// The exclusion's own identity: the digest of the review line.
    pub id: String,
    /// The review file the rejection was appended to.
    pub review: PathBuf,
    /// The review target it names (`trial:STAGE:TASK#INDEX.ATTEMPT`).
    pub target: String,
    /// The trial it excludes.
    pub trial: TrialRef,
    /// The review line written.
    pub line: serde_json::Value,
}

/// Why a derivation is refused.
#[derive(Debug, thiserror::Error)]
pub enum DeriveError {
    /// The trial cannot be read (sealed, outside the run, not there).
    #[error(transparent)]
    Query(#[from] QueryError),
    /// The request cannot be carried out.
    #[error("{0}")]
    Refused(String),
}

/// The trial of `slot` of the attempt stage `stage` of `run`, as a
/// derivation names it.
///
/// # Errors
/// The stage is sealed, outside the run or holds no such slot; the trial
/// has no trace (it made no record to derive from).
pub fn trial_ref(run: &Path, stage: &str, slot: &str) -> Result<TrialRef, DeriveError> {
    let detail = query::trial(run, stage, slot, None, Page::new(0, 1)?)?;
    let trial = detail.row.trial;
    let trace = trial.trace.as_ref().ok_or_else(|| {
        DeriveError::Refused(format!("{stage} {slot} has no trace: it makes no record"))
    })?;
    Ok(TrialRef {
        run: run.to_path_buf(),
        stage: stage.to_owned(),
        slot: slot.to_owned(),
        task: trial.task.clone(),
        attempt: trial.attempt,
        trace: trace.digest.to_string(),
    })
}

/// Excludes the trial of `slot` of the attempt stage `stage` of `run` from
/// every later dataset that reads the review file of the task repository
/// `project` (`reviews/decisions.jsonl`): a rejection by `reviewer` naming
/// its trace, with `reason`. The run and its datasets are unchanged; an
/// approval of the same target later admits it again.
///
/// # Errors
/// The trial cannot be read or has no trace; the review file cannot be
/// written.
pub fn exclude(
    project: &Path,
    run: &Path,
    stage: &str,
    slot: &str,
    reason: &str,
    reviewer: &str,
) -> Result<Exclusion, DeriveError> {
    let trial = trial_ref(run, stage, slot)?;
    let index = slot
        .rsplit('/')
        .next()
        .and_then(|i| i.parse().ok())
        .unwrap_or_default();
    let target = review::trial_target(stage, &trial.task, index, trial.attempt);
    let file = project.join(PROJECT_REVIEWS);
    let line = review::append_trial(
        &file,
        &Review {
            run: run.file_name().map(|n| n.to_string_lossy().into_owned()),
            target: target.clone(),
            decision: Decision::Rejected,
            note: reason.to_owned(),
            reviewer: reviewer.to_owned(),
        },
        &trial.trace,
    )
    .map_err(DeriveError::Refused)?;
    Ok(Exclusion {
        id: digest_of(&line).to_string(),
        review: file,
        target,
        trial,
        line,
    })
}
