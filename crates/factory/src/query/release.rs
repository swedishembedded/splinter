// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that can be traced back to
// the graded agent step every training record came from, for its clients.
// If your team needs expertise in auditable machine-learning releases, you
// can procure our services by sending an email to info@swedishembedded.com.

//! From a release to the grade of a trial that trained it, each hop by
//! stable identity: a release stage's product names, at promotion, the
//! training stage of the candidate it promoted, the dataset stage that
//! trained it and that dataset's product digest ([`release`]); a dataset
//! record, by split and line, names the trace step each supervised message
//! renders, and that step (by id) holds its tool calls and belongs to a
//! trial (by pass, slot and trace) with its grade ([`supervised_step`]).
//!
//! What a release does not record is absent with why, never guessed: a
//! release that promoted nothing, one made before releases named their
//! training, and one whose run's dataset is no longer the product it names.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::compute::Recorded;
use super::{records, trial, Page, QueryError, Split, TraceStep, TrialRow, MAX_PAGE_SIZE};
pub use crate::champion::TrainedFrom;
use crate::champion::RELEASE_FILE;

/// A release stage and what its promoted candidate was trained on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReleaseOrigin {
    /// The run that holds the release, and the records it names.
    pub run: PathBuf,
    /// The release stage.
    pub release: String,
    /// The candidate it promoted; `None` when it promoted none.
    pub promoted: Option<String>,
    /// What that candidate was trained on, or why that is not known.
    pub trained: Recorded<TrainedFrom>,
}

/// The release stage `stage` of the run in `run` with what its promoted
/// candidate was trained on, checked against the run's dataset product as a
/// reader on the host `host` reads the run's stages.
///
/// # Errors
/// The stage is outside the run or not a committed release, or a file
/// cannot be read.
pub fn release(run: &Path, stage: &str, host: &str) -> Result<ReleaseOrigin, QueryError> {
    let view = super::stage_dir(run, stage)?;
    let path = view.join(RELEASE_FILE);
    let bytes = std::fs::read(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            QueryError::NotFound(format!("{stage} is not a committed release stage"))
        }
        _ => QueryError::read(&path, e),
    })?;
    let recorded: Value = serde_json::from_slice(&bytes).map_err(|e| QueryError::read(&path, e))?;
    let promoted = recorded["promoted"].as_str().map(str::to_owned);
    let trained = match (&promoted, recorded.get("trained_from")) {
        (None, _) => Recorded::Absent(format!("{stage} promoted no candidate")),
        (Some(name), None) => Recorded::Absent(format!(
            "{stage} promoted {name} but was made before a release named the training of what \
             it promoted"
        )),
        (Some(_), Some(named)) => {
            let named: TrainedFrom =
                serde_json::from_value(named.clone()).map_err(|e| QueryError::read(&path, e))?;
            let now = super::stages(run, host, None)?
                .into_iter()
                .find(|s| s.key == named.dataset)
                .and_then(|s| s.product);
            if now.as_deref() == Some(named.dataset_product.as_str()) {
                Recorded::Recorded(named)
            } else {
                Recorded::Absent(format!(
                    "the run's dataset {} is no longer the product {} the release names (it is {})",
                    named.dataset,
                    named.dataset_product,
                    now.as_deref().unwrap_or("not committed")
                ))
            }
        }
    };
    Ok(ReleaseOrigin {
        run: run.to_path_buf(),
        release: stage.to_owned(),
        promoted,
        trained,
    })
}

/// A dataset record's supervised message and the trace step it renders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupervisedStep {
    /// The dataset stage.
    pub dataset: String,
    /// The record's split.
    pub split: Split,
    /// The record's line in its split, from 0.
    pub line: u64,
    /// The supervised message's index among the record's messages.
    pub message: u64,
    /// The attempt stage of the trial it came from.
    pub pass: String,
    /// That trial's slot (`pass/task/index`).
    pub slot: String,
    /// The trial, with its grade: the attempt whose trace the record was
    /// made from.
    pub trial: TrialRow,
    /// The step, with its tool calls and their results.
    pub step: TraceStep,
}

/// The `supervised`-th supervised message (from 0) of the record on line
/// `line` of `split` of the dataset stage `dataset` of the run in `run`,
/// with the trace step it renders and the trial that step belongs to.
///
/// # Errors
/// The dataset or the trial's stage is sealed or outside the run; the record
/// is not there, recorded no provenance, has no such supervised message, or
/// its dataset recorded no step for it (a dataset made before the
/// projection recorded them, or an imported one); the trial or the step is
/// not in its trace.
pub fn supervised_step(
    run: &Path,
    dataset: &str,
    split: Split,
    line: u64,
    supervised: usize,
) -> Result<SupervisedStep, QueryError> {
    let record = records(run, dataset, split, Page::new(line, 1)?)?
        .items
        .into_iter()
        .next()
        .filter(|r| r.line == line)
        .ok_or_else(|| QueryError::NotFound(format!("{dataset} has no record on line {line}")))?;
    let at = format!("{dataset} line {line}");
    let provenance = record
        .provenance
        .ok_or_else(|| QueryError::NotFound(format!("{at} recorded no provenance")))?;
    let message = *provenance
        .supervised_messages
        .get(supervised)
        .ok_or_else(|| {
            QueryError::NotFound(format!(
                "{at} has {} supervised messages, not a message {supervised}",
                provenance.supervised_messages.len()
            ))
        })?;
    let step_id = provenance
        .supervised_steps
        .as_ref()
        .ok_or_else(|| {
            QueryError::NotFound(format!(
                "{at}: its dataset recorded no step for its supervised messages"
            ))
        })?
        .get(supervised)
        .copied()
        .flatten()
        .ok_or_else(|| {
            QueryError::NotFound(format!(
                "{at}: supervised message {message} matched no step of its trace"
            ))
        })?;
    let (pass, slot) = provenance
        .pass
        .zip(provenance.slot)
        .ok_or_else(|| QueryError::NotFound(format!("{at} names no trial")))?;
    // The attempt whose trace the record was made from.
    let first = trial(run, &pass, &slot, None, Page::new(0, 1)?)?;
    let traced =
        |row: &TrialRow| row.trial.trace.as_ref().map(|t| &t.path) == provenance.trace.as_ref();
    let attempt = if traced(&first.row) {
        first.row.trial.attempt
    } else {
        let mut found = None;
        for attempt in &first.attempts {
            let other = trial(run, &pass, &slot, Some(*attempt), Page::new(0, 1)?)?;
            if traced(&other.row) {
                found = Some(*attempt);
                break;
            }
        }
        found.ok_or_else(|| {
            QueryError::NotFound(format!("{at}: no attempt of {slot} has the trace it names"))
        })?
    };
    let mut offset = 0;
    loop {
        let read = trial(
            run,
            &pass,
            &slot,
            Some(attempt),
            Page::new(offset, MAX_PAGE_SIZE)?,
        )?;
        let trace = read.trace.ok_or_else(|| {
            QueryError::NotFound(format!(
                "{slot}: {}",
                read.trace_unreadable
                    .unwrap_or_else(|| "the trial recorded no trace".to_owned())
            ))
        })?;
        if let Some(step) = trace.steps.items.into_iter().find(|s| s.step_id == step_id) {
            return Ok(SupervisedStep {
                dataset: dataset.to_owned(),
                split,
                line,
                message,
                pass,
                slot,
                trial: read.row,
                step,
            });
        }
        match trace.steps.next {
            Some(next) => offset = next,
            None => {
                return Err(QueryError::NotFound(format!(
                    "{slot}: its trace has no step {step_id}"
                )))
            }
        }
    }
}
