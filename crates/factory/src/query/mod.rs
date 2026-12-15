// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning runs that a script, an agent or a
// terminal interface can read back in full without knowing how they are
// stored, for its clients. If your team needs expertise in machine-readable
// interfaces to machine-learning pipelines, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Typed, bounded reads of factory run directories: what a script, an agent
//! runtime or a terminal interface reads a run's state with, never the text
//! output or the database schema.
//!
//! - [`runs`]: the run directories under some roots, each with its recipe
//!   and how many of its stages are in each state;
//! - [`stages`]: a run's stages, each with its operation, state, where its
//!   product came from ([`StageOrigin`]), timings and product digest;
//! - [`trials`] and [`trial`]: an attempt stage's trials by page, filtered
//!   ([`TrialFilter`]), and one trial with its trace parsed into steps;
//! - [`arm_trials`] and [`arm_trial`]: an evaluation arm's trials, from
//!   the product its result names, filtered and paged, and one opened, the
//!   same way;
//! - [`records`]: a dataset's records by page, each with the provenance the
//!   dataset recorded for it;
//! - [`release`] and [`supervised_step`]: from a release to the dataset
//!   that trained what it promoted, and from a dataset record to the trace
//!   step a supervised message renders, with its tool calls and its
//!   trial's grade;
//! - [`progress`], [`evaluations`] and [`events`]: a training stage's
//!   progress, a run's evaluations, and its event log after a line;
//! - [`compare::runs`]: two or more runs' evaluations side by side, paired
//!   per task only where nothing makes them incomparable;
//! - [`compute::recorded`]: what a run records of where it ran (the
//!   devices of its training stages, the brain servers its stages reached,
//!   its baseline record), nothing sampled;
//! - [`campaign`]: a loop's generations, a study's arms and a probe's
//!   result, as the campaign verbs left them;
//! - [`views`]: saved views (`splinter.view/v1`), named queries kept in a
//!   project, run through these same functions.
//!
//! **Bounded.** A listing is read a line at a time and returned by
//! [`Page`] (at most [`MAX_PAGE_SIZE`] items), with the total that matched;
//! a trace is parsed whole only up to [`MAX_TRACE_BYTES`].
//!
//! **Confined.** Every path read is inside the run directory: a stage key, a
//! dataset name or a trace path that is absolute, names `..` or leads
//! through a link outside the run is refused ([`crate::view::confined`]).
//!
//! **Sealed material is refused by type.** A protected evaluation's product
//! (`protected: true` in its result: the examiner's signed verdict and what
//! it examined) is the examiner's, and only its signed aggregate is ever
//! returned (through [`evaluations`]); asking any other verb for such a
//! stage is refused as [`QueryError::Sealed`]. No verb returns a task's
//! files (its hidden tests or solution) or a trial's native files.
//!
//! **Untrusted text is data.** Task ids, trace content, tool arguments and
//! results come back as strings and values exactly as recorded; nothing is
//! interpreted, and a reader that draws them sanitises them itself.

mod arms;
pub mod campaign;
pub mod compute;
pub mod costs;
mod events;
mod records;
mod release;
mod runs;
mod sealed;
mod stages;
mod trace;
mod trials;
pub mod views;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub use crate::observe::capability::Evaluation;
pub use crate::observe::compare;
pub use crate::observe::progress::{
    Checkpoint, Checkpoints, Progress, ProgressPoint, ProgressSource,
};
pub use arms::{arm_trial, arm_trials, ArmSide, ArmTrials};
pub use events::{events, Event, Events};
pub use records::{records, Record, RecordProvenance, Split};
pub use release::{release, supervised_step, ReleaseOrigin, SupervisedStep, TrainedFrom};
pub use runs::{runs, Lease, RunSummary, StageCounts, MAX_RUN_DEPTH};
pub use stages::{interactive_stages, stages, stages_read, StageOrigin, StageRow};
pub use trace::{Trace, TraceStep, TraceToolCall, TraceUsage, MAX_TRACE_BYTES};
pub use trials::{trial, trials, FilterError, TrialDetail, TrialFilter, TrialRow};

/// How many items a page holds when none is asked for.
pub const DEFAULT_PAGE_SIZE: u64 = 50;
/// The most items one page may hold.
pub const MAX_PAGE_SIZE: u64 = 1000;

/// Why a query could not be answered.
#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    /// The request is malformed or names something it may not (a path
    /// outside the run, a page too large, a filter that does not parse).
    #[error("{0}")]
    Refused(String),
    /// The request names a stage whose product is sealed exam material.
    #[error("{0} is sealed exam material: only its signed aggregate is read (query evaluations)")]
    Sealed(String),
    /// What it names does not exist.
    #[error("{0}")]
    NotFound(String),
    /// A file of the run could not be read.
    #[error("{path}: {reason}")]
    Read {
        /// The file.
        path: PathBuf,
        /// Why.
        reason: String,
    },
}

impl QueryError {
    pub(crate) fn read(path: &Path, reason: impl ToString) -> Self {
        Self::Read {
            path: path.to_path_buf(),
            reason: reason.to_string(),
        }
    }
}

impl From<crate::view::ReadError> for QueryError {
    fn from(e: crate::view::ReadError) -> Self {
        Self::Read {
            path: e.path,
            reason: e.message,
        }
    }
}

/// Whether `stage` of the run in `run`, or a stage it is nested under, is
/// a protected evaluation: its material is sealed, so nothing reads,
/// reviews or replays it item by item. A key that leads outside the run is
/// sealed too.
#[must_use]
pub fn is_sealed(run: &Path, stage: &str) -> bool {
    sealed::refuse(run, stage).is_err()
}

/// Which items of a listing to return: `limit` items from the `offset`th.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Page {
    /// How many matching items to skip.
    pub offset: u64,
    /// How many to return, 1 to [`MAX_PAGE_SIZE`].
    pub limit: u64,
}

impl Default for Page {
    fn default() -> Self {
        Self {
            offset: 0,
            limit: DEFAULT_PAGE_SIZE,
        }
    }
}

impl Page {
    /// `limit` items from the `offset`th.
    ///
    /// # Errors
    /// `limit` is 0 or above [`MAX_PAGE_SIZE`].
    pub fn new(offset: u64, limit: u64) -> Result<Self, QueryError> {
        if limit == 0 || limit > MAX_PAGE_SIZE {
            return Err(QueryError::Refused(format!(
                "a page holds 1 to {MAX_PAGE_SIZE} items, not {limit}"
            )));
        }
        Ok(Self { offset, limit })
    }

    /// Page `number` (from 1) of pages of `size` items.
    ///
    /// # Errors
    /// `number` is 0, or `size` is out of range.
    pub fn numbered(number: u64, size: u64) -> Result<Self, QueryError> {
        if number == 0 {
            return Err(QueryError::Refused("pages are numbered from 1".into()));
        }
        Self::new((number - 1).saturating_mul(size), size)
    }
}

/// One page of a listing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paged<T> {
    /// The items of the page, in the listing's order.
    pub items: Vec<T>,
    /// The offset of the first item.
    pub offset: u64,
    /// The page size asked for.
    pub limit: u64,
    /// How many items matched in all.
    pub total: u64,
    /// The offset of the next page, when there is one.
    pub next: Option<u64>,
}

/// Collects one page out of a stream of matching items, holding only the
/// page.
pub(crate) struct Pager<T> {
    page: Page,
    seen: u64,
    items: Vec<T>,
}

impl<T> Pager<T> {
    pub(crate) fn new(page: Page) -> Self {
        Self {
            page,
            seen: 0,
            items: Vec::new(),
        }
    }

    /// Whether the next matching item falls on the page.
    pub(crate) fn wants(&self) -> bool {
        self.seen >= self.page.offset && self.seen < self.page.offset + self.page.limit
    }

    /// Counts one matching item, keeping it when it is on the page; `make`
    /// is called only then.
    pub(crate) fn push_with(
        &mut self,
        make: impl FnOnce() -> Result<T, QueryError>,
    ) -> Result<(), QueryError> {
        if self.wants() {
            self.items.push(make()?);
        }
        self.seen += 1;
        Ok(())
    }

    pub(crate) fn finish(self) -> Paged<T> {
        let end = self.page.offset + self.page.limit;
        Paged {
            items: self.items,
            offset: self.page.offset,
            limit: self.page.limit,
            total: self.seen,
            next: (self.seen > end).then_some(end),
        }
    }
}

/// A training stage's progress with one page of its points: what
/// `query progress` prints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgressPage {
    /// The stage key.
    pub stage: String,
    /// Where it was read from.
    pub source: ProgressSource,
    /// The file, relative to the run directory; absent when none is kept.
    pub file: Option<String>,
    /// The lines read.
    pub frames: u64,
    /// Lines that were not a JSON object.
    pub unreadable: u64,
    /// The step frames of the page, in the order sent.
    pub points: Paged<ProgressPoint>,
    /// The checkpoints its report records and the step selected, once the
    /// stage is committed and its trainer monitored any.
    #[serde(default)]
    pub checkpoints: Option<Checkpoints>,
}

/// The progress of the training stage `stage` of the run `run`, its points
/// by page (`observe::progress`, read from its product or working
/// directory), with its checkpoints and selected step once it is committed.
///
/// # Errors
/// The stage key leads outside the run or names sealed material, or its file
/// cannot be read.
pub fn progress(run: &Path, stage: &str, page: Page) -> Result<ProgressPage, QueryError> {
    sealed::refuse(run, stage)?;
    let mut read = crate::observe::progress::progress_of(run, stage).map_err(observed)?;
    let mut pager = Pager::new(page);
    for point in std::mem::take(&mut read.points) {
        pager.push_with(|| Ok(point))?;
    }
    let checkpoints = match read.source {
        ProgressSource::Committed => {
            crate::observe::progress::checkpoints_of(run, stage).map_err(observed)?
        }
        ProgressSource::Working | ProgressSource::Absent => None,
    };
    Ok(ProgressPage {
        stage: read.stage,
        source: read.source,
        file: read.file,
        frames: read.frames,
        unreadable: read.unreadable,
        points: pager.finish(),
        checkpoints,
    })
}

/// The evaluations of the run `run` as `observe` reads them (decision, arms,
/// paired outcomes and the interval of the per-task difference, bootstrapped
/// from `seed`): a protected evaluation's signed aggregate, never its items.
///
/// # Errors
/// The run's recipe cannot be read.
pub fn evaluations(run: &Path, seed: u64) -> Result<Vec<Evaluation>, QueryError> {
    crate::run::require_run(run).map_err(|e| QueryError::NotFound(e.to_string()))?;
    let observed = crate::observe::observe(
        run,
        &crate::observe::Options {
            seed,
            utilisation: None,
        },
    )
    .map_err(observed)?;
    let mut out = Vec::new();
    for generation in observed.generations {
        for evaluation in generation.evaluations {
            if !out.iter().any(|e: &Evaluation| e.stage == evaluation.stage) {
                out.push(evaluation);
            }
        }
    }
    Ok(out)
}

fn observed(e: crate::observe::ObserveError) -> QueryError {
    match e {
        crate::observe::ObserveError::Read { path, reason } => QueryError::Read { path, reason },
    }
}

/// The run directory `run`, required to be a run.
pub(crate) fn require(run: &Path) -> Result<(), QueryError> {
    crate::run::require_run(run).map_err(|e| QueryError::NotFound(e.to_string()))
}

/// The directory of the stage `key` of `run`, confined to it.
pub(crate) fn stage_dir(run: &Path, key: &str) -> Result<PathBuf, QueryError> {
    require(run)?;
    crate::view::confined(run, key).map_err(|e| QueryError::Refused(e.to_string()))
}
