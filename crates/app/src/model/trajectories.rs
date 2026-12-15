// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Trajectories view's read model: a page of the project's recorded
//! trajectories, across runs, as the SDK filtered and paged them.

use super::{BatchRow, TrialKey};

/// Which page of which trajectories: the filter the SDK applies and the
/// offset of the page's first row.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrajectoriesAt {
    /// The filter, `KEY=VALUE` terms (empty: every trajectory).
    pub filter: String,
    /// The offset of the page's first row.
    pub offset: u64,
}

/// One recorded trajectory, sanitised for drawing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrajectoryRow {
    /// The trial, as the conversation viewer opens it.
    pub key: TrialKey,
    /// Its slot (`pass/task/index`), as the SDK names a trial.
    pub slot: String,
    /// The task's family, when its collection states one.
    pub family: Option<String>,
    /// The capabilities whose collections hold the task.
    pub capabilities: Vec<String>,
    /// The agent.
    pub agent: String,
    /// The model, when the trial recorded one.
    pub model: Option<String>,
    /// How it ended.
    pub status: String,
    /// `passed`, `failed` or `unverified`.
    pub verification: String,
    /// The last review decision about it.
    pub review: Option<String>,
    /// The dataset stages that admitted it.
    pub datasets: Vec<String>,
    /// The person's interventions; absent without a live session.
    pub interventions: Option<u32>,
    /// Where its refinement stands (`original`, `draft`, `committed`,
    /// `stale`, `replayed`, `verified`).
    pub refinement: String,
    /// Whether it recorded a trajectory the conversation viewer can open.
    pub has_trace: bool,
}

/// A page of trajectories.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrajectoryPage {
    /// Its rows.
    pub rows: Vec<TrajectoryRow>,
    /// The offset of its first row.
    pub offset: u64,
    /// How many trajectories the filter keeps.
    pub total: u64,
    /// The project's counterfactual batch runs, newest first, with how far
    /// each has come.
    pub batches: Vec<BatchRow>,
}
