// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories made in
// batches over many recorded trajectories, resumed where they stopped, for
// its clients. If your team needs expertise in turning agent failures and
// detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Where each counterfactual batch run under the project's
//! `runs/counterfactuals/` stands, read from the run state alone and never
//! written, as a curation batch's progress is read
//! ([`crate::curate::batch_progress`], over the same reader): items done, failed with why, running,
//! and whether a controller still holds the run.

use std::path::Path;

use serde::Serialize;

use super::{BATCHES_DIR, BATCH_RUNS_DIR};
use crate::batch_progress::{self, progress_of_family, recipe_name, Family};

/// What a counterfactual batch does to each trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchKind {
    /// A model proposes transformations.
    Propose,
    /// A transformation that names no message is applied.
    Apply,
}

impl BatchKind {
    /// The word for what it does.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Propose => "propose",
            Self::Apply => "apply",
        }
    }
}

/// A counterfactual batch run's progress.
pub type BatchProgress = batch_progress::BatchProgress<BatchKind>;

fn kind_of(run: &Path) -> Option<BatchKind> {
    match recipe_name(run)?.strip_prefix("counterfactual-")? {
        "propose" => Some(BatchKind::Propose),
        "apply" => Some(BatchKind::Apply),
        _ => None,
    }
}

const FAMILY: Family<BatchKind> = Family {
    runs: BATCH_RUNS_DIR,
    inputs: BATCHES_DIR,
    kind_of,
    stage_of: BatchKind::as_str,
};

/// The counterfactual batch runs of `project` as of `now` (Unix seconds),
/// newest first and bounded, read by a reader on the host `host` as a run
/// is read.
#[must_use]
pub fn batch_progress(project: &Path, host: &str, now: u64) -> Vec<BatchProgress> {
    progress_of_family(project, host, now, &FAMILY)
}
