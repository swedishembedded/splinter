// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a long batch can be watched from any machine and a
// stalled one is seen as stalled, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Where each batch run under the project's `runs/curation/` stands, read
//! from the run state alone and never written (see
//! [`crate::batch_progress`], which reads every family of batches).

use std::path::Path;

use super::batch::{BatchKind, BATCHES_DIR, BATCH_RUNS_DIR};
use crate::batch_progress::{progress_of_family, recipe_name, Family};
pub use crate::batch_progress::{
    BatchState, FailedItem, MAX_BATCHES, MAX_FAILURES, MAX_REASON_CHARS,
};

/// A curation batch run's progress.
pub type BatchProgress = crate::batch_progress::BatchProgress<BatchKind>;

/// The batch runs of `project` as of `now` (Unix seconds), newest first, up
/// to [`MAX_BATCHES`], read by a reader on the host `host` as a run is
/// read. A directory that holds no batch run, or a run whose state cannot
/// be read, is left out.
#[must_use]
pub fn batch_progress(project: &Path, host: &str, now: u64) -> Vec<BatchProgress> {
    progress_of_family(project, host, now, &CURATION)
}

const CURATION: Family<BatchKind> = Family {
    runs: BATCH_RUNS_DIR,
    inputs: BATCHES_DIR,
    kind_of,
    stage_of: BatchKind::stage,
};

fn kind_of(run: &Path) -> Option<BatchKind> {
    match recipe_name(run)?.strip_prefix("curation-")? {
        "propose" => Some(BatchKind::Propose),
        "grade" => Some(BatchKind::Grade),
        _ => None,
    }
}
