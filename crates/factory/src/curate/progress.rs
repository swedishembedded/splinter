// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a long batch can be watched from any machine and a
// stalled one is seen as stalled, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Where each batch run under the project's `runs/curation/` stands, read
//! from the run state alone and never written: how many of its items are
//! done, how many failed and why, and whether its controller is gone.
//!
//! A batch's items are the run's `_items/STAGE/ID` stages; the batch's size
//! is the items its inputs hold. A read is bounded: the newest
//! [`MAX_BATCHES`] runs, and [`MAX_FAILURES`] failed items named per batch
//! with each reason cut to [`MAX_REASON_CHARS`].

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::batch::{BatchKind, BATCHES_DIR, BATCH_RUNS_DIR};
use crate::run::{read_run, RECIPE_FILE};

/// The most batch runs one read reports, the newest first.
pub const MAX_BATCHES: usize = 20;
/// The most failed items one batch names; its count holds all of them.
pub const MAX_FAILURES: usize = 10;
/// The longest reason kept for a failed item, in characters.
pub const MAX_REASON_CHARS: usize = 200;

/// Where a batch run stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchState {
    /// Started; its run state holds nothing yet.
    Starting,
    /// A controller holds its run and is asking.
    Running,
    /// Not finished and no controller holds it: it needs the same request
    /// again to continue.
    Stalled,
    /// Every item was asked about and its stage committed.
    Finished,
    /// Its stage ended with failed items, or failed as a whole.
    Failed,
}

/// One item of a batch that failed, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FailedItem {
    /// The item's id (its trace's short digest).
    pub item: String,
    /// Why, the first line of the failure cut to [`MAX_REASON_CHARS`].
    pub why: String,
}

/// A batch run's progress.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BatchProgress {
    /// The batch's identity: its run's and its inputs' directory name.
    pub id: String,
    /// What it asks.
    pub kind: BatchKind,
    /// Its run directory.
    pub run: PathBuf,
    /// Where it stands.
    pub state: BatchState,
    /// How many trajectories it asks about; absent when its inputs are not
    /// in the project.
    pub total: Option<u64>,
    /// Items committed.
    pub done: u64,
    /// Items being asked now.
    pub running: u64,
    /// Items that failed, all of them.
    pub failed: u64,
    /// The first [`MAX_FAILURES`] failed items, by id.
    pub failures: Vec<FailedItem>,
}

/// The batch runs of `project` as of `now` (Unix seconds), newest first, up
/// to [`MAX_BATCHES`], read by a reader on the host `host` as a run is
/// read. A directory that holds no batch run, or a run whose state cannot
/// be read, is left out.
#[must_use]
pub fn batch_progress(project: &Path, host: &str, now: u64) -> Vec<BatchProgress> {
    let Ok(entries) = std::fs::read_dir(project.join(BATCH_RUNS_DIR)) else {
        return Vec::new();
    };
    let mut runs: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|e| crate::run::is_run(&e.path()))
        .map(|e| {
            let at = e
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (at, e.path())
        })
        .collect();
    runs.sort_by(|a, b| b.cmp(a));
    runs.into_iter()
        .filter_map(|(_, run)| progress_of(project, &run, host, now))
        .take(MAX_BATCHES)
        .collect()
}

fn kind_of(run: &Path) -> Option<BatchKind> {
    let text = std::fs::read_to_string(run.join(RECIPE_FILE)).ok()?;
    let name = crate::graph::parse(&text).ok()?.name;
    match name.strip_prefix("curation-")? {
        "propose" => Some(BatchKind::Propose),
        "grade" => Some(BatchKind::Grade),
        _ => None,
    }
}

fn items_in(project: &Path, id: &str) -> Option<u64> {
    let dir = project.join(BATCHES_DIR).join(id).join("items");
    let entries = std::fs::read_dir(dir).ok()?;
    Some(entries.flatten().count() as u64)
}

fn first_line(why: &str) -> String {
    let line = why.lines().next().unwrap_or_default().trim();
    line.chars().take(MAX_REASON_CHARS).collect()
}

fn progress_of(project: &Path, run: &Path, host: &str, now: u64) -> Option<BatchProgress> {
    let kind = kind_of(run)?;
    let id = run.file_name()?.to_str()?.to_owned();
    let reading = read_run(run, host, now).ok()?;
    let prefix = format!("_items/{}/", kind.stage());
    let mut progress = BatchProgress {
        id: id.clone(),
        kind,
        run: run.to_path_buf(),
        state: BatchState::Starting,
        total: items_in(project, &id),
        done: 0,
        running: 0,
        failed: 0,
        failures: Vec::new(),
    };
    let mut stage_state = None;
    for stage in &reading.stages {
        if let Some(item) = stage.key.strip_prefix(&prefix) {
            match stage.state.as_str() {
                "completed" => progress.done += 1,
                "running" => progress.running += 1,
                "failed" => {
                    progress.failed += 1;
                    if progress.failures.len() < MAX_FAILURES {
                        progress.failures.push(FailedItem {
                            item: item.to_owned(),
                            why: first_line(stage.error.as_deref().unwrap_or("no reason recorded")),
                        });
                    }
                }
                _ => {}
            }
        } else if stage.key == kind.stage() {
            stage_state = Some(stage.state.as_str());
        }
    }
    progress.state = match (stage_state, &reading.lease) {
        (Some("completed"), _) => BatchState::Finished,
        (Some("failed"), _) => BatchState::Failed,
        _ if reading.stages.is_empty() => BatchState::Starting,
        (_, Some(lease)) if lease.live => BatchState::Running,
        _ => BatchState::Stalled,
    };
    Some(progress)
}
