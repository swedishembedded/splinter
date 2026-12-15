// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a long batch can be watched from any machine and a
// stalled one is seen as stalled, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Where each batch run of a family of batches stands (the curation batches
//! under `runs/curation/`, the counterfactual batches under
//! `runs/counterfactuals/`), read from the run state alone and never
//! written: how many of its items are done, how many failed and why, and
//! whether its controller is gone.
//!
//! A batch's items are the run's `_items/STAGE/ID` stages; the batch's size
//! is the items its inputs hold. A read is bounded: the newest
//! [`MAX_BATCHES`] runs, and [`MAX_FAILURES`] failed items named per batch
//! with each reason cut to [`MAX_REASON_CHARS`].

use std::path::{Path, PathBuf};

use serde::Serialize;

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

/// A batch run's progress; `K` is what the batch asks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BatchProgress<K> {
    /// The batch's identity: its run's and its inputs' directory name.
    pub id: String,
    /// What it asks.
    pub kind: K,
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

/// Where a family of batches keeps its runs and inputs, and how a run
/// names what it asks.
pub struct Family<K> {
    /// The directory of the batch runs, relative to the project.
    pub runs: &'static str,
    /// The directory of the batches' inputs, relative to the project; a
    /// batch's items are in `ID/items` there.
    pub inputs: &'static str,
    /// What the batch run in a directory asks; none when it is no batch of
    /// this family.
    pub kind_of: fn(&Path) -> Option<K>,
    /// The name of the stage that asks, which names its items.
    pub stage_of: fn(K) -> &'static str,
}

/// The batch runs of the family `family` in `project` as of `now` (Unix
/// seconds), newest first, up to [`MAX_BATCHES`], read by a reader on the
/// host `host` as a run is read. A directory that holds no batch run, or a
/// run whose state cannot be read, is left out.
pub fn progress_of_family<K: Copy>(
    project: &Path,
    host: &str,
    now: u64,
    family: &Family<K>,
) -> Vec<BatchProgress<K>> {
    let Ok(entries) = std::fs::read_dir(project.join(family.runs)) else {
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
        .filter_map(|(_, run)| progress_of(project, &run, host, now, family))
        .take(MAX_BATCHES)
        .collect()
}

/// The name of the recipe a run carries out.
pub fn recipe_name(run: &Path) -> Option<String> {
    let text = std::fs::read_to_string(run.join(RECIPE_FILE)).ok()?;
    crate::graph::parse(&text).ok().map(|g| g.name)
}

fn items_in<K>(project: &Path, id: &str, family: &Family<K>) -> Option<u64> {
    let dir = project.join(family.inputs).join(id).join("items");
    let entries = std::fs::read_dir(dir).ok()?;
    Some(entries.flatten().count() as u64)
}

fn first_line(why: &str) -> String {
    let line = why.lines().next().unwrap_or_default().trim();
    line.chars().take(MAX_REASON_CHARS).collect()
}

fn progress_of<K: Copy>(
    project: &Path,
    run: &Path,
    host: &str,
    now: u64,
    family: &Family<K>,
) -> Option<BatchProgress<K>> {
    let kind = (family.kind_of)(run)?;
    let stage = (family.stage_of)(kind);
    let id = run.file_name()?.to_str()?.to_owned();
    let reading = read_run(run, host, now).ok()?;
    let prefix = format!("_items/{stage}/");
    let mut progress = BatchProgress {
        id: id.clone(),
        kind,
        run: run.to_path_buf(),
        state: BatchState::Starting,
        total: items_in(project, &id, family),
        done: 0,
        running: 0,
        failed: 0,
        failures: Vec::new(),
    };
    let mut stage_state = None;
    for item in &reading.stages {
        if let Some(name) = item.key.strip_prefix(&prefix) {
            match item.state.as_str() {
                "completed" => progress.done += 1,
                "running" => progress.running += 1,
                "failed" => {
                    progress.failed += 1;
                    if progress.failures.len() < MAX_FAILURES {
                        progress.failures.push(FailedItem {
                            item: name.to_owned(),
                            why: first_line(item.error.as_deref().unwrap_or("no reason recorded")),
                        });
                    }
                }
                _ => {}
            }
        } else if item.key == stage {
            stage_state = Some(item.state.as_str());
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
