// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose every run is found
// again and summarised from its own records, for its clients. If your team
// needs expertise in managing many machine-learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The run directories under some roots, each summarised from its own
//! records: its recipe, how many stages are in each state, when it last
//! changed and who holds (or last held) its controller lease.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::QueryError;
use crate::run::ReadFrom;

/// How deep under a root a run directory is looked for; a run directory is
/// not looked into.
pub const MAX_RUN_DEPTH: usize = 4;

/// How many of a run's stages the run state holds in each state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageCounts {
    /// Stages the run state knows.
    pub total: u64,
    /// Committed.
    pub completed: u64,
    /// Running.
    pub running: u64,
    /// Begun and waiting.
    pub pending: u64,
    /// Failed (a resume may retry them).
    pub failed: u64,
}

/// The controller lease of a run as it stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    /// Who holds, or last held, it.
    pub owner: String,
    /// When it lapses, or lapsed, in Unix seconds.
    pub expires_at: u64,
}

/// One run directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    /// The run directory, as found under its root.
    pub path: PathBuf,
    /// Its recipe's name; absent when its recipe cannot be read.
    pub recipe: Option<String>,
    /// Its stages by state.
    pub stages: StageCounts,
    /// When a stage last changed, in Unix seconds; absent before any did.
    pub updated_at: Option<u64>,
    /// Its controller lease; absent when no controller ever took it.
    pub lease: Option<Lease>,
    /// Whether it finished (its run manifest is written).
    pub finished: bool,
    /// Where its state was read from: its database on its controller's
    /// host, its plain files on any other.
    pub read_from: ReadFrom,
}

/// The run directories under `roots` (each root itself included), down to
/// [`MAX_RUN_DEPTH`] levels, in path order, each read by a reader on the
/// host `host` (`crate::run::read_run`).
///
/// # Errors
/// A root cannot be read, or a run's state cannot.
pub fn runs(roots: &[PathBuf], host: &str) -> Result<Vec<RunSummary>, QueryError> {
    let mut found = Vec::new();
    for root in roots {
        if !root.is_dir() {
            return Err(QueryError::NotFound(format!(
                "{} is not a directory",
                root.display()
            )));
        }
        find(root, 0, &mut found)?;
    }
    found.sort();
    found.dedup();
    found.iter().map(|run| summary(run, host)).collect()
}

fn find(dir: &Path, depth: usize, found: &mut Vec<PathBuf>) -> Result<(), QueryError> {
    if crate::run::is_run(dir) {
        found.push(dir.to_path_buf());
        return Ok(());
    }
    if depth >= MAX_RUN_DEPTH {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(|e| QueryError::read(dir, e))?;
    for entry in entries.flatten() {
        // A link is not followed: it could lead out of the roots or round.
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            find(&entry.path(), depth + 1, found)?;
        }
    }
    Ok(())
}

fn summary(run: &Path, host: &str) -> Result<RunSummary, QueryError> {
    let recipe = std::fs::read_to_string(run.join(crate::run::RECIPE_FILE))
        .ok()
        .and_then(|text| crate::graph::parse(&text).ok())
        .map(|recipe| recipe.name);
    let mut stages = StageCounts::default();
    let mut updated_at = None;
    let (read_from, snapshot) =
        crate::run::snapshot_of(run, host, splinter_core::clock::unix_now())
            .map_err(|e| QueryError::read(run, e))?;
    let lease = snapshot
        .as_ref()
        .and_then(|s| s.lease.clone())
        .map(|l| Lease {
            owner: l.owner,
            expires_at: l.expires_at,
        });
    for stage in snapshot.map(|s| s.stages).unwrap_or_default() {
        let record = stage.record;
        stages.total += 1;
        match record.state.as_str() {
            "completed" => stages.completed += 1,
            "running" => stages.running += 1,
            "failed" => stages.failed += 1,
            _ => stages.pending += 1,
        }
        updated_at = updated_at.max(Some(record.updated_at));
    }
    Ok(RunSummary {
        path: run.to_path_buf(),
        recipe,
        stages,
        updated_at,
        lease,
        finished: run.join(crate::run::RUN_MANIFEST).is_file(),
        read_from,
    })
}
