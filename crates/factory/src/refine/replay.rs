// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A derived trajectory's replay, as its run records it and as a dataset
//! checks it.
//!
//! A replay is a fork of the source trial's run with one attempt stage
//! given `replay: trajectories/HEX.json`: the worker restores the sandbox by
//! running the derived trajectory's tool calls again through sven, the agent
//! goes on from there, and the task's own verifier grades the end. The
//! replay run names the derived trajectory it replayed in [`REPLAY_FILE`].
//! A `replay` annotation event records the result; a dataset trusts it only
//! after reading the replay's trial again ([`verified`]): it must name the
//! derived trajectory, be a verified success, and carry the trace the event
//! names.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::Annotation;
use super::AnnotationEvent;

/// The file of a replay run naming what it replayed.
pub const REPLAY_FILE: &str = "replay.json";

/// What a replay run replayed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayOf {
    /// The derived trajectory.
    pub derived: Digest,
    /// The attempt stage that replayed it.
    pub stage: String,
    /// The run the derived trajectory's trial was recorded in.
    pub source: String,
}

/// The run directory `run` a replay event names, relative to `project` when
/// it is relative.
#[must_use]
pub fn run_dir(project: &Path, run: &str) -> PathBuf {
    let path = Path::new(run);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        project.join(path)
    }
}

/// Whether the replay event `event` stands: its run names the derived
/// trajectory it claims ([`REPLAY_FILE`]), and its slot's trial is a
/// verified success whose trace is the one the event names. The event's own
/// `passed` is not taken on trust.
///
/// # Errors
/// The event is no replay, or what it names cannot be read.
pub fn verified(project: &Path, event: &AnnotationEvent) -> Result<bool, String> {
    let Annotation::Replay {
        derived,
        run,
        stage,
        slot,
        replay_trace,
        ..
    } = &event.annotation
    else {
        return Err("not a replay event".into());
    };
    let dir = run_dir(project, run);
    let named = dir.join(REPLAY_FILE);
    let of: ReplayOf = serde_json::from_slice(
        &std::fs::read(&named).map_err(|e| format!("{}: {e}", named.display()))?,
    )
    .map_err(|e| format!("{}: {e}", named.display()))?;
    if &of.derived != derived || &of.stage != stage {
        return Ok(false);
    }
    let view = crate::view::confined(&dir, stage).map_err(|e| e.to_string())?;
    for trial in crate::view::read_trials(&view).map_err(|e| e.to_string())? {
        let trial = trial.map_err(|e| e.to_string())?;
        if trial.slot.to_string() == *slot {
            let trace = trial.trace.as_ref().map(|t| &t.digest);
            return Ok(trial.verified_success()
                && trace.is_some()
                && trace == replay_trace.as_ref());
        }
    }
    Ok(false)
}
