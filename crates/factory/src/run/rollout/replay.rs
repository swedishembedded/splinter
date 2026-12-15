// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A replay attempt stage (`replay: trajectories/HEX.json`): each of its
//! tasks continues the derived trajectory the file holds, through the same
//! continuation a fork correction uses. The kept conversation is the
//! derived trajectory up to its last action that a model turn can follow (a
//! final answer is the agent's to give again); the worker runs its tool
//! calls again in a fresh sandbox through sven, so the environment is what
//! those actions make of it, and the agent goes on: with no added turn, or
//! after the one a counterfactual adds (an injected fault's notice). The
//! task's verifier grades the end, as for every attempt.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_core::digest::Digest;
use splinter_core::factory::execution::{Continuation, FileRef};
use splinter_core::factory::task::TaskRef;

use super::super::{io, stage_error, Factory, RunError};
use crate::plan::PlannedStage;
use crate::refine::DerivedTrajectory;

/// Where a replay stage keeps the conversation it continues, below its
/// pinned files.
const REPLAYS: &str = "replays";

/// The derived trajectory the attempt stage `stage` replays, as the run
/// pinned it; none for a stage that replays nothing.
pub(crate) fn pinned(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<Option<(String, Digest)>, RunError> {
    let params: crate::ops::AttemptParams =
        stage.params().map_err(|e| stage_error(&stage.key, e))?;
    params
        .replay
        .map(|path| factory.pinned(&stage.key, &path).map(|d| (path, d)))
        .transpose()
}

/// The continuation of every task of `tasks` by the derived trajectory
/// `path` of the task repository `repository` (pinned as `pinned`), written
/// below `files` (the stage's pinned files).
///
/// # Errors
/// The file changed since it was pinned, is not a derived trajectory, is of
/// another task, or holds no action a model turn can follow.
pub(crate) fn continuations(
    key: &str,
    repository: &Path,
    (path, pinned): (&str, &Digest),
    tasks: &[&TaskRef],
    files: &Path,
) -> Result<BTreeMap<String, Continuation>, RunError> {
    let file = repository.join(path);
    let bytes = std::fs::read(&file).map_err(io(&file))?;
    if &Digest::of(&bytes) != pinned {
        return Err(stage_error(
            key,
            format!("{path} changed since the run pinned it"),
        ));
    }
    let derived: DerivedTrajectory = serde_json::from_slice(&bytes)
        .map_err(|e| stage_error(key, format!("{path}: not a derived trajectory: {e}")))?;
    let kept = crate::refine::counterfactual::continued(&derived.trajectory).map_err(|_| {
        stage_error(
            key,
            format!("{path}: no step of the derived trajectory can be continued"),
        )
    })?;
    let turn = derived
        .counterfactual
        .as_ref()
        .and_then(|c| c.turn.clone())
        .unwrap_or_default();
    let pinned = derived
        .counterfactual
        .as_ref()
        .map(|c| c.pinned.clone())
        .unwrap_or_default();
    let bytes = serde_json::to_vec_pretty(&kept).map_err(|e| stage_error(key, e))?;
    let relative = format!("{REPLAYS}/{}.json", derived.id().hex());
    let written = files.join(&relative);
    if let Some(parent) = written.parent() {
        std::fs::create_dir_all(parent).map_err(io(parent))?;
    }
    std::fs::write(&written, &bytes).map_err(io(&written))?;
    let digest = Digest::sha256_of_reader(bytes.as_slice()).map_err(io(&written))?;
    let mut out = BTreeMap::new();
    for task in tasks {
        if task.id != derived.source.task {
            return Err(stage_error(
                key,
                format!(
                    "{path} replays task {}, and the stage attempts {}",
                    derived.source.task, task.id
                ),
            ));
        }
        out.insert(
            task.id.clone(),
            Continuation {
                trace: FileRef {
                    path: relative.clone(),
                    digest: digest.clone(),
                },
                prompt: turn.clone(),
                pinned: pinned.clone(),
            },
        );
    }
    Ok(out)
}
