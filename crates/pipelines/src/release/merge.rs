// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! An adapter release folded into its base by brain (its `merge` job):
//! the adapter checked against the release, the merged checkpoint's
//! weights checked against the digest brain reported, and a record that
//! relates the checkpoint to its release and candidate (`merged.json`,
//! beside it). Nothing is converted here: the weights are brain's.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};
use splinter_orchestrator::releases::ReleasedArtifact;

use super::standalone::{named_release, verified_artifact};
use crate::train::Trainer;
use splinter_agent::CancelToken;

/// The record of a merge, beside the merged checkpoint's directory.
pub const MERGED_FILE: &str = "merged.json";

/// A release merged into its base.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Merged {
    /// The release.
    pub release: ReleaseId,
    /// The candidate it was.
    pub candidate: String,
    /// The base it was folded into, as brain's model store names it.
    pub base_model: String,
    /// The base checkpoint it was folded into.
    pub base: PathBuf,
    /// The digest of the base checkpoint file the adapter was trained against.
    pub base_digest: Digest,
    /// The adapter's digest.
    pub adapter_digest: Digest,
    /// The merged checkpoint's directory, as brain installed it.
    pub checkpoint: PathBuf,
    /// Its weights file.
    pub weights: PathBuf,
    /// Its weights' digest, as brain reported it and as the file hashes.
    pub weights_digest: Digest,
    /// Where the record was written.
    pub record: PathBuf,
}

/// Folds the adapter of the release `wanted` (an alias, an id or a unique
/// prefix) into its base through `trainer` (brain's `merge` job), with the
/// checkpoint under `out` (a directory that does not exist yet) and its
/// record there.
///
/// # Errors
/// No such release, it is not an adapter, its artifact is missing or
/// changed, `out` exists, brain refuses or fails the merge, or the weights
/// it wrote are not the ones it reported.
pub fn merge(
    ctx: &Context,
    trainer: &dyn Trainer,
    wanted: &str,
    out: &Path,
    cancel: &CancelToken,
) -> Result<Merged, OrchestratorError> {
    let release = named_release(ctx, wanted)?;
    let ReleasedArtifact::Adapter {
        base_model,
        base_digest,
        adapter_digest,
        ..
    } = &release.manifest.artifact
    else {
        return Err(OrchestratorError::Refused(format!(
            "release {} is a full checkpoint already: there is no adapter to merge",
            release.id
        )));
    };
    verified_artifact(&release)?;
    if out.exists() {
        return Err(OrchestratorError::Refused(format!(
            "{} exists; a merge writes a new directory",
            out.display()
        )));
    }
    // The base the release's generation sits on: the consolidation it
    // continues, else the configured base.
    let base = match release.base_release() {
        Some(consolidation) => ctx.generation_base(&consolidation)?,
        None => ctx.config().policy_base.clone(),
    };
    std::fs::create_dir_all(out).map_err(io(out))?;
    let checkpoint = trainer.merge(
        ctx,
        &base,
        &release.artifact,
        &out.join("checkpoint"),
        cancel,
    )?;
    let reported = Digest::parse(&checkpoint.weights_digest).map_err(|e| {
        OrchestratorError::Refused(format!("brain reported no weights digest: {e}"))
    })?;
    let file = std::fs::File::open(&checkpoint.weights).map_err(io(&checkpoint.weights))?;
    let actual = Digest::sha256_of_reader(file).map_err(io(&checkpoint.weights))?;
    if actual != reported {
        return Err(OrchestratorError::Refused(format!(
            "the merged weights {} hash to {actual}, not the {reported} brain reported",
            checkpoint.weights.display()
        )));
    }
    let merged = Merged {
        release: release.id.clone(),
        candidate: release.manifest.candidate.clone(),
        base_model: base_model.clone(),
        base,
        base_digest: base_digest.clone(),
        adapter_digest: adapter_digest.clone(),
        checkpoint: checkpoint.dir.clone(),
        weights: checkpoint.weights.clone(),
        weights_digest: actual,
        record: out.join(MERGED_FILE),
    };
    let text = serde_json::to_vec_pretty(&merged)
        .map_err(|e| OrchestratorError::Refused(e.to_string()))?;
    std::fs::write(&merged.record, text).map_err(io(&merged.record))?;
    Ok(merged)
}
