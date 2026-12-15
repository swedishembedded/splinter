// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! An adapter release, the store's or a run's, folded into its base by
//! brain (its `merge` job):
//! the adapter checked against the release, the merged checkpoint's
//! weights checked against the digest brain reported, and a record that
//! relates the checkpoint to its release and candidate (`merged.json`,
//! beside it), written last: the merge is complete once it is there.
//! Nothing is converted here: the weights are brain's.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};

use super::model::ModelRelease;
use crate::train::Trainer;
use splinter_agent::CancelToken;

/// Why a checkpoint of every weight is not merged.
const NOTHING_TO_MERGE: &str = "it holds every weight already, so there is nothing to merge: \
                                export it, or write it as a GGUF directly";

/// The record of a merge, beside the merged checkpoint's directory.
pub const MERGED_FILE: &str = "merged.json";

/// A release merged into its base.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Merged {
    /// The release: the release store's id, or `RUN#STAGE`.
    pub release: String,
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
/// prefix of the release store's; a run directory or `RUN#STAGE` for a
/// run's release) into its base through `trainer` (brain's `merge` job),
/// with the checkpoint under `out` and its record there. The record is
/// written last, whole: an `out` without one is a merge that was
/// interrupted, and is carried on (brain's job adopted where the trainer
/// recorded it); one with the record of this release is answered from it,
/// its weights verified, without merging again.
///
/// # Errors
/// No such release, it is a checkpoint of every weight (nothing to merge),
/// its artifact is missing or changed, `out` holds another release's merge or a record whose weights
/// changed, brain refuses or fails the merge, or the weights it wrote are
/// not the ones it reported.
pub fn merge(
    ctx: &Context,
    trainer: &dyn Trainer,
    wanted: &str,
    out: &Path,
    cancel: &CancelToken,
) -> Result<Merged, OrchestratorError> {
    merge_release(
        ctx,
        trainer,
        &super::model::named(ctx, wanted)?,
        out,
        cancel,
    )
}

/// Folds the adapter of `release` into its base as [`merge`] does.
///
/// # Errors
/// As [`merge`].
pub fn merge_release(
    ctx: &Context,
    trainer: &dyn Trainer,
    release: &ModelRelease,
    out: &Path,
    cancel: &CancelToken,
) -> Result<Merged, OrchestratorError> {
    let adapter = release.adapter(NOTHING_TO_MERGE)?;
    release.verified()?;
    let record = out.join(MERGED_FILE);
    if record.exists() {
        return recorded(&record, &release.id);
    }
    let base = adapter.base_checkpoint(ctx)?;
    std::fs::create_dir_all(out).map_err(io(out))?;
    splinter_store::faults::crash_point("release merge: directory made");
    let checkpoint = trainer.merge(
        ctx,
        &base,
        &adapter.adapter,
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
        candidate: release.candidate.clone(),
        base_model: adapter.base_model.clone(),
        base,
        base_digest: adapter.base_digest.clone(),
        adapter_digest: adapter.adapter_digest.clone(),
        checkpoint: checkpoint.dir.clone(),
        weights: checkpoint.weights.clone(),
        weights_digest: actual,
        record: out.join(MERGED_FILE),
    };
    splinter_store::faults::crash_point("release merge: checkpoint received");
    let text = serde_json::to_vec_pretty(&merged)
        .map_err(|e| OrchestratorError::Refused(e.to_string()))?;
    // Written whole beside it and renamed: a record is never half there.
    let partial = merged.record.with_extension("json.partial");
    std::fs::write(&partial, text).map_err(io(&partial))?;
    std::fs::rename(&partial, &merged.record).map_err(io(&merged.record))?;
    splinter_store::faults::crash_point("release merge: committed");
    Ok(merged)
}

/// The merge the record `path` holds, once it is found to be of the
/// release `release` and its weights hash to the digest it names.
fn recorded(path: &Path, release: &str) -> Result<Merged, OrchestratorError> {
    let text = std::fs::read(path).map_err(io(path))?;
    let merged: Merged = serde_json::from_slice(&text).map_err(|e| {
        OrchestratorError::Refused(format!("the merge record {}: {e}", path.display()))
    })?;
    if merged.release != release {
        return Err(OrchestratorError::Refused(format!(
            "{} holds the merge of another release, {}; a merge writes a new directory",
            path.parent().unwrap_or(path).display(),
            merged.release
        )));
    }
    let file = std::fs::File::open(&merged.weights).map_err(io(&merged.weights))?;
    let actual = Digest::sha256_of_reader(file).map_err(io(&merged.weights))?;
    if actual != merged.weights_digest {
        return Err(OrchestratorError::Refused(format!(
            "the merged weights {} hash to {actual}, not the {} recorded for them",
            merged.weights.display(),
            merged.weights_digest
        )));
    }
    Ok(merged)
}
