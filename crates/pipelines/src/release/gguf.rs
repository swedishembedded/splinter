// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases shipped as the one quantized
// file a local runtime loads, every artifact verified and related to the
// evidence that released it, for its clients. If your team needs expertise
// in shipping fine-tuned local models, you can procure our services by
// sending an email to info@swedishembedded.com.

//! An adapter release, the store's or a run's, as one quantized GGUF: the
//! release folded into its base by brain ([`super::merge`], into `merge/`),
//! the merged checkpoint written as a GGUF by brain's `export` job, the file
//! fetched and checked against the digest brain reported, and a record that
//! relates it to the release, its candidate and the merge
//! ([`EXPORTED_FILE`]), written last: the export is complete once it is
//! there. Nothing is converted here: the quantization is brain's.
//!
//! Carried on in the same directory after its process died, an export
//! answers from what is done: a recorded merge is not merged again, brain's
//! export job is followed (or answered from what it made) and never asked
//! for twice, and a recorded export is answered from its record, its file
//! verified.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_agent::CancelToken;
use splinter_core::digest::Digest;
use splinter_model::endpoint::local_model_name;
use splinter_model::served_train::{ExportSource, GgufExport};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};

use super::adapter::AdapterRelease;
use super::merge::merge_release;
use crate::train::Trainer;

/// The record of a GGUF export, in its directory.
pub const EXPORTED_FILE: &str = "exported.json";

/// Where the release's merge is kept, in the export's directory.
pub const MERGE_DIR: &str = "merge";

/// Where brain's export job is recorded while it runs, in the export's
/// directory.
const JOB_DIR: &str = "export-job";

/// A release written as a quantized GGUF.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GgufRelease {
    /// The release: the release store's id, or `RUN#STAGE`.
    pub release: String,
    /// The candidate it was.
    pub candidate: String,
    /// The base it was folded into, as brain's model store names it.
    pub base_model: String,
    /// The merged checkpoint's record ([`super::merge::MERGED_FILE`]).
    pub merged: PathBuf,
    /// The merged weights' digest the GGUF was made from.
    pub merged_weights_digest: Digest,
    /// The quantized tier.
    pub tier: String,
    /// The GGUF's `general.architecture`.
    pub architecture: String,
    /// The GGUF.
    pub file: PathBuf,
    /// Its digest, as brain reported it and as the file hashes.
    pub artifact_digest: Digest,
    /// Its size.
    pub bytes: u64,
    /// Tensors it holds.
    pub tensors: u64,
    /// Of them, the ones written at the tier.
    pub quantized: u64,
    /// Of them, the ones kept unquantized.
    pub kept: u64,
    /// Where the record was written.
    pub record: PathBuf,
}

/// Writes the release `wanted` (an alias, an id or a unique prefix of the
/// release store's; a run directory or `RUN#STAGE` for a run's release) as a
/// GGUF at `tier` into `out` through `trainer` (brain's merge and export
/// jobs), as [`export_release_gguf`] does.
///
/// # Errors
/// As [`export_release_gguf`], or no such release.
pub fn export_gguf(
    ctx: &Context,
    trainer: &dyn Trainer,
    wanted: &str,
    tier: &str,
    out: &Path,
    cancel: &CancelToken,
) -> Result<GgufRelease, OrchestratorError> {
    export_release_gguf(
        ctx,
        trainer,
        &super::adapter::named(ctx, wanted)?,
        tier,
        out,
        cancel,
    )
}

/// Writes `release` as a GGUF at `tier` into `out`: merged into its base
/// (`out/merge`), the merged checkpoint exported by brain, the file fetched
/// verified by digest, and its record written last. An `out` holding the
/// record of this release at this tier is answered from it, its file
/// verified; one holding another's is refused.
///
/// # Errors
/// The release is not an adapter, its artifact is missing or changed, `out`
/// holds another export, brain refuses or fails the merge or the export, or a
/// file does not hash to the digest brain reported.
pub fn export_release_gguf(
    ctx: &Context,
    trainer: &dyn Trainer,
    release: &AdapterRelease,
    tier: &str,
    out: &Path,
    cancel: &CancelToken,
) -> Result<GgufRelease, OrchestratorError> {
    release.verified()?;
    let record = out.join(EXPORTED_FILE);
    if record.exists() {
        return recorded(&record, &release.id, tier);
    }
    let merged = merge_release(ctx, trainer, release, &out.join(MERGE_DIR), cancel)?;
    splinter_store::faults::crash_point("release gguf: merged");
    let source = local_model_name(&merged.checkpoint);
    let name = merged
        .checkpoint
        .file_name()
        .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned());
    let file = out.join(format!("{name}-{tier}.gguf"));
    let mut request = GgufExport::of(ExportSource::Model(source));
    request.tier = Some(tier.to_owned());
    let exported = trainer.export_gguf(ctx, &request, &out.join(JOB_DIR), &file, cancel)?;
    splinter_store::faults::crash_point("release gguf: fetched");
    let written = GgufRelease {
        release: release.id.clone(),
        candidate: release.candidate.clone(),
        base_model: release.base_model.clone(),
        merged: merged.record.clone(),
        merged_weights_digest: merged.weights_digest.clone(),
        tier: exported.tier,
        architecture: exported.architecture,
        file: exported.file,
        artifact_digest: exported.artifact_digest,
        bytes: exported.bytes,
        tensors: exported.tensors,
        quantized: exported.quantized,
        kept: exported.kept,
        record,
    };
    let text = serde_json::to_vec_pretty(&written)
        .map_err(|e| OrchestratorError::Refused(e.to_string()))?;
    // Written whole beside it and renamed: a record is never half there.
    let partial = written.record.with_extension("json.partial");
    std::fs::write(&partial, text).map_err(io(&partial))?;
    std::fs::rename(&partial, &written.record).map_err(io(&written.record))?;
    splinter_store::faults::crash_point("release gguf: committed");
    Ok(written)
}

/// The export the record `path` holds, once it is found to be of the
/// release `release` at `tier` and its file hashes to the digest it names.
fn recorded(path: &Path, release: &str, tier: &str) -> Result<GgufRelease, OrchestratorError> {
    let text = std::fs::read(path).map_err(io(path))?;
    let written: GgufRelease = serde_json::from_slice(&text).map_err(|e| {
        OrchestratorError::Refused(format!("the export record {}: {e}", path.display()))
    })?;
    if written.release != release || written.tier != tier {
        return Err(OrchestratorError::Refused(format!(
            "{} holds the {} export of {}; an export writes a new directory",
            path.parent().unwrap_or(path).display(),
            written.tier,
            written.release
        )));
    }
    let file = std::fs::File::open(&written.file).map_err(io(&written.file))?;
    let actual = Digest::of_reader(file).map_err(io(&written.file))?;
    if actual != written.artifact_digest {
        return Err(OrchestratorError::Refused(format!(
            "the GGUF {} hashes to {actual}, not the {} recorded for it",
            written.file.display(),
            written.artifact_digest
        )));
    }
    Ok(written)
}
