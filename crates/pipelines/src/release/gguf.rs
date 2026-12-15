// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases shipped as the one quantized
// file a local runtime loads, every artifact verified and related to the
// evidence that released it, for its clients. If your team needs expertise
// in shipping fine-tuned local models, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A release, the store's or a run's, as one quantized GGUF written by
//! brain's `export` job: an adapter release folded into its base by brain
//! first ([`super::merge`], into `merge/`) and the merge exported; a full
//! candidate's checkpoint, which holds every weight already, published to
//! the artifact store as a manifest and exported from its digest, with no
//! merge. The file is fetched and checked against the digest brain
//! reported, and a record relates it to the release, its candidate and the
//! merge or checkpoint ([`EXPORTED_FILE`]), written last: the export is
//! complete once it is there. Nothing is converted here: the quantization is
//! brain's.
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

use super::merge::merge_release;
use super::model::{ModelRelease, ReleasedWeights};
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
    /// The base it was folded into (a full candidate: trained from), as
    /// brain's model store names it.
    pub base_model: String,
    /// The merged checkpoint's record ([`super::merge::MERGED_FILE`]), for
    /// an adapter.
    #[serde(default)]
    pub merged: Option<PathBuf>,
    /// The merged weights' digest the GGUF was made from, for an adapter.
    #[serde(default)]
    pub merged_weights_digest: Option<Digest>,
    /// The manifest digest of the checkpoint the GGUF was made from, for a
    /// full candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_digest: Option<Digest>,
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
        &super::model::named(ctx, wanted)?,
        tier,
        out,
        cancel,
    )
}

/// Writes `release` as a GGUF at `tier` into `out`: an adapter merged into
/// its base (`out/merge`) and the merge exported by brain, a checkpoint of
/// every weight exported by brain from its published manifest; the file
/// fetched verified by digest, and its record written last. An `out` holding the
/// record of this release at this tier is answered from it, its file
/// verified; one holding another's is refused.
///
/// # Errors
/// Its artifact is missing or changed, `out`
/// holds another export, brain refuses or fails the merge or the export, or a
/// file does not hash to the digest brain reported.
pub fn export_release_gguf(
    ctx: &Context,
    trainer: &dyn Trainer,
    release: &ModelRelease,
    tier: &str,
    out: &Path,
    cancel: &CancelToken,
) -> Result<GgufRelease, OrchestratorError> {
    let weights = release.verified()?;
    let record = out.join(EXPORTED_FILE);
    if record.exists() {
        return recorded(&record, &release.id, tier);
    }
    // What brain exports: a merge of an adapter into its base, by the name
    // brain's model store gives it; a checkpoint of every weight, by the
    // digest of its manifest.
    let (source, name, merged, checkpoint_digest) = match weights {
        ReleasedWeights::Adapter(_) => {
            let merged = merge_release(ctx, trainer, release, &out.join(MERGE_DIR), cancel)?;
            splinter_store::faults::crash_point("release gguf: merged");
            let name = merged
                .checkpoint
                .file_name()
                .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned());
            let source = ExportSource::Model(local_model_name(&merged.checkpoint));
            (source, name, Some(merged), None)
        }
        ReleasedWeights::Checkpoint(checkpoint) => {
            let digest = trainer.publish_checkpoint(ctx, &checkpoint.dir)?;
            let name: String = release
                .candidate
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                        c
                    } else {
                        '-'
                    }
                })
                .collect();
            (
                ExportSource::Checkpoint(digest.clone()),
                name,
                None,
                Some(digest),
            )
        }
    };
    let file = out.join(format!("{name}-{tier}.gguf"));
    let mut request = GgufExport::of(source);
    request.tier = Some(tier.to_owned());
    let exported = trainer.export_gguf(ctx, &request, &out.join(JOB_DIR), &file, cancel)?;
    splinter_store::faults::crash_point("release gguf: fetched");
    let written = GgufRelease {
        release: release.id.clone(),
        candidate: release.candidate.clone(),
        base_model: release.base_model().to_owned(),
        merged: merged.as_ref().map(|m| m.record.clone()),
        merged_weights_digest: merged.map(|m| m.weights_digest),
        checkpoint_digest,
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
