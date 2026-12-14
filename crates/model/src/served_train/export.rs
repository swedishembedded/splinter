// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuned models shipped in the quantized
// file format a deployment runs, converted by the serving engine itself, for
// its clients. If your team needs expertise in model export and weight
// quantization, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A checkpoint written as a quantized GGUF by brain: the `export` action of
//! `brain/train`, the conversion `brain quantize` runs, on a model of the
//! server's model store or a checkpoint published by its manifest digest.
//! The GGUF leaves through the artifact store by digest and is fetched
//! verified against it. The job is recorded in its working directory while
//! it runs and its answer kept there before brain forgets it, so an export
//! carried on after its process died follows brain's job, or is answered
//! from what it made, and is never asked for twice.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use splinter_core::digest::Digest;

use super::request::set;
use super::JobTarget;
use crate::endpoint::BrainEndpoints;
use crate::error::PolicyError;

/// The GGUF tier brain writes when none is named.
pub const DEFAULT_GGUF_TIER: &str = "Q8_0";

/// The checkpoint an export converts: exactly one of the two.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportSource {
    /// A model of the server's model store, by the name it has there
    /// (`local/<name>` for an installed merge).
    Model(String),
    /// A checkpoint published to the artifact store, by its manifest digest.
    Checkpoint(Digest),
}

/// What an export is asked to write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufExport {
    /// The checkpoint converted.
    pub source: ExportSource,
    /// The quantized tier (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`,
    /// `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`); `None` is brain's
    /// [`DEFAULT_GGUF_TIER`].
    pub tier: Option<String>,
    /// Comma-separated tensor name patterns never quantized.
    pub keep: Option<String>,
    /// Tensors with fewer elements are kept unquantized.
    pub min_elems: Option<u64>,
    /// The GGUF's `general.architecture`; `None` is the one the checkpoint's
    /// configuration names.
    pub arch: Option<String>,
    /// The GGUF's `general.name`; `None` is the model id or the digest.
    pub name: Option<String>,
}

impl GgufExport {
    /// An export of `source` with brain's defaults for everything else.
    #[must_use]
    pub fn of(source: ExportSource) -> Self {
        Self {
            source,
            tier: None,
            keep: None,
            min_elems: None,
            arch: None,
            name: None,
        }
    }

    /// The export's params as `brain/train`'s `export` action names them.
    fn params(&self) -> Value {
        let mut params = Map::new();
        match &self.source {
            ExportSource::Model(name) => set(&mut params, "base", name.as_str()),
            ExportSource::Checkpoint(digest) => set(&mut params, "checkpoint_digest", digest.hex()),
        }
        let mut put = |name: &str, value: Option<Value>| {
            if let Some(value) = value {
                params.insert(name.to_owned(), value);
            }
        };
        put("tier", self.tier.clone().map(Value::from));
        put("keep", self.keep.clone().map(Value::from));
        put("min_elems", self.min_elems.map(Value::from));
        put("arch", self.arch.clone().map(Value::from));
        put("name", self.name.clone().map(Value::from));
        Value::Object(params)
    }
}

/// A GGUF brain exported, fetched and verified.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedGguf {
    /// Where it was fetched to.
    pub file: PathBuf,
    /// Its digest in the artifact store, which the file hashes to.
    pub artifact_digest: Digest,
    /// Its size.
    pub bytes: u64,
    /// The file format (`gguf`).
    pub format: String,
    /// The tier its quantized tensors are written at.
    pub tier: String,
    /// Its `general.architecture`.
    pub architecture: String,
    /// Tensors it holds.
    pub tensors: u64,
    /// Of them, the ones written at the tier.
    pub quantized: u64,
    /// Of them, the ones kept unquantized.
    pub kept: u64,
    /// The parameters written at the tier.
    pub quantized_params: u64,
    /// What it was exported from, as brain names it.
    pub source: ExportSource,
}

/// brain's answer to an export, as its result names the fields.
#[derive(Deserialize)]
struct Answer {
    format: String,
    tier: String,
    architecture: String,
    artifact_digest: String,
    bytes: u64,
    tensors: u64,
    quantized: u64,
    kept: u64,
    quantized_params: u64,
    source: AnsweredSource,
}

/// The checkpoint brain says it exported: exactly one of its fields.
#[derive(Deserialize)]
struct AnsweredSource {
    base: Option<String>,
    checkpoint_digest: Option<String>,
}

impl AnsweredSource {
    fn source(self) -> Result<ExportSource, String> {
        match (self.base, self.checkpoint_digest) {
            (Some(base), None) => Ok(ExportSource::Model(base)),
            (None, Some(hex)) => Digest::from_content_hex(&hex)
                .map(ExportSource::Checkpoint)
                .map_err(|e| format!("the exported checkpoint's digest {hex}: {e}")),
            _ => Err("brain's export named no single checkpoint it exported".into()),
        }
    }
}

/// Exports `request.source` as a quantized GGUF through brain's `export`
/// job and fetches it to `out`, verified against the digest brain reported.
/// The job is recorded in `work_dir` while it runs, and its answer kept there:
/// carried on in `work_dir`, an export follows brain's job or is answered from
/// what it made instead of asking for a second.
///
/// # Errors
/// No artifact store is configured, the job was refused, failed or
/// cancelled, its answer names no GGUF, or the file does not hash to its
/// digest.
pub fn export_served(
    brain: &BrainEndpoints,
    request: &GgufExport,
    work_dir: &Path,
    out: &Path,
    cancel: Option<&sven_sdk::CancelToken>,
) -> Result<ExportedGguf, PolicyError> {
    std::fs::create_dir_all(work_dir).map_err(|source| PolicyError::Io {
        path: work_dir.to_path_buf(),
        source,
    })?;
    let store = brain.artifact_store()?;
    let report = super::run_kept_action(
        brain,
        work_dir,
        JobTarget::train("export"),
        &request.params(),
        cancel,
    )?;
    let failed = |reason: String| PolicyError::Train {
        dir: work_dir.to_path_buf(),
        reason,
    };
    let answer: Answer = serde_json::from_value(report)
        .map_err(|e| failed(format!("brain's export answered no GGUF: {e}")))?;
    let digest = Digest::from_content_hex(&answer.artifact_digest).map_err(|e| {
        failed(format!(
            "brain's export digest {}: {e}",
            answer.artifact_digest
        ))
    })?;
    store.fetch(&digest, out)?;
    let bytes = std::fs::metadata(out)
        .map_err(|source| PolicyError::Io {
            path: out.to_path_buf(),
            source,
        })?
        .len();
    if bytes != answer.bytes {
        return Err(failed(format!(
            "the GGUF {} holds {bytes} bytes, not the {} brain reported",
            out.display(),
            answer.bytes
        )));
    }
    Ok(ExportedGguf {
        file: out.to_path_buf(),
        artifact_digest: digest,
        bytes,
        format: answer.format,
        tier: answer.tier,
        architecture: answer.architecture,
        tensors: answer.tensors,
        quantized: answer.quantized,
        kept: answer.kept,
        quantized_params: answer.quantized_params,
        source: answer.source.source().map_err(failed)?,
    })
}
