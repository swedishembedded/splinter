// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A release taken out of the release store: its artifact checked present
//! and unchanged ([`verified_artifact`]), and an adapter release written as
//! a directory plain brain serves without Splinter ([`export_adapter`]):
//!
//! - `adapter.safetensors`, the release's adapter, byte for byte; brain
//!   binds it to the base its card names and verifies it against that base;
//! - `adapter-manifest.json`, `{ "adapter", "digest" }` with the adapter
//!   named relative to it, for `brain serve --adapter-manifest`;
//! - `release.json`, the release's manifest and id: base model and digest,
//!   adapter digest, candidate, parent, datasets, training, terms;
//! - `evaluation.json`, the gate it passed with every number;
//! - `README.md`, what it is and how to serve it.
//!
//! `brain serve --openai --checkpoint <base> --serve-adapters <dir>` serves
//! it under the adapter's card id.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};
use splinter_orchestrator::releases::{ReleasedArtifact, StoredRelease};

/// The adapter's file in an export.
pub const ADAPTER_FILE: &str = "adapter.safetensors";
/// The manifest `brain serve --adapter-manifest` reads, in an export.
pub const ADAPTER_MANIFEST_FILE: &str = "adapter-manifest.json";
/// The release's manifest, in an export.
pub const RELEASE_FILE: &str = "release.json";
/// The release's gate and metrics, in an export.
pub const EVALUATION_FILE: &str = "evaluation.json";

/// The digest of `release`'s artifact, after its file was read and found to
/// hash to it.
///
/// # Errors
/// The file cannot be read, or holds other bytes than the release names.
pub fn verified_artifact(release: &StoredRelease) -> Result<Digest, OrchestratorError> {
    let expected = release.manifest.artifact.content_digest().clone();
    let file = std::fs::File::open(&release.artifact).map_err(io(&release.artifact))?;
    let actual = Digest::sha256_of_reader(file).map_err(io(&release.artifact))?;
    if actual != expected {
        return Err(OrchestratorError::Refused(format!(
            "the artifact of release {} at {} hashes to {actual}, not the {expected} it was \
             released as",
            release.id,
            release.artifact.display()
        )));
    }
    Ok(expected)
}

/// The release `wanted` names: an alias (the release it points at), the
/// whole id, or a unique prefix of its digits.
///
/// # Errors
/// None or several match.
pub fn named_release(ctx: &Context, wanted: &str) -> Result<StoredRelease, OrchestratorError> {
    let store = ctx.releases();
    if splinter_core::model_ref::is_alias_name(wanted) {
        if let Some(id) = store.alias(wanted)? {
            return store.get(&id);
        }
    }
    let digits = wanted.split_once(':').map_or(wanted, |(_, hex)| hex);
    let found: Vec<ReleaseId> = store
        .list()?
        .into_iter()
        .filter(|id| !digits.is_empty() && id.0.hex().starts_with(digits))
        .collect();
    match found.as_slice() {
        [one] => store.get(one),
        [] => Err(OrchestratorError::Refused(format!(
            "no release or alias {wanted} under this state root"
        ))),
        many => Err(OrchestratorError::Refused(format!(
            "{} releases match {wanted}; name more of its digits",
            many.len()
        ))),
    }
}

/// An adapter release written as a standalone directory.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StandaloneExport {
    /// The release.
    pub release: ReleaseId,
    /// Where it was written.
    pub out: PathBuf,
    /// The base model the adapter rides on, as brain's model store names it.
    pub base_model: String,
    /// The digest of the base checkpoint file it was trained against.
    pub base_digest: Digest,
    /// The adapter's digest (SHA-256 of its file).
    pub adapter_digest: Digest,
    /// How to serve it with plain brain.
    pub serve: String,
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), OrchestratorError> {
    std::fs::write(path, bytes).map_err(io(path))
}

fn card(release: &StoredRelease, base_model: &str, serve: &str) -> String {
    let m = &release.manifest;
    format!(
        "# Release {id}\n\n\
         A LoRA adapter of the candidate `{candidate}` on the base `{base_model}`, released {created}.\n\n\
         - `{ADAPTER_FILE}`: the adapter; its card binds it to its base, and brain refuses another base.\n\
         - `{RELEASE_FILE}`: the release: base and adapter digests, parent, datasets, training and terms.\n\
         - `{EVALUATION_FILE}`: the gate it passed, with every number.\n\
         - `{ADAPTER_MANIFEST_FILE}`: the adapter and its digest, for `brain serve --adapter-manifest`.\n\n\
         Serve it with brain alone:\n\n```bash\n{serve}\n```\n",
        id = release.id,
        candidate = m.candidate,
        created = m.created_at,
    )
}

/// Writes the adapter release `wanted` (an alias, an id or a unique prefix)
/// into `out`, a directory that does not exist or is empty, as a directory
/// plain brain serves without Splinter.
///
/// # Errors
/// No such release, it is not an adapter, its artifact is missing or
/// changed, `out` holds files, or a file cannot be written.
pub fn export_adapter(
    ctx: &Context,
    wanted: &str,
    out: &Path,
) -> Result<StandaloneExport, OrchestratorError> {
    export_release(&named_release(ctx, wanted)?, out)
}

/// Writes the adapter release `release` into `out`, a directory that does
/// not exist or is empty, as a directory plain brain serves without
/// Splinter.
///
/// # Errors
/// As [`export_adapter`].
pub fn export_release(
    release: &StoredRelease,
    out: &Path,
) -> Result<StandaloneExport, OrchestratorError> {
    let ReleasedArtifact::Adapter {
        base_model,
        base_digest,
        adapter_digest,
        ..
    } = &release.manifest.artifact
    else {
        return Err(OrchestratorError::Refused(format!(
            "release {} is a full checkpoint, not an adapter: it is served as a base \
             (`brain serve --checkpoint`), not exported as an adapter",
            release.id
        )));
    };
    verified_artifact(release)?;
    if std::fs::read_dir(out).is_ok_and(|mut d| d.next().is_some()) {
        return Err(OrchestratorError::Refused(format!(
            "{} holds files; export into a new or empty directory",
            out.display()
        )));
    }
    std::fs::create_dir_all(out).map_err(io(out))?;
    let adapter = out.join(ADAPTER_FILE);
    std::fs::copy(&release.artifact, &adapter).map_err(io(&adapter))?;
    // The copy is what brain will read: it must be the bytes released.
    let copied = Digest::sha256_of_reader(std::fs::File::open(&adapter).map_err(io(&adapter))?)
        .map_err(io(&adapter))?;
    if &copied != adapter_digest {
        return Err(OrchestratorError::Refused(format!(
            "the copy of release {}'s adapter hashes to {copied}, not {adapter_digest}",
            release.id
        )));
    }
    let manifest = json!({ "adapter": ADAPTER_FILE, "digest": adapter_digest.as_str() });
    write(
        &out.join(ADAPTER_MANIFEST_FILE),
        format!("{manifest}\n").as_bytes(),
    )?;
    let pretty = |value: &serde_json::Value| {
        serde_json::to_vec_pretty(value).map_err(|e| OrchestratorError::Refused(e.to_string()))
    };
    write(
        &out.join(RELEASE_FILE),
        &pretty(&json!({ "id": release.id, "manifest": release.manifest }))?,
    )?;
    write(
        &out.join(EVALUATION_FILE),
        &pretty(&json!({
            "release": release.id,
            "gate": release.manifest.gate,
            "metrics": release.manifest.metrics,
        }))?,
    )?;
    let serve = format!(
        "brain serve --openai --checkpoint <the {base_model} checkpoint, {base_digest}> \
         --serve-adapters {}",
        out.display()
    );
    write(
        &out.join("README.md"),
        card(release, base_model, &serve).as_bytes(),
    )?;
    Ok(StandaloneExport {
        release: release.id.clone(),
        out: out.to_path_buf(),
        base_model: base_model.clone(),
        base_digest: base_digest.clone(),
        adapter_digest: adapter_digest.clone(),
        serve,
    })
}
