// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A release taken out of the release store: its artifact checked present
//! and unchanged ([`verified_artifact`]); and an adapter release, the
//! store's or a run's ([`super::adapter`]), written as a directory plain
//! brain serves without Splinter ([`export_adapter`], [`export`]):
//!
//! - `adapter.safetensors`, the release's adapter, byte for byte; brain
//!   binds it to the base its card names and verifies it against that base;
//! - `adapter-manifest.json`, `{ "adapter", "digest" }` with the adapter
//!   named relative to it, for `brain serve --adapter-manifest`;
//! - `release.json`, the release's record: for the store's, its manifest
//!   and id (base model and digest, adapter digest, candidate, parent,
//!   datasets, training, terms); for a run's, its `release.json` with the
//!   run, stage and the promoted candidate's record;
//! - `evaluation.json`, the gate it passed (or the run's evaluations of the
//!   candidate) with every number;
//! - `README.md`, what it is and how to serve it.
//!
//! `brain serve --openai --checkpoint <base> --serve-adapters <dir>` serves
//! it under the adapter's card id. The directory appears whole or not at all.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};
use splinter_orchestrator::releases::StoredRelease;

use super::adapter::AdapterRelease;

/// The adapter's file in an export.
pub const ADAPTER_FILE: &str = "adapter.safetensors";
/// The manifest `brain serve --adapter-manifest` reads, in an export.
pub const ADAPTER_MANIFEST_FILE: &str = "adapter-manifest.json";
/// The release's manifest, in an export.
pub const RELEASE_FILE: &str = "release.json";
/// The release's gate and metrics, in an export.
pub const EVALUATION_FILE: &str = "evaluation.json";
/// What the export is and how to serve it, in an export.
pub const README_FILE: &str = "README.md";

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
    /// The release: the release store's id, or `RUN#STAGE`.
    pub release: String,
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

fn card(release: &AdapterRelease, serve: &str) -> String {
    format!(
        "# Release {id}\n\n\
         A LoRA adapter of the candidate `{candidate}` on the base `{base_model}`, released {created}.\n\n\
         - `{ADAPTER_FILE}`: the adapter; its card binds it to its base, and brain refuses another base.\n\
         - `{RELEASE_FILE}`: the release: base and adapter digests, lineage, datasets, training and terms.\n\
         - `{EVALUATION_FILE}`: how it was judged, with every number.\n\
         - `{ADAPTER_MANIFEST_FILE}`: the adapter and its digest, for `brain serve --adapter-manifest`.\n\n\
         Serve it with brain alone:\n\n```bash\n{serve}\n```\n",
        id = release.id,
        candidate = release.candidate,
        base_model = release.base_model,
        created = release.created_at,
    )
}

/// Writes the adapter release `wanted` (an alias, an id or a unique prefix
/// of the release store's; a run directory or `RUN#STAGE` for a run's
/// release) into `out`, a directory that does not exist or is empty, as a
/// directory plain brain serves without Splinter.
///
/// # Errors
/// No such release, it is not an adapter, its artifact is missing or
/// changed, `out` holds files, or a file cannot be written.
pub fn export_adapter(
    ctx: &Context,
    wanted: &str,
    out: &Path,
) -> Result<StandaloneExport, OrchestratorError> {
    export(&super::adapter::named(ctx, wanted)?, out)
}

/// Writes the adapter release `release` into `out`, a directory that does
/// not exist or is empty, as a directory plain brain serves without
/// Splinter. The files are written beside `out` and renamed into place
/// together, so a killed export never leaves a partial one there; `out`
/// already holding this release's whole export (every file, its record, the
/// adapter hashing to its digest) is answered as it is, not written again.
///
/// # Errors
/// As [`export_adapter`].
pub fn export(release: &AdapterRelease, out: &Path) -> Result<StandaloneExport, OrchestratorError> {
    release.verified()?;
    let serve = format!(
        "brain serve --openai --checkpoint <the {} checkpoint, {}> --serve-adapters {}",
        release.base_model,
        release.base_digest,
        out.display()
    );
    let export = StandaloneExport {
        release: release.id.clone(),
        out: out.to_path_buf(),
        base_model: release.base_model.clone(),
        base_digest: release.base_digest.clone(),
        adapter_digest: release.adapter_digest.clone(),
        serve,
    };
    if std::fs::read_dir(out).is_ok_and(|mut d| d.next().is_some()) {
        if is_whole_export(out, release) {
            return Ok(export);
        }
        return Err(OrchestratorError::Refused(format!(
            "{} holds files; export into a new or empty directory",
            out.display()
        )));
    }
    // Written beside `out` and renamed into place whole: a killed export
    // leaves only its staging directory, which the next one replaces.
    let staging = staging_of(out)?;
    match std::fs::remove_dir_all(&staging) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(io(&staging)(e)),
    }
    std::fs::create_dir_all(&staging).map_err(io(&staging))?;
    let adapter = staging.join(ADAPTER_FILE);
    std::fs::copy(&release.adapter, &adapter).map_err(io(&adapter))?;
    // The copy is what brain will read: it must be the bytes released.
    let copied = Digest::sha256_of_reader(std::fs::File::open(&adapter).map_err(io(&adapter))?)
        .map_err(io(&adapter))?;
    if copied != release.adapter_digest {
        return Err(OrchestratorError::Refused(format!(
            "the copy of release {}'s adapter hashes to {copied}, not {}",
            release.id, release.adapter_digest
        )));
    }
    splinter_store::faults::crash_point("release export: adapter written");
    let manifest = json!({ "adapter": ADAPTER_FILE, "digest": release.adapter_digest.as_str() });
    write(
        &staging.join(ADAPTER_MANIFEST_FILE),
        format!("{manifest}\n").as_bytes(),
    )?;
    let pretty = |value: &serde_json::Value| {
        serde_json::to_vec_pretty(value).map_err(|e| OrchestratorError::Refused(e.to_string()))
    };
    write(&staging.join(RELEASE_FILE), &pretty(&release.record)?)?;
    write(
        &staging.join(EVALUATION_FILE),
        &pretty(&release.evaluation)?,
    )?;
    write(
        &staging.join(README_FILE),
        card(release, &export.serve).as_bytes(),
    )?;
    splinter_store::faults::crash_point("release export: files written");
    // An empty `out` is replaced by the rename.
    std::fs::rename(&staging, out).map_err(io(out))?;
    splinter_store::faults::crash_point("release export: committed");
    Ok(export)
}

/// Where the export into `out` is written before it is renamed into place:
/// a hidden directory beside it.
fn staging_of(out: &Path) -> Result<PathBuf, OrchestratorError> {
    let name = out.file_name().ok_or_else(|| {
        OrchestratorError::Refused(format!(
            "{} names no directory to export into",
            out.display()
        ))
    })?;
    let parent = match out.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent).map_err(io(&parent))?;
    Ok(parent.join(format!(".{}.exporting", name.to_string_lossy())))
}

/// Whether `out` holds the whole export of `release`: every file there,
/// the release's own record, and an adapter that hashes to the release's
/// digest as its manifest says.
fn is_whole_export(out: &Path, release: &AdapterRelease) -> bool {
    let json = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(out.join(name)).ok()?).ok()
    };
    let digest = &release.adapter_digest;
    let manifest_names_it = json(ADAPTER_MANIFEST_FILE)
        .is_some_and(|m| m["adapter"] == ADAPTER_FILE && m["digest"] == digest.as_str());
    let releases_it = json(RELEASE_FILE).is_some_and(|r| r == release.record);
    let adapter_is_it = std::fs::File::open(out.join(ADAPTER_FILE))
        .and_then(Digest::sha256_of_reader)
        .is_ok_and(|d| &d == digest);
    manifest_names_it
        && releases_it
        && adapter_is_it
        && out.join(EVALUATION_FILE).is_file()
        && out.join(README_FILE).is_file()
}
