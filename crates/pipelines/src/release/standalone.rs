// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A release taken out of the release store: its artifact checked present
//! and unchanged ([`verified_artifact`]); and a model release, the store's
//! or a run's ([`super::model`]), written as a directory plain brain serves
//! without Splinter ([`export_release`], [`export`]). An adapter release
//! holds:
//!
//! - `adapter.safetensors`, the release's adapter, byte for byte; brain
//!   binds it to the base its card names and verifies it against that base;
//! - `adapter-manifest.json`, `{ "adapter", "digest" }` with the adapter
//!   named relative to it, for `brain serve --adapter-manifest`.
//!
//! A full candidate's release holds its checkpoint's files at their places
//! (the directory is the model `brain serve --checkpoint` loads) and
//! `checkpoint-manifest.json`, `{ "files": [{ "path", "digest" }] }`, every
//! file with its SHA-256; the manifest's own SHA-256 is the export's digest.
//! Both hold:
//!
//! - `release.json`, the release's record: for the store's, its manifest
//!   and id (base model and digest, adapter digest, candidate, parent,
//!   datasets, training, terms); for a run's, its `release.json` with the
//!   run, stage and the promoted candidate's record;
//! - `evaluation.json`, the gate it passed (or the run's evaluations of the
//!   candidate) with every number;
//! - `README.md`, what it is and how to serve it.
//!
//! The directory appears whole or not at all.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};
use splinter_orchestrator::releases::StoredRelease;

use super::model::{ModelRelease, ReleasedWeights};

/// The adapter's file in an export.
pub const ADAPTER_FILE: &str = "adapter.safetensors";
/// The manifest `brain serve --adapter-manifest` reads, in an export.
pub const ADAPTER_MANIFEST_FILE: &str = "adapter-manifest.json";
/// A full checkpoint's files with their digests, in an export.
pub const CHECKPOINT_MANIFEST_FILE: &str = "checkpoint-manifest.json";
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
    ctx.releases().get(&named_release_id(ctx, wanted)?)
}

/// The id of the release `wanted` names, as [`named_release`] finds it,
/// without reading its artifact.
///
/// # Errors
/// None or several match.
pub fn named_release_id(ctx: &Context, wanted: &str) -> Result<ReleaseId, OrchestratorError> {
    let store = ctx.releases();
    if splinter_core::model_ref::is_alias_name(wanted) {
        if let Some(id) = store.alias(wanted)? {
            return Ok(id);
        }
    }
    let digits = wanted.split_once(':').map_or(wanted, |(_, hex)| hex);
    let found: Vec<ReleaseId> = store
        .list()?
        .into_iter()
        .filter(|id| !digits.is_empty() && id.0.hex().starts_with(digits))
        .collect();
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err(OrchestratorError::Refused(format!(
            "no release or alias {wanted} under this state root"
        ))),
        many => Err(OrchestratorError::Refused(format!(
            "{} releases match {wanted}; name more of its digits",
            many.len()
        ))),
    }
}

/// What an export holds.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportedModel {
    /// An adapter on a base.
    Adapter {
        /// The base model the adapter rides on, as brain's model store names
        /// it.
        base_model: String,
        /// The digest of the base checkpoint file it was trained against.
        base_digest: Digest,
        /// The adapter's digest (SHA-256 of its file).
        adapter_digest: Digest,
    },
    /// A checkpoint of every weight.
    Checkpoint {
        /// The base it was trained from, as brain's model store names it.
        trained_from: String,
        /// The SHA-256 of its manifest ([`CHECKPOINT_MANIFEST_FILE`]), which
        /// names every file with its own.
        manifest_digest: Digest,
        /// The files it holds.
        files: usize,
    },
}

impl ExportedModel {
    /// What it is, in a line.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Adapter {
                base_model,
                base_digest,
                adapter_digest,
            } => format!("adapter {adapter_digest} on {base_model} ({base_digest})"),
            Self::Checkpoint {
                trained_from,
                manifest_digest,
                files,
            } => format!(
                "every weight, trained from {trained_from}: {files} files, manifest {manifest_digest}"
            ),
        }
    }
}

/// A release written as a standalone directory.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StandaloneExport {
    /// The release: the release store's id, or `RUN#STAGE`.
    pub release: String,
    /// Where it was written.
    pub out: PathBuf,
    /// What it holds.
    pub model: ExportedModel,
    /// How to serve it with plain brain.
    pub serve: String,
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), OrchestratorError> {
    std::fs::write(path, bytes).map_err(io(path))
}

fn card(release: &ModelRelease, serve: &str) -> String {
    let (what, files) = match &release.weights {
        ReleasedWeights::Adapter(adapter) => (
            format!(
                "A LoRA adapter of the candidate `{}` on the base `{}`",
                release.candidate, adapter.base_model
            ),
            format!(
                "- `{ADAPTER_FILE}`: the adapter; its card binds it to its base, and brain refuses another base.\n\
                 - `{ADAPTER_MANIFEST_FILE}`: the adapter and its digest, for `brain serve --adapter-manifest`.\n"
            ),
        ),
        ReleasedWeights::Checkpoint(checkpoint) => (
            format!(
                "Every weight of the candidate `{}`, trained from the base `{}`",
                release.candidate, checkpoint.trained_from
            ),
            format!(
                "- the checkpoint's files ({}): the model brain loads.\n\
                 - `{CHECKPOINT_MANIFEST_FILE}`: every file of the checkpoint with its SHA-256.\n",
                checkpoint
                    .files
                    .iter()
                    .map(|f| format!("`{}`", f.path))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ),
    };
    format!(
        "# Release {id}\n\n{what}, released {created}.\n\n{files}\
         - `{RELEASE_FILE}`: the release: digests, lineage, datasets, training and terms.\n\
         - `{EVALUATION_FILE}`: how it was judged, with every number.\n\n\
         Serve it with brain alone:\n\n```bash\n{serve}\n```\n",
        id = release.id,
        created = release.created_at,
    )
}

/// Writes the release `wanted` (an alias, an id or a unique prefix of the
/// release store's; a run directory or `RUN#STAGE` for a run's release) into
/// `out`, a directory that does not exist or is empty, as a directory plain
/// brain serves without Splinter.
///
/// # Errors
/// No such release, its artifact is missing or changed, `out` holds files,
/// or a file cannot be written.
pub fn export_release(
    ctx: &Context,
    wanted: &str,
    out: &Path,
) -> Result<StandaloneExport, OrchestratorError> {
    export(&super::model::named(ctx, wanted)?, out)
}

/// The files Splinter writes beside a checkpoint's own in its export.
const WRITTEN: [&str; 4] = [
    CHECKPOINT_MANIFEST_FILE,
    RELEASE_FILE,
    EVALUATION_FILE,
    README_FILE,
];

/// The manifest of a checkpoint's files, as an export writes it.
fn checkpoint_manifest(files: &[splinter_core::factory::execution::FileRef]) -> Vec<u8> {
    let listed: Vec<serde_json::Value> = files
        .iter()
        .map(|f| json!({ "path": f.path, "digest": f.digest.as_str() }))
        .collect();
    format!("{}\n", json!({ "files": listed })).into_bytes()
}

/// Writes the release `release` into `out`, a directory that does not exist
/// or is empty, as a directory plain brain serves without Splinter. The
/// files are written beside `out` and renamed into place together, so a
/// killed export never leaves a partial one there; `out` already holding
/// this release's whole export (every file, its record, every weight
/// hashing to its digest) is answered as it is, not written again.
///
/// # Errors
/// As [`export_release`]; a checkpoint holding a file named as one Splinter
/// writes beside it is refused.
pub fn export(release: &ModelRelease, out: &Path) -> Result<StandaloneExport, OrchestratorError> {
    let weights = release.verified()?;
    let (model, serve) = match weights {
        ReleasedWeights::Adapter(adapter) => (
            ExportedModel::Adapter {
                base_model: adapter.base_model.clone(),
                base_digest: adapter.base_digest.clone(),
                adapter_digest: adapter.adapter_digest.clone(),
            },
            format!(
                "brain serve --openai --checkpoint <the {} checkpoint, {}> --serve-adapters {}",
                adapter.base_model,
                adapter.base_digest,
                out.display()
            ),
        ),
        ReleasedWeights::Checkpoint(checkpoint) => {
            if let Some(clash) = checkpoint
                .files
                .iter()
                .find(|f| WRITTEN.contains(&f.path.as_str()))
            {
                return Err(OrchestratorError::Refused(format!(
                    "the checkpoint of release {} holds a file {} of the name its export writes beside it",
                    release.id, clash.path
                )));
            }
            (
                ExportedModel::Checkpoint {
                    trained_from: checkpoint.trained_from.clone(),
                    manifest_digest: Digest::sha256_of(&checkpoint_manifest(&checkpoint.files)),
                    files: checkpoint.files.len(),
                },
                format!("brain serve --openai --checkpoint {}", out.display()),
            )
        }
    };
    let export = StandaloneExport {
        release: release.id.clone(),
        out: out.to_path_buf(),
        model,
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
    match weights {
        ReleasedWeights::Adapter(adapter) => {
            copy_verified(
                &adapter.adapter,
                &staging.join(ADAPTER_FILE),
                &adapter.adapter_digest,
                &release.id,
            )?;
            let manifest =
                json!({ "adapter": ADAPTER_FILE, "digest": adapter.adapter_digest.as_str() });
            write(
                &staging.join(ADAPTER_MANIFEST_FILE),
                format!("{manifest}\n").as_bytes(),
            )?;
        }
        ReleasedWeights::Checkpoint(checkpoint) => {
            for file in &checkpoint.files {
                let target = staging.join(&file.path);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).map_err(io(parent))?;
                }
                copy_verified(
                    &checkpoint.dir.join(&file.path),
                    &target,
                    &file.digest,
                    &release.id,
                )?;
            }
            write(
                &staging.join(CHECKPOINT_MANIFEST_FILE),
                &checkpoint_manifest(&checkpoint.files),
            )?;
        }
    }
    splinter_store::faults::crash_point("release export: weights written");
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

/// Copies `source` to `target` and refuses a copy that does not hash to
/// `digest`: the copy is what brain will read, so it must be the bytes
/// released.
fn copy_verified(
    source: &Path,
    target: &Path,
    digest: &Digest,
    release: &str,
) -> Result<(), OrchestratorError> {
    std::fs::copy(source, target).map_err(io(target))?;
    let copied = Digest::sha256_of_reader(std::fs::File::open(target).map_err(io(target))?)
        .map_err(io(target))?;
    if &copied != digest {
        return Err(OrchestratorError::Refused(format!(
            "the copy of {} of release {release} hashes to {copied}, not {digest}",
            source.display()
        )));
    }
    Ok(())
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
/// the release's own record, and weights that hash to the release's digests
/// as its manifest says.
fn is_whole_export(out: &Path, release: &ModelRelease) -> bool {
    let json = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(out.join(name)).ok()?).ok()
    };
    let hashes_to = |path: &str, digest: &Digest| {
        std::fs::File::open(out.join(path))
            .and_then(Digest::sha256_of_reader)
            .is_ok_and(|d| &d == digest)
    };
    let weights_are_it = match &release.weights {
        ReleasedWeights::Adapter(adapter) => {
            let digest = &adapter.adapter_digest;
            json(ADAPTER_MANIFEST_FILE)
                .is_some_and(|m| m["adapter"] == ADAPTER_FILE && m["digest"] == digest.as_str())
                && hashes_to(ADAPTER_FILE, digest)
        }
        ReleasedWeights::Checkpoint(checkpoint) => {
            std::fs::read(out.join(CHECKPOINT_MANIFEST_FILE))
                .is_ok_and(|m| m == checkpoint_manifest(&checkpoint.files))
                && checkpoint
                    .files
                    .iter()
                    .all(|f| hashes_to(&f.path, &f.digest))
        }
    };
    let releases_it = json(RELEASE_FILE).is_some_and(|r| r == release.record);
    weights_are_it
        && releases_it
        && out.join(EVALUATION_FILE).is_file()
        && out.join(README_FILE).is_file()
}
