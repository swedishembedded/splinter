// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The project's dataset snapshots: an immutable product store under
//! `datasets/snapshots/`, one product per snapshot, keyed by the snapshot's
//! identity (the digest of every input) and named by its content address.
//! A snapshot is committed atomically (its product file is the commit
//! point), its files are content-addressed blobs, and a snapshot is
//! verified against them whenever it is read.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::clock::SystemClock;
use splinter_core::digest::Digest;
use splinter_store::factory::products::{ProductManifest, ProductStore, Staging};

use super::checks::CheckResult;
use super::curated::CurationSource;
use super::gather::PinnedFile;
use super::{DatasetSpec, SpecError, SNAPSHOTS_DIR};
use crate::ops::ValidationSplit;

/// The record of a snapshot, in every snapshot's directory.
pub const SNAPSHOT_FILE: &str = "snapshot.json";
/// The schema tag of [`SnapshotRecord`].
pub const SNAPSHOT_SCHEMA: &str = "splinter.dataset-snapshot/v1";

/// An attempt stage a snapshot learned from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotSource {
    /// The run, as the specification names it.
    pub run: String,
    /// Its attempt stage.
    pub stage: String,
    /// The name the records give the stage (`RUN/STAGE`).
    pub pass: String,
    /// The digest of the stage's product.
    pub product: Digest,
    /// The trials that were sources, when not all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
}

/// What a snapshot was built from and how: every input by its digest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapshotRecord {
    /// Always [`SNAPSHOT_SCHEMA`].
    pub schema: String,
    /// The dataset's name.
    pub name: String,
    /// The digest of every input: what the snapshot is found by.
    pub identity: Digest,
    /// The specification, as it was built.
    pub spec: DatasetSpec,
    /// The objective.
    pub objective: String,
    /// The projection the records were made by.
    pub projection: String,
    /// The target model.
    pub target: String,
    /// The attempt stages learned from.
    pub sources: Vec<SnapshotSource>,
    /// The project collections whose tasks alone were admitted, by the
    /// digest of their tasks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collections: Vec<PinnedFile>,
    /// The annotation revision honoured: the annotation file's digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Digest>,
    /// The review revision honoured: the review file's digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviews: Option<Digest>,
    /// The curation policy admitted by, with its version and every trace
    /// its review queue accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curation: Option<CurationSource>,
    /// The transfer plans checked against.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfer: Vec<PinnedFile>,
    /// Who checked the records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainer: Option<String>,
    /// The seed of the split and of every draw.
    pub seed: u64,
    /// The validation split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation: Option<ValidationSplit>,
    /// The groups held out for validation.
    pub held_out: Vec<String>,
    /// The training records.
    pub train_records: usize,
    /// The validation records.
    pub validation_records: usize,
    /// The checks it passed.
    pub checks: Vec<CheckResult>,
}

/// A committed snapshot.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Snapshot {
    /// Its content address: the digest of its product (its identity and
    /// every file).
    pub id: Digest,
    /// The digest of its inputs.
    pub identity: Digest,
    /// Its readable directory.
    pub dir: PathBuf,
    /// When it was committed.
    pub created_at: String,
    /// What it was built from.
    pub record: SnapshotRecord,
}

fn store(project: &Path) -> ProductStore {
    ProductStore::new(project.join(SNAPSHOTS_DIR), Box::new(SystemClock))
}

fn view_of(project: &Path, name: &str, identity: &Digest) -> PathBuf {
    project
        .join(SNAPSHOTS_DIR)
        .join(format!("{name}-{}", &identity.hex()[..16]))
}

fn read(project: &Path, manifest: ProductManifest) -> Result<Snapshot, SpecError> {
    let store = store(project);
    let record_file = manifest
        .files
        .iter()
        .find(|f| f.path == SNAPSHOT_FILE)
        .ok_or_else(|| {
            SpecError::one(format!(
                "snapshot {} holds no {SNAPSHOT_FILE}",
                manifest.name
            ))
        })?;
    let file = store
        .open(&record_file.digest)
        .map_err(|e| SpecError::one(e.to_string()))?;
    let record: SnapshotRecord = serde_json::from_reader(file)
        .map_err(|e| SpecError::one(format!("{SNAPSHOT_FILE}: {e}")))?;
    let dir = view_of(project, &record.name, &manifest.stage);
    store
        .verify_product(&manifest.stage, &dir)
        .map_err(|e| SpecError::one(format!("snapshot {} does not verify: {e}", manifest.name)))?;
    Ok(Snapshot {
        id: manifest.digest(),
        identity: manifest.stage.clone(),
        dir,
        created_at: manifest.created_at,
        record,
    })
}

/// Every snapshot of the project, oldest first, each verified.
///
/// # Errors
/// The store cannot be read, or a snapshot does not verify.
pub fn snapshots(project: &Path) -> Result<Vec<Snapshot>, SpecError> {
    let mut out: Vec<Snapshot> = store(project)
        .list()
        .map_err(|e| SpecError::one(e.to_string()))?
        .into_iter()
        .map(|m| read(project, m))
        .collect::<Result<_, _>>()?;
    out.sort_by(|a, b| (&a.created_at, &a.id).cmp(&(&b.created_at, &b.id)));
    Ok(out)
}

/// The snapshot `id` names: its content address or identity, whole or a
/// unique prefix of its hex digits; verified.
///
/// # Errors
/// None or several match, or it does not verify.
pub fn snapshot(project: &Path, id: &str) -> Result<Snapshot, SpecError> {
    let wanted = id.split_once(':').map_or(id, |(_, hex)| hex);
    if wanted.is_empty() {
        return Err(SpecError::one(
            "name a snapshot by its id or a prefix of it",
        ));
    }
    let mut matching: Vec<ProductManifest> = store(project)
        .list()
        .map_err(|e| SpecError::one(e.to_string()))?
        .into_iter()
        .filter(|m| m.digest().hex().starts_with(wanted) || m.stage.hex().starts_with(wanted))
        .collect();
    match (matching.pop(), matching.len()) {
        (None, _) => Err(SpecError::one(format!(
            "no dataset snapshot {id} in this project"
        ))),
        (Some(only), 0) => read(project, only),
        (Some(_), others) => Err(SpecError::one(format!(
            "{} dataset snapshots match {id}; name more of its digits",
            others + 1
        ))),
    }
}

/// The snapshot already committed for `identity`, when there is one.
pub(super) fn existing(project: &Path, identity: &Digest) -> Result<Option<Snapshot>, SpecError> {
    match store(project).manifest(identity) {
        Ok(manifest) => read(project, manifest).map(Some),
        Err(splinter_store::factory::products::ProductError::UnknownProduct(_)) => Ok(None),
        Err(e) => Err(SpecError::one(e.to_string())),
    }
}

/// A fresh staging directory a snapshot is written into before it commits.
pub(super) fn begin(project: &Path) -> Result<Staging, SpecError> {
    store(project)
        .begin_staging()
        .map_err(|e| SpecError::one(e.to_string()))
}

/// Commits `staging` as the snapshot of `identity`.
pub(super) fn commit(
    project: &Path,
    identity: &Digest,
    name: &str,
    staging: Staging,
) -> Result<Snapshot, SpecError> {
    let view = view_of(project, name, identity);
    let manifest = store(project)
        .publish(identity, name, staging, &view)
        .map_err(|e| SpecError::one(e.to_string()))?;
    read(project, manifest)
}
