// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A snapshot written out for brain and other readers: its records as
//! brain trains them (`train.jsonl`, `validation.jsonl`, in the objective's
//! format), its manifest (`dataset.json`) and record (`snapshot.json`),
//! what each record supervises and every admission and exclusion, and,
//! for records that are conversations, the portable formats
//! `dataset.export` writes (`portable/`). Brain's dataset check reads the records for the target
//! before anything is written: a record it refuses fails the export.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_data::export::ExportFormat;

use super::build::TokenTotals;
use super::store::{snapshot, SNAPSHOT_FILE};
use super::SpecError;
use crate::recipe::ModelRef;
use crate::run::dataset::{TRAIN_FILE, VALIDATION_FILE};
use crate::training::Trainer;

/// What an export says of itself, beside the files.
pub const EXPORT_FILE: &str = "snapshot-export.json";
/// Where the portable formats go in an export.
pub const PORTABLE_DIR: &str = "portable";

/// A snapshot exported.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SnapshotExport {
    /// The snapshot.
    pub snapshot: Digest,
    /// Where it was written.
    pub out: PathBuf,
    /// Every file written beside the portable formats, by its digest.
    pub files: BTreeMap<String, Digest>,
    /// The records brain read for the target.
    pub records: usize,
    /// Their tokens, as brain counted them.
    pub tokens: Option<TokenTotals>,
    /// The target brain read them for.
    pub target: String,
    /// Whether the portable formats were written: a pair or a judged
    /// completion is no conversation any of them holds.
    pub portable: bool,
}

/// Whether the records of `objective` are conversations the portable
/// formats hold.
fn portable(objective: &str) -> bool {
    !matches!(objective, "preference" | "feedback")
}

fn copy(from: &Path, to: &Path) -> Result<Digest, SpecError> {
    let bytes =
        std::fs::read(from).map_err(|e| SpecError::one(format!("{}: {e}", from.display())))?;
    std::fs::write(to, &bytes).map_err(|e| SpecError::one(format!("{}: {e}", to.display())))?;
    Ok(Digest::of(&bytes))
}

/// Exports the snapshot `id` of `project` into `out`, a directory that
/// does not exist or is empty, after brain's dataset check (`trainer`) read
/// every record for the snapshot's target.
///
/// # Errors
/// No such snapshot, it does not verify, `out` holds files, no trainer is
/// given, brain refuses a record (each one named), or a file cannot be
/// written.
pub fn export(
    project: &Path,
    id: &str,
    out: &Path,
    trainer: Option<&dyn Trainer>,
) -> Result<SnapshotExport, SpecError> {
    let snapshot = snapshot(project, id)?;
    if std::fs::read_dir(out).is_ok_and(|mut d| d.next().is_some()) {
        return Err(SpecError::one(format!(
            "{} holds files; export into a new or empty directory",
            out.display()
        )));
    }
    let trainer = trainer.ok_or_else(|| {
        SpecError::one(
            "no brain service to check the export: configure one (--brain-endpoint, or brain on PATH)",
        )
    })?;
    let target: ModelRef = snapshot
        .record
        .target
        .parse()
        .map_err(|e| SpecError::one(format!("target {}: {e}", snapshot.record.target)))?;
    let mut lines = Vec::new();
    for split in [TRAIN_FILE, VALIDATION_FILE] {
        let path = snapshot.dir.join(split);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| SpecError::one(format!("{}: {e}", path.display())))?;
        lines.extend(text.lines().map(|l| (split, l.to_owned())));
    }
    let texts: Vec<String> = lines.iter().map(|(_, l)| l.clone()).collect();
    let checked = super::checks::read_by_brain(trainer, &target, &texts)
        .map_err(|e| SpecError::one(format!("brain's dataset check: {e}")))?;
    let refused: Vec<String> = lines
        .iter()
        .zip(&checked)
        .enumerate()
        .filter_map(|(at, ((split, _), result))| {
            result
                .as_ref()
                .err()
                .map(|why| format!("{split} record {at}: brain refused it: {why}"))
        })
        .collect();
    if !refused.is_empty() {
        return Err(SpecError(refused));
    }
    let counted: Vec<_> = checked.iter().flatten().collect();
    let tokens = (!counted.is_empty()).then(|| TokenTotals {
        records: counted.len(),
        total: counted.iter().map(|c| c.total).sum(),
        context: counted.iter().map(|c| c.context).sum(),
        supervised: counted.iter().map(|c| c.supervised).sum(),
    });
    std::fs::create_dir_all(out).map_err(|e| SpecError::one(format!("{}: {e}", out.display())))?;
    let mut files = BTreeMap::new();
    let entries = std::fs::read_dir(&snapshot.dir)
        .map_err(|e| SpecError::one(format!("{}: {e}", snapshot.dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| SpecError::one(e.to_string()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        // The view's own manifest is the store's record of its files.
        if name == splinter_store::factory::products::VIEW_MANIFEST || !entry.path().is_file() {
            continue;
        }
        files.insert(name.clone(), copy(&entry.path(), &out.join(&name))?);
    }
    if !files.contains_key(SNAPSHOT_FILE) {
        return Err(SpecError::one(format!(
            "the snapshot holds no {SNAPSHOT_FILE}"
        )));
    }
    let portable = portable(&snapshot.record.objective);
    if portable {
        crate::export_op::export_portable(
            &snapshot.dir,
            &out.join(PORTABLE_DIR),
            &ExportFormat::ALL,
        )
        .map_err(SpecError::one)?;
    }
    let export = SnapshotExport {
        snapshot: snapshot.id,
        out: out.to_path_buf(),
        files,
        records: lines.len(),
        tokens,
        target: snapshot.record.target,
        portable,
    };
    let path = out.join(EXPORT_FILE);
    let text = serde_json::to_vec_pretty(&export).map_err(|e| SpecError::one(e.to_string()))?;
    std::fs::write(&path, text).map_err(|e| SpecError::one(format!("{}: {e}", path.display())))?;
    Ok(export)
}
