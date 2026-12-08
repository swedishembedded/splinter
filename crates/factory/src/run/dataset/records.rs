// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to what it was made from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The record files every dataset product holds, however it was made:
//! `train.jsonl` and `validation.jsonl` (one training record per line), and
//! `accepted.jsonl`, `excluded.jsonl` and `supervision.jsonl` (one row per
//! line: what was admitted, what was left out and why, what each record
//! supervises), pinned in the product's description by their digests.

use std::fmt::Debug;

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::factory::execution::FileRef;
use splinter_store::factory::products::Staging;

use super::super::{io, write_lines, RunError};

/// The training records.
pub(crate) const TRAIN_FILE: &str = "train.jsonl";
/// The validation records.
pub(crate) const VALIDATION_FILE: &str = "validation.jsonl";
const ACCEPTED_FILE: &str = "accepted.jsonl";
const EXCLUDED_FILE: &str = "excluded.jsonl";
const SUPERVISION_FILE: &str = "supervision.jsonl";

/// Write `lines`, each a training record already rendered, as the record
/// file `name` (`TRAIN_FILE` or `VALIDATION_FILE`).
pub(crate) fn write_records<L: AsRef<str>>(
    staging: &Staging,
    name: &str,
    lines: impl IntoIterator<Item = L>,
) -> Result<(), RunError> {
    let mut text = String::new();
    for line in lines {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(line.as_ref());
    }
    if !text.is_empty() {
        text.push('\n');
    }
    let path = staging.path().join(name);
    std::fs::write(&path, text).map_err(io(&path))
}

/// Write the rows of what was accepted, what was excluded, and what each
/// record supervises.
pub(crate) fn write_rows(
    staging: &Staging,
    accepted: &[impl Serialize],
    excluded: &[impl Serialize],
    supervision: &[impl Serialize],
) -> Result<(), RunError> {
    write_lines(&staging.path().join(ACCEPTED_FILE), accepted)?;
    write_lines(&staging.path().join(EXCLUDED_FILE), excluded)?;
    write_lines(&staging.path().join(SUPERVISION_FILE), supervision)
}

/// The five record files, written and pinned by their digests.
pub(crate) struct RecordFiles {
    pub(crate) train: FileRef,
    pub(crate) validation: FileRef,
    pub(crate) accepted: FileRef,
    pub(crate) excluded: FileRef,
    pub(crate) supervision: FileRef,
}

impl RecordFiles {
    /// The record files `staging` holds.
    pub(crate) fn pinned(staging: &Staging) -> Result<Self, RunError> {
        Ok(Self {
            train: file_ref(staging, TRAIN_FILE)?,
            validation: file_ref(staging, VALIDATION_FILE)?,
            accepted: file_ref(staging, ACCEPTED_FILE)?,
            excluded: file_ref(staging, EXCLUDED_FILE)?,
            supervision: file_ref(staging, SUPERVISION_FILE)?,
        })
    }
}

/// The file `name` of the product being staged, by its digest.
pub(crate) fn file_ref(staging: &Staging, name: &str) -> Result<FileRef, RunError> {
    let path = staging.path().join(name);
    let file = std::fs::File::open(&path).map_err(io(&path))?;
    Ok(FileRef {
        path: name.to_owned(),
        digest: Digest::of_reader(file).map_err(io(&path))?,
    })
}

/// The name an exclusion's reason is counted under: its serialized name.
pub(crate) fn reason_name(reason: &(impl Serialize + Debug)) -> String {
    serde_json::to_value(reason)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{reason:?}"))
}
