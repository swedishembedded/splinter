// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning projects whose every decision is
// kept as an append-only record a person can read back, for its clients. If
// your team needs expertise in auditable experiment records, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The append-only records a project keeps of what was done to its objects,
//! under `records/` in the project directory: one JSON line per record,
//! never rewritten. Task revisions, collection snapshots and task
//! validations are kept here.
//!
//! A record is appended with one write of one line to a file opened for
//! appending, so concurrent writers on a local file system interleave whole
//! lines. A line that does not parse (a write cut short by a crash) is
//! reported by [`read`], never skipped.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;

/// The directory of a project its records are kept in.
pub const RECORDS_DIR: &str = "records";

/// Why a record could not be kept or read.
#[derive(Debug, thiserror::Error)]
#[error("{path}: {message}")]
pub struct RecordError {
    /// The file.
    pub path: PathBuf,
    /// What failed.
    pub message: String,
}

/// The record file `name` of the project `project`.
#[must_use]
pub fn path(project: &Path, name: &str) -> PathBuf {
    project.join(RECORDS_DIR).join(name)
}

/// Appends `record` as one line to the record file `name` of `project`,
/// creating the directory and the file when missing.
///
/// # Errors
/// The record cannot be serialized, or the file cannot be written.
pub fn append<T: Serialize>(project: &Path, name: &str, record: &T) -> Result<(), RecordError> {
    append_to(&path(project, name), record)
}

/// Appends `record` as one line to the append-only file `file`, creating
/// its directory and the file when missing: one write of one line, synced.
///
/// # Errors
/// The record cannot be serialized, or the file cannot be written.
pub fn append_to<T: Serialize>(file: &Path, record: &T) -> Result<(), RecordError> {
    let fail = |message: String| RecordError {
        path: file.to_path_buf(),
        message,
    };
    let mut line = serde_json::to_string(record).map_err(|e| fail(e.to_string()))?;
    line.push('\n');
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent).map_err(|e| fail(e.to_string()))?;
    }
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
        .map_err(|e| fail(e.to_string()))?;
    out.write_all(line.as_bytes())
        .and_then(|()| out.sync_data())
        .map_err(|e| fail(e.to_string()))
}

/// Every record of the file `name` of `project`, oldest first; none when
/// the file does not exist.
///
/// # Errors
/// The file cannot be read, or a line of it is not such a record (named by
/// its number).
pub fn read<T: DeserializeOwned>(project: &Path, name: &str) -> Result<Vec<T>, RecordError> {
    read_from(&path(project, name))
}

/// Every record of the append-only file `file`, oldest first; none when it
/// does not exist.
///
/// # Errors
/// As [`read`].
pub fn read_from<T: DeserializeOwned>(file: &Path) -> Result<Vec<T>, RecordError> {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(RecordError {
                path: file.to_path_buf(),
                message: e.to_string(),
            })
        }
    };
    parse_lines(file, &text)
}

/// Every record of `text`, the content of the append-only file `file`.
///
/// # Errors
/// A line is not such a record (named by its number).
pub fn parse_lines<T: DeserializeOwned>(file: &Path, text: &str) -> Result<Vec<T>, RecordError> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(number, line)| {
            serde_json::from_str(line).map_err(|e| RecordError {
                path: file.to_path_buf(),
                message: format!("line {}: {e}", number + 1),
            })
        })
        .collect()
}
