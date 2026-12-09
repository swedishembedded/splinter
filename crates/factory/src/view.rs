// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose every product is a
// plain file any later step can read, for its clients. If your team needs
// expertise in reproducible machine-learning data factories, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Reading a committed stage's view: the trials of an attempt stage, the
//! tasks a pin took, a dataset's description and how many records a file
//! holds. An operation reads the products bound to it through these, never
//! through the controller that made them.

use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use splinter_core::factory::product::{DatasetProduct, TrialResult};
use splinter_core::factory::task::TaskCollection;

/// An attempt stage's trials, one line each, by slot.
pub const TRIALS_FILE: &str = "trials.jsonl";
/// The tasks a `tasks.pin` stage took.
pub const COLLECTION_FILE: &str = "collection.json";
/// A dataset product's own description.
pub const DATASET_FILE: &str = "dataset.json";
/// The product of a stage that ended the run where it stood (a training
/// below its record floor): the stages that wait for it do not run.
pub const HALTED_FILE: &str = "halted.json";

/// A file of a view cannot be read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{}: {message}", path.display())]
pub struct ReadError {
    /// The file.
    pub path: PathBuf,
    /// What failed.
    pub message: String,
}

fn read_error(path: &Path) -> impl Fn(String) -> ReadError + '_ {
    move |message| ReadError {
        path: path.to_path_buf(),
        message,
    }
}

/// The trials of the attempt stage whose view is `view`.
///
/// # Errors
/// The file is missing or a line is not a trial.
pub fn trials_of(view: &Path) -> Result<Vec<TrialResult>, ReadError> {
    let path = view.join(TRIALS_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| read_error(&path)(e.to_string()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| read_error(&path)(e.to_string())))
        .collect()
}

/// The tasks the `tasks.pin` stage whose view is `view` took.
///
/// # Errors
/// The file is missing or not a collection.
pub fn tasks_of(view: &Path) -> Result<TaskCollection, ReadError> {
    json(&view.join(COLLECTION_FILE))
}

/// The dataset product of a committed dataset view.
///
/// # Errors
/// Its description cannot be read.
pub fn dataset_of(view: &Path) -> Result<DatasetProduct, ReadError> {
    json(&view.join(DATASET_FILE))
}

/// How many records (non-empty lines) the file `path` holds.
///
/// # Errors
/// The file cannot be read.
pub fn records_in(path: &Path) -> Result<u64, ReadError> {
    let text = std::fs::read_to_string(path).map_err(|e| read_error(path)(e.to_string()))?;
    Ok(text.lines().filter(|l| !l.trim().is_empty()).count() as u64)
}

/// Why the stage committed at `view` ended the run where it stood, when it
/// did.
#[must_use]
pub fn halted(view: &Path) -> Option<String> {
    let value: serde_json::Value = json(&view.join(HALTED_FILE)).ok()?;
    value["reason"].as_str().map(str::to_owned)
}

fn json<T: DeserializeOwned>(path: &Path) -> Result<T, ReadError> {
    let text = std::fs::read_to_string(path).map_err(|e| read_error(path)(e.to_string()))?;
    serde_json::from_str(&text).map_err(|e| read_error(path)(e.to_string()))
}
