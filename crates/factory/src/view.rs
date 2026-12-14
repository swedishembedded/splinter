// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose every product is a
// plain file any later step can read, for its clients. If your team needs
// expertise in reproducible machine-learning data factories, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Reading a committed stage's view: the trials of an attempt stage (whole,
//! or streamed a line at a time), the tasks a pin took, a dataset's
//! description and how many records a file holds, and a path confined to
//! the run. An operation reads the products bound to it through these, never
//! through the controller that made them.

use std::io::BufRead as _;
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
/// The decision a `promotion` stage made.
pub const RELEASE_FILE: &str = "release.json";
/// The file a run's lock is kept in: what makes a directory a run.
pub const LOCK_FILE: &str = "recipe.lock.json";

/// Whether `dir` is a factory run (it holds its lock).
#[must_use]
pub fn is_run(dir: &Path) -> bool {
    dir.join(LOCK_FILE).is_file()
}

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

/// The trials of the attempt stage whose view is `view`, all at once.
///
/// # Errors
/// The file is missing or a line is not a trial.
pub fn trials_of(view: &Path) -> Result<Vec<TrialResult>, ReadError> {
    read_trials(view)?.collect()
}

/// The trials of the attempt stage whose view is `view`, read one line at a
/// time, so a reader that filters or pages them holds one trial at a time.
///
/// # Errors
/// The file cannot be opened; each item, a line that cannot be read or is
/// not a trial.
pub fn read_trials(view: &Path) -> Result<Trials, ReadError> {
    let path = view.join(TRIALS_FILE);
    let file = std::fs::File::open(&path).map_err(|e| read_error(&path)(e.to_string()))?;
    Ok(Trials {
        lines: std::io::BufReader::new(file).lines(),
        path,
    })
}

/// The trials of an attempt stage's view, line by line ([`read_trials`]).
pub struct Trials {
    lines: std::io::Lines<std::io::BufReader<std::fs::File>>,
    path: PathBuf,
}

impl Iterator for Trials {
    type Item = Result<TrialResult, ReadError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let line = match self.lines.next()? {
                Ok(line) => line,
                Err(e) => return Some(Err(read_error(&self.path)(e.to_string()))),
            };
            if !line.trim().is_empty() {
                return Some(
                    serde_json::from_str(&line).map_err(|e| read_error(&self.path)(e.to_string())),
                );
            }
        }
    }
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

/// `relative`, a path inside the run directory `run`, resolved: refused when
/// it is absolute, names a parent (`..`) or a root, or resolves (through a
/// symbolic link) to anywhere outside the run. A path that does not exist
/// is returned as joined once its existing ancestors are inside, so a
/// reader can tell "absent" from "refused".
///
/// # Errors
/// The path leaves the run, or the run cannot be resolved.
pub fn confined(run: &Path, relative: &str) -> Result<PathBuf, ReadError> {
    let refused = |message: &str| ReadError {
        path: PathBuf::from(relative),
        message: message.to_owned(),
    };
    let parts = Path::new(relative);
    if relative.is_empty()
        || parts
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err(refused(
            "not a path inside the run: relative, without `..`, `.` or a root",
        ));
    }
    let root = run.canonicalize().map_err(|e| ReadError {
        path: run.to_path_buf(),
        message: e.to_string(),
    })?;
    // The deepest part of the path that exists decides where it leads.
    let mut existing = root.join(parts);
    let mut rest = Vec::new();
    loop {
        match existing.canonicalize() {
            Ok(resolved) => {
                if !resolved.starts_with(&root) {
                    return Err(refused("leads outside the run"));
                }
                return Ok(rest
                    .into_iter()
                    .rev()
                    .fold(resolved, |at, part| at.join(part)));
            }
            // A link whose target is missing could be made to lead anywhere.
            Err(_) if existing.symlink_metadata().is_ok() => {
                return Err(refused("a link that leads nowhere"));
            }
            Err(_) => {
                let Some(name) = existing.file_name().map(std::ffi::OsStr::to_os_string) else {
                    return Err(refused("leads outside the run"));
                };
                rest.push(name);
                if !existing.pop() {
                    return Err(refused("leads outside the run"));
                }
            }
        }
    }
}
