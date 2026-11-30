// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning runs over documents that stay where
// an organisation keeps them, captured and pinned for reproducibility, for its
// clients. If your team needs expertise in reproducible machine-learning runs
// over private data, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Host paths bound to a recipe's path-less inputs.
//!
//! A recipe can never name a host path: its inputs are paths of the task
//! repository, or are left without one for the person at the command line to
//! bind (`--input NAME=PATH`, [`crate::bindings`]). A bound input is captured
//! like a repository input: copied (never linked) into the run's product
//! `_inputs/NAME`, one entry per bound path under `files/` named by the
//! path's last component, and pinned in the lock as `input:NAME` by the digest
//! of those entries. A symbolic link is refused, as is a name two paths share.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use splinter_core::digest::{digest_of, Digest};

use crate::tree::{copy_input, entry_digest, TreeError};

/// The host paths bound to inputs, and what a run being resumed pinned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundInputs {
    /// The paths of each input, by name, in the order bound. Relative paths
    /// are the repository's.
    pub paths: BTreeMap<String, Vec<PathBuf>>,
    /// What the run being resumed pinned for each input: a path that is gone
    /// is answered by the copy the run committed, under this digest.
    pub pinned: BTreeMap<String, Digest>,
}

/// An input the run captured: where it is and what it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pinned {
    /// The canonical paths, as recorded in the run's origin.
    pub paths: Vec<PathBuf>,
    /// The digest of the captured entries.
    pub digest: Digest,
}

/// The lock's key for the input `name`.
#[must_use]
pub fn lock_key(name: &str) -> String {
    format!("input:{name}")
}

impl BoundInputs {
    /// The paths bound to `name`, resolved against `repository` and pinned.
    ///
    /// A path that no longer exists is accepted only when the run being
    /// resumed pinned the input: the committed copy stands for it.
    ///
    /// # Errors
    /// No path is bound, a path is missing or a symbolic link, the content
    /// cannot be digested, or two paths share a name.
    pub fn pin(&self, name: &str, repository: &Path) -> Result<Pinned, String> {
        let bound = self
            .paths
            .get(name)
            .filter(|paths| !paths.is_empty())
            .ok_or_else(|| format!("no path is bound: give --input {name}=PATH"))?;
        let mut paths = Vec::new();
        let mut gone = false;
        for given in bound {
            let path = repository.join(given);
            match std::fs::symlink_metadata(&path) {
                Ok(meta) if meta.is_symlink() => {
                    return Err(format!(
                        "{}: a symbolic link is not an input",
                        path.display()
                    ))
                }
                Ok(_) => paths.push(
                    std::fs::canonicalize(&path).map_err(|e| format!("{}: {e}", path.display()))?,
                ),
                Err(e)
                    if e.kind() == std::io::ErrorKind::NotFound
                        && self.pinned.contains_key(name) =>
                {
                    gone = true;
                    paths.push(path);
                }
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        let entries = names(&paths)?;
        let digest = match self.pinned.get(name) {
            Some(pinned) if gone => pinned.clone(),
            _ => digest_of(&digests(&entries)?),
        };
        Ok(Pinned { paths, digest })
    }
}

/// Each path under the name its copy has.
fn names(paths: &[PathBuf]) -> Result<Vec<(String, &Path)>, String> {
    let mut entries: Vec<(String, &Path)> = Vec::new();
    for path in paths {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .ok_or_else(|| format!("{}: has no name to copy it under", path.display()))?;
        if entries.iter().any(|(taken, _)| *taken == name) {
            return Err(format!(
                "two bound paths are named {name}; each is copied under its name"
            ));
        }
        entries.push((name, path));
    }
    Ok(entries)
}

fn digests(entries: &[(String, &Path)]) -> Result<BTreeMap<String, Digest>, String> {
    entries
        .iter()
        .map(|(name, path)| {
            entry_digest(path)
                .map(|digest| (name.clone(), digest))
                .map_err(|e| e.to_string())
        })
        .collect()
}

/// Copy `paths` into the directory `files`, each under its name, and say
/// what the copy holds, as [`BoundInputs::pin`] digests what it copies from.
///
/// # Errors
/// A path cannot be read, holds a symbolic link, or cannot be written.
pub fn capture(paths: &[PathBuf], files: &Path) -> Result<Digest, TreeError> {
    std::fs::create_dir_all(files).map_err(|source| TreeError {
        path: files.to_path_buf(),
        source,
    })?;
    let entries = names(paths).map_err(|message| TreeError {
        path: files.to_path_buf(),
        source: std::io::Error::other(message),
    })?;
    let mut copied = BTreeMap::new();
    for (name, path) in entries {
        let is_dir = std::fs::symlink_metadata(path)
            .map_err(|source| TreeError {
                path: path.to_path_buf(),
                source,
            })?
            .is_dir();
        // A directory keeps its name as a directory; a file keeps its own.
        copy_input(
            path,
            &if is_dir {
                files.join(&name)
            } else {
                files.to_path_buf()
            },
        )?;
        copied.insert(name.clone(), entry_digest(&files.join(&name))?);
    }
    Ok(digest_of(&copied))
}
