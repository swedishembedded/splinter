// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes
// without a pipeline around them, each revision kept apart, for its
// clients. If your team needs expertise in authoring tasks for agent
// training and evaluation, you can procure our services by sending an email
// to info@swedishembedded.com.

//! Tasks written without a recipe, in the format a collection reads, with
//! every revision and every change to a collection kept.
//!
//! - [`create`] writes a new task as a manifest (`splinter.task/v1`,
//!   [`crate::task_manifest`]) at `ROOT/ID.yaml` of a collection, after
//!   checking that it compiles into the Harbor task a worker runs; it never
//!   writes over a task, a manifest or a folder, of that id.
//! - A task's **revision** is the digest of the Harbor task it is: the
//!   digest a run's lock pins ([`crate::collection`]). [`revise`] replaces a
//!   manifest and records the new revision with the one it replaced;
//!   [`record_revision`] records a task changed in its files (a Harbor task
//!   folder, or a manifest edited by hand) against its last recorded
//!   revision. A revision a run pinned never changes: the run keeps its own
//!   copy of every task it pinned.
//! - Every change made here is followed by a **snapshot** of the collection
//!   ([`snapshot`]): its pinned tasks (`splinter.tasks/1`) kept under
//!   `records/collections/HEX.json`, addressed by their digest, with the
//!   snapshot it follows. A snapshot is never rewritten, so adding a task
//!   invalidates nothing pinned from an earlier one.
//!
//! The records are the project's append-only `records/task-revisions.jsonl`
//! and `records/collection-snapshots.jsonl` ([`crate::project_records`]).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::{canonical_json, digest_of, Digest};
use splinter_core::factory::task::{plain_relative, TaskCollection};

use crate::collection::{self, LoadError};
use crate::project_records::{self, RecordError};
use crate::task_manifest::{self, TaskManifest};

/// The collection an empty project's tasks join.
pub const DEFAULT_COLLECTION: &str = "collections/tasks.yaml";

/// The directory of a project its collection files are in.
pub const COLLECTIONS_DIR: &str = "collections";

/// The record file of task revisions.
pub const REVISIONS: &str = "task-revisions.jsonl";

/// The record file of collection snapshots.
pub const SNAPSHOTS: &str = "collection-snapshots.jsonl";

/// The directory of `records/` each snapshot's tasks are kept in.
pub const SNAPSHOT_DIR: &str = "collections";

/// The schema of a [`Revision`].
pub const REVISION_SCHEMA: &str = "splinter.task-revision/v1";

/// The schema of a [`Snapshot`].
pub const SNAPSHOT_SCHEMA: &str = "splinter.collection-snapshot/v1";

/// The first line of a manifest written here.
const WRITTEN: &str = "# Written by `splinter tasks new`; yours to change.\n";

/// Why a task was not written or recorded.
#[derive(Debug, thiserror::Error)]
pub enum AuthoringError {
    /// The id or the task is not one a collection can hold, or does not
    /// compile.
    #[error("{0}")]
    Invalid(String),
    /// A task of the id is already there.
    #[error("{0} is already there; nothing was written")]
    Exists(String),
    /// No task of the id is there.
    #[error("{0}")]
    Missing(String),
    /// The collection cannot be read.
    #[error(transparent)]
    Collection(#[from] LoadError),
    /// A record cannot be kept or read.
    #[error(transparent)]
    Record(#[from] RecordError),
    /// A file cannot be written.
    #[error("{path}: {message}")]
    Io {
        /// The file.
        path: PathBuf,
        /// What failed.
        message: String,
    },
}

/// One revision of a task.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Revision {
    /// Always [`REVISION_SCHEMA`].
    pub schema: String,
    /// The collection file, relative to the project.
    pub collection: String,
    /// The task's id in it.
    pub task: String,
    /// The digest of the Harbor task it is.
    pub revision: Digest,
    /// The revision it replaced; none for a new task, or one recorded for
    /// the first time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces: Option<Digest>,
    /// When it was recorded (UTC).
    pub at: String,
}

/// One snapshot of a collection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Always [`SNAPSHOT_SCHEMA`].
    pub schema: String,
    /// The collection file, relative to the project.
    pub collection: String,
    /// The digest of its pinned tasks.
    pub snapshot: Digest,
    /// The snapshot it follows; none for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces: Option<Digest>,
    /// How many tasks it holds.
    pub tasks: usize,
    /// When it was recorded (UTC).
    pub at: String,
}

/// What [`create`] or [`revise`] wrote.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Authored {
    /// The task's id.
    pub task: String,
    /// Its manifest.
    pub path: PathBuf,
    /// Its revision now.
    pub revision: Revision,
    /// The collection's snapshot now.
    pub snapshot: Snapshot,
}

/// Writes `manifest` as the new task `id` of the collection file
/// `collection` (relative to `project`), records its revision and the
/// collection's new snapshot.
///
/// # Errors
/// The id is not a plain path or names a manifest file, a task of the id is
/// there, the task does not compile, or a file cannot be written.
pub fn create(
    project: &Path,
    collection: &str,
    id: &str,
    manifest: &TaskManifest,
) -> Result<Authored, AuthoringError> {
    let (manifest_path, _) = places(project, collection, id)?;
    folder_place(project, collection, id)?;
    let text = compiled_text(project, id, manifest, &manifest_path)?;
    write_file(&manifest_path, &text, false)?;
    let revision = recorded(project, collection, id, None)?;
    Ok(Authored {
        task: id.to_owned(),
        path: manifest_path,
        revision,
        snapshot: snapshot(project, collection)?,
    })
}

/// Replaces the manifest of the task `id` of `collection` with `manifest`,
/// records the new revision with the one it replaced, and the collection's
/// new snapshot. A manifest that compiles to the same task records nothing.
///
/// # Errors
/// No manifest of the id is there (a Harbor task folder is changed in its
/// files and recorded with [`record_revision`]), the task does not compile,
/// or a file cannot be written.
pub fn revise(
    project: &Path,
    collection: &str,
    id: &str,
    manifest: &TaskManifest,
) -> Result<Authored, AuthoringError> {
    let (manifest_path, folder) = places(project, collection, id)?;
    if !manifest_path.is_file() {
        return Err(AuthoringError::Missing(if folder.is_dir() {
            format!(
                "{} is a Harbor task folder: change its files and record the revision",
                folder.display()
            )
        } else {
            format!("{collection} has no task {id}")
        }));
    }
    let before = match last_revision(project, collection, id)? {
        Some(last) => last,
        None => pinned(project, collection, id)?,
    };
    let text = compiled_text(project, id, manifest, &manifest_path)?;
    write_file(&manifest_path, &text, true)?;
    let revision = match record_revision(project, collection, id)? {
        Some(revision) => revision,
        None => recorded_as(collection, id, before, None),
    };
    Ok(Authored {
        task: id.to_owned(),
        path: manifest_path,
        revision,
        snapshot: snapshot(project, collection)?,
    })
}

/// Records the task `id` of `collection` as it is now, against its last
/// recorded revision, and the collection's snapshot; `None` when it is that
/// revision already.
///
/// # Errors
/// No task of the id is there, or the collection or the records cannot be
/// read or written.
pub fn record_revision(
    project: &Path,
    collection: &str,
    id: &str,
) -> Result<Option<Revision>, AuthoringError> {
    let now = pinned(project, collection, id)?;
    let last = last_revision(project, collection, id)?;
    if last.as_ref() == Some(&now) {
        return Ok(None);
    }
    let revision = recorded(project, collection, id, last)?;
    snapshot(project, collection)?;
    Ok(Some(revision))
}

/// The snapshot of `collection` as it is now: kept, and recorded after the
/// last one, when it differs from that one.
///
/// # Errors
/// The collection cannot be read, or the snapshot cannot be written.
pub fn snapshot(project: &Path, collection: &str) -> Result<Snapshot, AuthoringError> {
    let loaded = collection::load(project, collection)?;
    let digest = digest_of(&loaded.collection);
    let last = snapshots(project)?
        .into_iter()
        .rev()
        .find(|s| s.collection == collection);
    if let Some(last) = last.as_ref().filter(|s| s.snapshot == digest) {
        return Ok(last.clone());
    }
    let snapshot = Snapshot {
        schema: SNAPSHOT_SCHEMA.into(),
        collection: collection.to_owned(),
        snapshot: digest,
        replaces: last.map(|s| s.snapshot),
        tasks: loaded.collection.tasks.len(),
        at: splinter_core::clock::utc_now(),
    };
    let file = snapshot_path(project, &snapshot);
    if !file.is_file() {
        let bytes = canonical_json(&loaded.collection).map_err(|e| AuthoringError::Io {
            path: file.clone(),
            message: e.to_string(),
        })?;
        write_file(&file, &String::from_utf8_lossy(&bytes), true)?;
    }
    project_records::append(project, SNAPSHOTS, &snapshot)?;
    Ok(snapshot)
}

/// Where the tasks of `snapshot` are kept.
#[must_use]
pub fn snapshot_path(project: &Path, snapshot: &Snapshot) -> PathBuf {
    project_records::path(project, SNAPSHOT_DIR).join(format!("{}.json", snapshot.snapshot.hex()))
}

/// The tasks a snapshot pinned, read back from where they are kept.
///
/// # Errors
/// The file is missing or not a pinned collection.
pub fn snapshot_tasks(
    project: &Path,
    snapshot: &Snapshot,
) -> Result<TaskCollection, AuthoringError> {
    let file = snapshot_path(project, snapshot);
    let text = std::fs::read(&file).map_err(|e| AuthoringError::Io {
        path: file.clone(),
        message: e.to_string(),
    })?;
    serde_json::from_slice(&text).map_err(|e| AuthoringError::Io {
        path: file,
        message: e.to_string(),
    })
}

/// Every task revision the project recorded, oldest first.
///
/// # Errors
/// The record file cannot be read.
pub fn revisions(project: &Path) -> Result<Vec<Revision>, AuthoringError> {
    Ok(project_records::read(project, REVISIONS)?)
}

/// Every collection snapshot the project recorded, oldest first.
///
/// # Errors
/// The record file cannot be read.
pub fn snapshots(project: &Path) -> Result<Vec<Snapshot>, AuthoringError> {
    Ok(project_records::read(project, SNAPSHOTS)?)
}

/// The collection files of `project`: every `collections/*.yaml` that is a
/// collection file, by its path relative to the project, sorted.
///
/// # Errors
/// The directory cannot be read.
pub fn collection_files(project: &Path) -> Result<Vec<String>, AuthoringError> {
    let dir = project.join(COLLECTIONS_DIR);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(AuthoringError::Io {
                path: dir,
                message: e.to_string(),
            })
        }
    };
    let mut found: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let relative = format!("{COLLECTIONS_DIR}/{name}");
            (name.ends_with(".yaml") && collection::read_file(project, &relative).is_ok())
                .then_some(relative)
        })
        .collect();
    found.sort();
    Ok(found)
}

/// The collection file and id a task reference names: `ID`, searched in
/// every collection of the project and required to be in exactly one, or
/// `COLLECTION:ID`, the collection named by its file (`collections/x.yaml`)
/// or by the `name` its file gives.
///
/// # Errors
/// No collection, or more than one, holds the task.
pub fn locate(project: &Path, reference: &str) -> Result<(String, String), AuthoringError> {
    let files = collection_files(project)?;
    let (wanted, id) = match reference.split_once(':') {
        Some((collection, id)) => (Some(collection), id),
        None => (None, reference),
    };
    let mut holders = Vec::new();
    for file in &files {
        let named = collection::read_file(project, file).map(|f| f.name).ok();
        if wanted.is_some_and(|w| w != file && Some(w) != named.as_deref()) {
            continue;
        }
        let holds = collection::task_sources(project, file)
            .is_ok_and(|sources| sources.iter().any(|s| s.id == id));
        if holds {
            holders.push(file.clone());
        }
    }
    match holders.as_slice() {
        [one] => Ok((one.clone(), id.to_owned())),
        [] => Err(AuthoringError::Missing(format!(
            "no collection of the project ({}) holds a task {id}",
            if files.is_empty() {
                "it has none".to_owned()
            } else {
                files.join(", ")
            }
        ))),
        many => Err(AuthoringError::Invalid(format!(
            "{} each hold a task {id}; name one as COLLECTION:{id}",
            many.join(" and ")
        ))),
    }
}

/// The folder a new Harbor task `id` of `collection` is written to, once
/// it is checked as [`create`] checks a new task's place: a plain id, and
/// no task, manifest or folder of the id there.
///
/// # Errors
/// The id is not one a collection can hold, or a task of it is there.
pub fn folder_place(project: &Path, collection: &str, id: &str) -> Result<PathBuf, AuthoringError> {
    let (manifest_path, folder) = places(project, collection, id)?;
    for there in [&manifest_path, &folder] {
        if there.exists() {
            return Err(AuthoringError::Exists(there.display().to_string()));
        }
    }
    Ok(folder)
}

/// Records the task `id` of `collection`, written there just now, as a new
/// task's first revision.
///
/// # Errors
/// No task of the id is there, or the records cannot be written.
pub fn record_new(project: &Path, collection: &str, id: &str) -> Result<Revision, AuthoringError> {
    recorded(project, collection, id, None)
}

/// The manifest file and the folder a task `id` of `collection` would be.
fn places(
    project: &Path,
    collection: &str,
    id: &str,
) -> Result<(PathBuf, PathBuf), AuthoringError> {
    if !plain_relative(id) || id.ends_with(".yaml") {
        return Err(AuthoringError::Invalid(format!(
            "task id {id:?} is not a relative path of plain segments without `.yaml` \
             (`train/001-first`)"
        )));
    }
    let file = collection::read_file(project, collection)?;
    let root = project.join(file.root);
    Ok((root.join(format!("{id}.yaml")), root.join(id)))
}

/// Every problem with writing the `splinter.task/v1` document `text` as the
/// task `id` of the collection file `collection`: as a new task, or with
/// `replacing` as a revision of the manifest of the id; empty when
/// [`create`] (or [`revise`]) would write it. What a form checks each edit
/// against before it writes.
#[must_use]
pub fn problems(
    project: &Path,
    collection: &str,
    id: &str,
    text: &str,
    replacing: bool,
) -> Vec<String> {
    let mut found = Vec::new();
    let place = match places(project, collection, id) {
        Ok((manifest_path, folder)) => {
            if replacing && !manifest_path.is_file() {
                found.push(format!("{collection} has no task {id} written as one file"));
            }
            if !replacing {
                for there in [&manifest_path, &folder] {
                    if there.exists() {
                        found.push(format!("{} is already there", there.display()));
                    }
                }
            }
            Some(manifest_path)
        }
        Err(e) => {
            found.push(e.to_string());
            None
        }
    };
    match serde_yaml::from_str::<TaskManifest>(text) {
        Err(e) => found.push(format!("the task does not parse: {e}")),
        Ok(manifest) => {
            let fields = task_manifest::problems(&manifest);
            if fields.is_empty() {
                if let Some(path) = place.filter(|_| found.is_empty()) {
                    if let Err(e) = compiled_text(project, id, &manifest, &path) {
                        found.push(e.to_string());
                    }
                }
            }
            found.extend(fields);
        }
    }
    found
}

/// The text of `manifest` as written at `path`, once it is checked and
/// compiles into a Harbor task of the id.
fn compiled_text(
    project: &Path,
    id: &str,
    manifest: &TaskManifest,
    path: &Path,
) -> Result<String, AuthoringError> {
    let manifest = task_manifest::check(manifest.clone()).map_err(AuthoringError::Invalid)?;
    let scratch = tempfile::tempdir().map_err(|e| AuthoringError::Io {
        path: std::env::temp_dir(),
        message: e.to_string(),
    })?;
    let base = path.parent().unwrap_or(project);
    task_manifest::compile_manifest(&manifest, base, id, project, &scratch.path().join("task"))
        .map_err(|e| AuthoringError::Invalid(format!("task {id} does not compile: {e}")))?;
    let yaml =
        serde_yaml::to_string(&manifest).map_err(|e| AuthoringError::Invalid(e.to_string()))?;
    Ok(format!("{WRITTEN}{yaml}"))
}

/// Writes `text` to `path` whole or not at all: through a file beside it,
/// renamed into place, over an existing file only with `replace`.
fn write_file(path: &Path, text: &str, replace: bool) -> Result<(), AuthoringError> {
    let fail = |message: String| AuthoringError::Io {
        path: path.to_path_buf(),
        message,
    };
    let parent = path
        .parent()
        .ok_or_else(|| fail("no parent directory".into()))?;
    std::fs::create_dir_all(parent).map_err(|e| fail(e.to_string()))?;
    let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(|e| fail(e.to_string()))?;
    std::io::Write::write_all(&mut staged, text.as_bytes())
        .and_then(|()| staged.as_file().sync_all())
        .map_err(|e| fail(e.to_string()))?;
    if replace {
        staged
            .persist(path)
            .map_err(|e| fail(e.error.to_string()))?;
    } else {
        staged
            .persist_noclobber(path)
            .map_err(|e| match e.error.kind() {
                std::io::ErrorKind::AlreadyExists => {
                    AuthoringError::Exists(path.display().to_string())
                }
                _ => fail(e.error.to_string()),
            })?;
    }
    Ok(())
}

/// The digest the collection pins for the task `id` now.
fn pinned(project: &Path, collection: &str, id: &str) -> Result<Digest, AuthoringError> {
    let loaded = collection::load(project, collection)?;
    loaded
        .collection
        .task(id)
        .map(|t| t.digest.clone())
        .ok_or_else(|| AuthoringError::Missing(format!("{collection} has no task {id}")))
}

/// The last revision recorded of the task `id` of `collection`.
fn last_revision(
    project: &Path,
    collection: &str,
    id: &str,
) -> Result<Option<Digest>, AuthoringError> {
    Ok(revisions(project)?
        .into_iter()
        .rev()
        .find(|r| r.collection == collection && r.task == id)
        .map(|r| r.revision))
}

/// Records the task `id` as it is pinned now, replacing `replaces`.
fn recorded(
    project: &Path,
    collection: &str,
    id: &str,
    replaces: Option<Digest>,
) -> Result<Revision, AuthoringError> {
    let revision = recorded_as(collection, id, pinned(project, collection, id)?, replaces);
    project_records::append(project, REVISIONS, &revision)?;
    Ok(revision)
}

/// The record of revision `revision` of the task `id`, not yet kept.
fn recorded_as(collection: &str, id: &str, revision: Digest, replaces: Option<Digest>) -> Revision {
    Revision {
        schema: REVISION_SCHEMA.into(),
        collection: collection.to_owned(),
        task: id.to_owned(),
        revision,
        replaces,
        at: splinter_core::clock::utc_now(),
    }
}
