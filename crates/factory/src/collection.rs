// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pinned, verifiable task collections for
// agent training and evaluation for its clients. If your team needs
// expertise in benchmark task design, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A task collection file of the task repository, and the Harbor task
//! directories it names.
//!
//! ```yaml
//! schema: splinter.collection/v1
//! name: vim-mastery
//! root: tasks/vim
//! include: [train, eval]
//! ```
//!
//! Every directory under `root` holding a `task.toml` is a task (Harbor's
//! format); its id is its path relative to `root`, its split the first
//! segment of that path, its family the `family` (or `bench_family`)
//! metadata key, and its digest the digest of its whole directory. Every
//! task manifest under `root` (a `.yaml` file naming `splinter.task/v1`) is
//! a task too, its id its path without `.yaml`: it is compiled into the
//! Harbor task it stands for ([`crate::task_manifest`]), and its digest is
//! that task's. `include` keeps only the ids under the given prefixes.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::factory::task::{TaskCollection, TaskRef};

use crate::recipe::RecipeError;
use crate::tree::{tree_digest, TreeError};

/// The schema every collection file names.
pub const COLLECTION_SCHEMA: &str = "splinter.collection/v1";

/// A collection file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectionFile {
    /// Always [`COLLECTION_SCHEMA`].
    pub schema: String,
    /// The collection's name.
    pub name: String,
    /// The directory holding the tasks, relative to the repository root.
    pub root: String,
    /// Only tasks whose id starts with one of these path prefixes.
    #[serde(default)]
    pub include: Vec<String>,
    /// The command (an argv, run from the repository root) that writes the
    /// task directories under `root`: a task repository's own compiler of
    /// its task sources. `splinter generate` runs it; a run reads only what
    /// it wrote.
    #[serde(default)]
    pub generate: Option<Vec<String>>,
    /// A final evaluation collection: only a protected evaluation plan's
    /// examiner reads its tasks. [`load`] and [`task_sources`] refuse it,
    /// so no stage pins, attempts, curates, builds a dataset from or tunes
    /// on it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sealed: bool,
}

/// Why a collection cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// The file is wrong.
    #[error(transparent)]
    Recipe(#[from] RecipeError),
    /// A task directory cannot be read.
    #[error(transparent)]
    Tree(#[from] TreeError),
    /// A `task.toml` is unreadable.
    #[error("{path}: {message}")]
    Task {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
    /// The collection is refused.
    #[error(transparent)]
    Collection(#[from] splinter_core::factory::task::CollectionError),
    /// The collection is sealed: its tasks are its examiner's alone.
    #[error(
        "{0} is sealed: only a protected evaluation plan's examiner reads its tasks, so nothing pins, \
         attempts, curates, builds a dataset from or tunes on it"
    )]
    Sealed(String),
}

/// A loaded collection: the pinned tasks and where their directories are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedCollection {
    /// The pinned tasks.
    pub collection: TaskCollection,
    /// The directory the task ids are relative to.
    pub root: PathBuf,
    /// The Harbor tasks compiled from the manifests among them, kept for as
    /// long as the collection is.
    compiled: Option<Compiled>,
}

/// The directory a collection's manifests were compiled into.
#[derive(Clone, Debug)]
struct Compiled(std::sync::Arc<tempfile::TempDir>);

impl PartialEq for Compiled {
    fn eq(&self, other: &Self) -> bool {
        self.0.path() == other.0.path()
    }
}

impl Eq for Compiled {}

impl LoadedCollection {
    /// The Harbor task directory of the task `id`: under the root, or where
    /// its manifest was compiled.
    #[must_use]
    pub fn dir(&self, id: &str) -> PathBuf {
        match &self.compiled {
            Some(compiled) if compiled.0.path().join(id).is_dir() => compiled.0.path().join(id),
            _ => self.root.join(id),
        }
    }

    /// The tasks of `split`, or every task.
    #[must_use]
    pub fn split(&self, split: Option<&str>) -> Vec<&TaskRef> {
        self.collection
            .tasks
            .iter()
            .filter(|t| split.is_none() || t.split.as_deref() == split)
            .collect()
    }
}

/// Load the collection file at `file` (repository-relative `relative`) under
/// the repository `root`.
///
/// # Errors
/// The file or a task is unreadable, the collection is empty, or it is
/// sealed.
pub fn load(repository: &Path, relative: &str) -> Result<LoadedCollection, LoadError> {
    let file = open_file(repository, relative)?;
    let root = repository.join(&file.root);
    if !root.is_dir() {
        let hint = match &file.generate {
            Some(_) => format!("; `splinter generate {relative}` writes it"),
            None => String::new(),
        };
        return Err(RecipeError(vec![format!(
            "{relative}: its root {} does not exist{hint}",
            file.root
        )])
        .into());
    }
    scan(repository, &root, file.name, &file.include)
}

/// The collection file at `relative` under the repository `repository`,
/// read and checked (its schema, a plain relative root), its tasks not
/// read.
///
/// # Errors
/// The file is unreadable or not a collection file.
pub fn read_file(repository: &Path, relative: &str) -> Result<CollectionFile, LoadError> {
    let path = repository.join(relative);
    let text = std::fs::read_to_string(&path).map_err(|e| LoadError::Task {
        path: path.clone(),
        message: e.to_string(),
    })?;
    let file: CollectionFile =
        serde_yaml::from_str(&text).map_err(|e| RecipeError(vec![format!("{relative}: {e}")]))?;
    if file.schema != COLLECTION_SCHEMA {
        return Err(RecipeError(vec![format!(
            "{relative}: schema is {:?}; expected {COLLECTION_SCHEMA}",
            file.schema
        )])
        .into());
    }
    if !splinter_core::factory::task::plain_relative(&file.root) {
        return Err(RecipeError(vec![format!(
            "{relative}: root {:?} is not a plain relative path",
            file.root
        )])
        .into());
    }
    Ok(file)
}

/// The collection file at `relative`, read and checked, refused when it is
/// sealed: what reads its tasks goes through here.
fn open_file(repository: &Path, relative: &str) -> Result<CollectionFile, LoadError> {
    let file = read_file(repository, relative)?;
    if file.sealed {
        return Err(LoadError::Sealed(relative.to_owned()));
    }
    Ok(file)
}

/// The tasks below `root` (every directory holding a `task.toml`, and every
/// task manifest, compiled with its environment read from `repository`), as
/// the collection `name`; with `include`, only the tasks at or below those
/// prefixes. A collection a stage produced is read this way, its root the
/// product's view.
///
/// # Errors
/// A task cannot be read or compiled, or two share an id.
pub fn scan(
    repository: &Path,
    root: &Path,
    name: String,
    include: &[String],
) -> Result<LoadedCollection, LoadError> {
    let mut found = Vec::new();
    find_tasks(root, root, &mut found)?;
    let mut tasks = Vec::new();
    let mut compiled: Option<tempfile::TempDir> = None;
    for path in found {
        let manifest = path.is_file();
        let relative = if manifest {
            path.with_extension("")
        } else {
            path.clone()
        };
        let id = relative
            .strip_prefix(root)
            .map_err(|e| LoadError::Task {
                path: path.clone(),
                message: e.to_string(),
            })?
            .to_string_lossy()
            .replace('\\', "/");
        let wanted = include.is_empty()
            || include
                .iter()
                .any(|prefix| id == *prefix || id.starts_with(&format!("{prefix}/")));
        if !wanted {
            continue;
        }
        let dir = if manifest {
            let into = match &compiled {
                Some(dir) => dir,
                None => compiled.insert(tempfile::tempdir().map_err(|e| LoadError::Task {
                    path: path.clone(),
                    message: e.to_string(),
                })?),
            };
            let dir = into.path().join(&id);
            crate::task_manifest::compile(&path, &id, repository, &dir).map_err(|message| {
                LoadError::Task {
                    path: path.clone(),
                    message,
                }
            })?;
            dir
        } else {
            path
        };
        tasks.push(task_ref(&dir, id)?);
    }
    Ok(LoadedCollection {
        collection: TaskCollection::new(name, tasks)?,
        root: root.to_path_buf(),
        compiled: compiled.map(|dir| Compiled(std::sync::Arc::new(dir))),
    })
}

/// Where one task of a collection is written, before it is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskSource {
    /// Its id in the collection.
    pub id: String,
    /// Its manifest file, or its Harbor task folder.
    pub path: PathBuf,
    /// Whether it is a manifest, compiled when it is pinned.
    pub manifest: bool,
}

/// Every task of the collection file `relative` under `repository`, by id,
/// with where it is written, none of them read: what reports on each task
/// alone reads, where [`load`] refuses the whole collection for one task it
/// cannot compile.
///
/// # Errors
/// The collection file, or a directory under its root, cannot be read, or
/// the collection is sealed.
pub fn task_sources(repository: &Path, relative: &str) -> Result<Vec<TaskSource>, LoadError> {
    let file = open_file(repository, relative)?;
    let root = repository.join(&file.root);
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    sources_under(&root, &file.include)
}

/// Where the tasks of the sealed collection `relative` are written, none of
/// them read: what keeps everything else away from them, for its examiner.
///
/// # Errors
/// The collection file, or a directory under its root, cannot be read.
pub fn sealed_task_paths(repository: &Path, relative: &str) -> Result<Vec<PathBuf>, LoadError> {
    let file = read_file(repository, relative)?;
    let root = repository.join(&file.root);
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    Ok(sources_under(&root, &file.include)?
        .into_iter()
        .map(|s| s.path)
        .collect())
}

/// Every task under the directory `root` (a directory holding a
/// `task.toml`, or a task manifest), by its id relative to `root`, with
/// where it is written, none of them read; with `include`, only those at or
/// below those prefixes.
///
/// # Errors
/// A directory under `root` cannot be read.
pub fn sources_under(root: &Path, include: &[String]) -> Result<Vec<TaskSource>, LoadError> {
    let mut found = Vec::new();
    find_tasks(root, root, &mut found)?;
    Ok(found
        .into_iter()
        .filter_map(|path| {
            let manifest = path.is_file();
            let relative = if manifest {
                path.with_extension("")
            } else {
                path.clone()
            };
            let id = relative
                .strip_prefix(root)
                .ok()?
                .to_string_lossy()
                .replace('\\', "/");
            let wanted = include.is_empty()
                || include
                    .iter()
                    .any(|prefix| id == *prefix || id.starts_with(&format!("{prefix}/")));
            wanted.then_some(TaskSource { id, path, manifest })
        })
        .collect())
}

/// The pinned form of the task `source` (its digest, name, family and
/// split) and the Harbor task directory it is: its folder, or its manifest
/// compiled into `compiled/ID` with its environment read from `repository`.
///
/// # Errors
/// The task cannot be read or compiled.
pub fn read_task(
    repository: &Path,
    source: &TaskSource,
    compiled: &Path,
) -> Result<(TaskRef, PathBuf), LoadError> {
    let dir = if source.manifest {
        let dir = compiled.join(&source.id);
        crate::task_manifest::compile(&source.path, &source.id, repository, &dir).map_err(
            |message| LoadError::Task {
                path: source.path.clone(),
                message,
            },
        )?;
        dir
    } else {
        source.path.clone()
    };
    Ok((task_ref(&dir, source.id.clone())?, dir))
}

fn find_tasks(root: &Path, dir: &Path, found: &mut Vec<PathBuf>) -> Result<(), LoadError> {
    if dir.join("task.toml").is_file() && dir != root {
        found.push(dir.to_path_buf());
        return Ok(());
    }
    let read = |e: std::io::Error| LoadError::Task {
        path: dir.to_path_buf(),
        message: e.to_string(),
    };
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(read)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()
        .map_err(read)?;
    entries.sort();
    for entry in entries {
        let name = entry
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if entry.is_dir() && !entry.is_symlink() && !name.starts_with('.') {
            find_tasks(root, &entry, found)?;
        } else if !entry.is_symlink() && crate::task_manifest::is_manifest(&entry) {
            found.push(entry);
        }
    }
    Ok(())
}

fn task_ref(dir: &Path, id: String) -> Result<TaskRef, LoadError> {
    let path = dir.join("task.toml");
    let fail = |message: String| LoadError::Task {
        path: path.clone(),
        message,
    };
    let text = std::fs::read_to_string(&path).map_err(|e| fail(e.to_string()))?;
    let toml: toml::Value = text
        .parse()
        .map_err(|e: toml::de::Error| fail(e.to_string()))?;
    let name = toml
        .get("task")
        .and_then(|t| t.get("name"))
        .and_then(toml::Value::as_str)
        .map_or_else(|| id.clone(), str::to_owned);
    let metadata = toml.get("metadata");
    let family = ["family", "bench_family"]
        .iter()
        .find_map(|key| {
            metadata
                .and_then(|m| m.get(*key))
                .and_then(toml::Value::as_str)
        })
        .map(str::to_owned);
    let split = id.split_once('/').map(|(first, _)| first.to_owned());
    Ok(TaskRef {
        digest: tree_digest(dir)?,
        id,
        name,
        family,
        split,
    })
}

/// Run the collection file's `generate` command from the repository root.
///
/// # Errors
/// The file is unreadable or names no command, or the command failed.
pub fn generate(repository: &Path, relative: &str) -> Result<(), LoadError> {
    let path = repository.join(relative);
    let text = std::fs::read_to_string(&path).map_err(|e| LoadError::Task {
        path: path.clone(),
        message: e.to_string(),
    })?;
    let file: CollectionFile =
        serde_yaml::from_str(&text).map_err(|e| RecipeError(vec![format!("{relative}: {e}")]))?;
    let Some((program, args)) = file.generate.as_deref().and_then(<[String]>::split_first) else {
        return Err(RecipeError(vec![format!("{relative} names no generate command")]).into());
    };
    let status = std::process::Command::new(program)
        .args(args)
        .current_dir(repository)
        .status()
        .map_err(|e| LoadError::Task {
            path: path.clone(),
            message: format!("{program}: {e}"),
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(LoadError::Task {
            path,
            message: format!("{program} exited with {status}"),
        })
    }
}
