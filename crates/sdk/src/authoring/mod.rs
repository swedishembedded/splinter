// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs without writing a pipeline, for its clients. If your team
// needs expertise in authoring tasks for agent training and evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A project's own tasks, written, revised, validated and run without a
//! recipe: what `splinter tasks new|validate|run` and the workbench's Tasks
//! view call.
//!
//! - [`TaskDraft`] is a task as a form or the command line gives it, with
//!   its files named on the host; [`create_task`] writes it as a manifest of
//!   a collection ([`splinter_factory::authoring::create`]), [`revise_task`]
//!   replaces one, and [`record_revision`] records a task changed in its
//!   files. Each records the task's revision (the digest a run's lock pins)
//!   and the collection's new snapshot.
//! - A task is named by a reference ([`locate`]): `ID`, held by exactly one
//!   collection of the project, or `COLLECTION:ID`.
//! - [`validate_tasks`] checks tasks from their files and from attempts of
//!   doing nothing and of their reference solution on the execution worker,
//!   appending each result to the project's records.
//! - [`plan_tasks_run`] generates the recipe of a run of chosen tasks (one
//!   `attempt.collect` over a pin of exactly them) and plans it, running
//!   nothing; [`start_tasks_run`] starts it, as a detached job or in this
//!   process, the run keeping the recipe as its own.
//! - [`proposals`]: tasks imported from Harbor task directories or a
//!   generator stage's product, and variants of a task, proposed, inspected
//!   and admitted to a collection or rejected.

pub mod proposals;
mod run;
mod validate;

use std::path::{Path, PathBuf};

pub(crate) use run::start as start_run;
pub use run::{
    plan_tasks_run, start_tasks_run, Launch, PlannedRun, RunPlan, RunRequest, Started,
    DEFAULT_ATTEMPTS, PROFILES_DIR,
};
pub use splinter_factory::task_validation::{Check, Outcome as CheckOutcome};
pub use validate::{validate_tasks, validations, ValidateRequest, Validated, Validation};

pub use splinter_factory::authoring::{
    collection_files, problems, revisions, snapshot_path, snapshot_tasks, snapshots, Authored,
    AuthoringError, Revision, Snapshot, DEFAULT_COLLECTION,
};
pub use splinter_factory::environment::Tool;
pub use splinter_factory::task_manifest::TaskManifest;
use splinter_factory::task_manifest::{CommandVerifier, Files, Limits, Solution, Verify};

use crate::Error;

/// The environment a draft names none of runs in: an empty project's.
pub const DEFAULT_ENVIRONMENT: &str = "environments/default.yaml";

/// A task as a form or a command line states it: each file by its path in
/// the task (the workspace, or the verifier's directory) and the host file
/// that holds its text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TaskDraft {
    /// What the agent is asked.
    pub instruction: String,
    /// The task's name; its id when not given.
    pub name: Option<String>,
    /// The family it is grouped and split by.
    pub family: Option<String>,
    /// The environment file it runs in, relative to the project;
    /// [`DEFAULT_ENVIRONMENT`] when not given.
    pub environment: Option<String>,
    /// The workspace the agent starts in.
    pub files: Vec<(String, PathBuf)>,
    /// The workspace a solution leaves, compared byte for byte by the files
    /// verifier; give this or [`Self::verify_command`].
    pub expected: Vec<(String, PathBuf)>,
    /// A shell command, run from the verifier's directory after the agent,
    /// that writes the reward (`/logs/verifier/reward.txt`).
    pub verify_command: Option<String>,
    /// Files of the verifier's directory, beside the command.
    pub verify_files: Vec<(String, PathBuf)>,
    /// The host file holding the reference solution, a shell script run in
    /// the workspace.
    pub solution: Option<PathBuf>,
    /// Tools offered at this task beside its environment's.
    pub tools: Vec<Tool>,
    /// The agent's time limit, in seconds.
    pub agent_seconds: Option<u32>,
    /// The verifier's time limit, in seconds.
    pub verifier_seconds: Option<u32>,
}

impl TaskDraft {
    /// The manifest the draft states, each file's text read from the host
    /// (relative paths against `dir`).
    ///
    /// # Errors
    /// A file cannot be read, or is not text.
    pub fn manifest(&self, dir: &Path) -> Result<TaskManifest, Error> {
        let mut manifest = TaskManifest::new(
            self.environment
                .clone()
                .unwrap_or_else(|| DEFAULT_ENVIRONMENT.to_owned()),
            self.instruction.clone(),
        );
        manifest.name.clone_from(&self.name);
        manifest.family.clone_from(&self.family);
        manifest.initial = Files {
            files: texts(dir, &self.files)?,
        };
        if !self.expected.is_empty() {
            manifest.expected = Some(Files {
                files: texts(dir, &self.expected)?,
            });
        }
        if let Some(run) = &self.verify_command {
            manifest.verify = Some(Verify {
                files: None,
                command: Some(CommandVerifier {
                    run: run.clone(),
                    directory: None,
                    files: texts(dir, &self.verify_files)?,
                }),
            });
        } else if !self.verify_files.is_empty() {
            return Err(Error::Refused(
                "verifier files go with a verify command".into(),
            ));
        }
        if let Some(file) = &self.solution {
            manifest.solution = Some(Solution {
                script: text(dir, file)?,
            });
        }
        manifest.tools.clone_from(&self.tools);
        let defaults = Limits::default();
        manifest.limits = Limits {
            agent_seconds: self.agent_seconds.unwrap_or(defaults.agent_seconds),
            verifier_seconds: self.verifier_seconds.unwrap_or(defaults.verifier_seconds),
        };
        Ok(manifest)
    }
}

/// The manifest a task specification file states (`splinter.task/v1`, the
/// format a collection reads a task written as one file in).
///
/// # Errors
/// The file cannot be read or is not such a manifest.
pub fn read_spec(file: &Path) -> Result<TaskManifest, Error> {
    let text = std::fs::read_to_string(file)
        .map_err(|e| Error::Refused(format!("{}: {e}", file.display())))?;
    splinter_factory::task_manifest::parse(&text)
        .map_err(|e| Error::Refused(format!("{}: {e}", file.display())))
}

/// Writes `manifest` as the new task `id` of `collection` (a collection
/// file relative to `project`; [`DEFAULT_COLLECTION`] when not given).
///
/// # Errors
/// As [`splinter_factory::authoring::create`]: it never writes over a task.
pub fn create_task(
    project: &Path,
    collection: Option<&str>,
    id: &str,
    manifest: &TaskManifest,
) -> Result<Authored, Error> {
    splinter_factory::authoring::create(
        project,
        collection.unwrap_or(DEFAULT_COLLECTION),
        id,
        manifest,
    )
    .map_err(refused)
}

/// Replaces the manifest of the task `reference` names with `manifest`,
/// recording the new revision with the one it replaced.
///
/// # Errors
/// As [`locate`] and [`splinter_factory::authoring::revise`].
pub fn revise_task(
    project: &Path,
    reference: &str,
    manifest: &TaskManifest,
) -> Result<Authored, Error> {
    let (collection, id) = locate(project, reference)?;
    splinter_factory::authoring::revise(project, &collection, &id, manifest).map_err(refused)
}

/// Records the task `reference` names as it is now, against its last
/// recorded revision; `None` when it is that revision already.
///
/// # Errors
/// As [`locate`] and [`splinter_factory::authoring::record_revision`].
pub fn record_revision(project: &Path, reference: &str) -> Result<Option<Revision>, Error> {
    let (collection, id) = locate(project, reference)?;
    splinter_factory::authoring::record_revision(project, &collection, &id).map_err(refused)
}

/// The collection file and the id a task reference names: `ID`, held by
/// exactly one collection of the project, or `COLLECTION:ID`.
///
/// # Errors
/// No collection, or more than one, holds it.
pub fn locate(project: &Path, reference: &str) -> Result<(String, String), Error> {
    splinter_factory::authoring::locate(project, reference).map_err(refused)
}

pub(crate) fn refused(e: AuthoringError) -> Error {
    Error::Refused(e.to_string())
}

/// The directory of the project a recipe generated here runs in when no
/// other is named: `runs/KIND-HEX`, named by the recipe's digest, so the
/// same recipe continues its own run and any other gets another.
#[must_use]
pub fn run_dir(project: &Path, kind: &str, recipe: &str) -> PathBuf {
    let digest = splinter_core::digest::Digest::of(recipe.as_bytes());
    project
        .join("runs")
        .join(format!("{kind}-{}", &digest.hex()[..12]))
}

fn texts(
    dir: &Path,
    files: &[(String, PathBuf)],
) -> Result<std::collections::BTreeMap<String, String>, Error> {
    files
        .iter()
        .map(|(name, file)| Ok((name.clone(), text(dir, file)?)))
        .collect()
}

fn text(dir: &Path, file: &Path) -> Result<String, Error> {
    let path = dir.join(file);
    let bytes =
        std::fs::read(&path).map_err(|e| Error::Refused(format!("{}: {e}", path.display())))?;
    String::from_utf8(bytes).map_err(|_| {
        Error::Refused(format!(
            "{} is not text; a task written as one file holds text files",
            path.display()
        ))
    })
}
