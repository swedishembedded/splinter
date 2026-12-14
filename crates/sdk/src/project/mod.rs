// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! A project: the task repository a researcher works in, what its
//! `splinter.yaml` pins, the runs found under its run roots, and the
//! controllers that carry them out as detached jobs.
//!
//! [`status`] reads every run without writing to it and says what it needs:
//! nothing (`complete`, `running`), a controller restarted (`resumable`), or
//! a person (`changed`, `cancelled`, `attention`). [`recover`] restarts
//! every resumable run's controller once and lists the rest with why.
//! [`detach`] starts one run's controller as a job, [`fork`] and
//! [`replicate`] a new run's that reuses another's products. [`init`] writes
//! an empty project.

mod controller;
mod fork;
mod recover;

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_factory::run::{
    self, LeaseStatus, ReadFrom, StageStatus, CANCEL_FILE, LOCK_FILE, RUN_MANIFEST,
};
use splinter_store::factory::runstate::DB_FILE;

pub use controller::{
    controlled_run, controller_jobs, detach, ControllerCommand, ControllerJob, Detached,
};
pub use fork::{fork, replicate, replicated, ForkedRun};
pub use recover::{recover, Recovery, Restart};
pub use splinter_orchestrator::project::{
    problems, Project, ProjectError, ProjectField, PROJECT_FIELDS, PROJECT_FILE, PROJECT_SCHEMA,
    PROJECT_STARTER,
};

use crate::jobs::Jobs;
use crate::{Config, Error};

/// What a run needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Every stage is committed and the run's report written.
    Complete,
    /// A controller holds its live lease, or its controller job is starting
    /// or running.
    Running,
    /// Unfinished, no controller runs it, and its recipe still matches the
    /// repository: restarting its controller is safe and continues it.
    Resumable,
    /// The repository no longer matches the run's lock: it is never resumed,
    /// and a fork carries the change.
    Changed,
    /// A person stopped it (`splinter cancel`, or its controller job was
    /// cancelled); a person continues it.
    Cancelled,
    /// A person must look: its run state cannot be read, a stage failed, its
    /// recipe does not resolve here, or its controller job's fate is unknown
    /// (an external job that is lost, or several that may run it).
    Attention,
}

impl Verdict {
    /// The verdict as it is serialized.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Complete => "complete",
            Verdict::Running => "running",
            Verdict::Resumable => "resumable",
            Verdict::Changed => "changed",
            Verdict::Cancelled => "cancelled",
            Verdict::Attention => "attention",
        }
    }
}

/// One run as a reader sees it, and what it needs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RunSummary {
    /// The run directory (absolute).
    pub run: PathBuf,
    /// What it needs.
    pub verdict: Verdict,
    /// Why, in words.
    pub reason: String,
    /// What a person can do, when the verdict asks for one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    /// Where its state was read from: its database on its controller's
    /// host, its plain files anywhere else; absent when it was not read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_from: Option<ReadFrom>,
    /// Its stages as its run state records them.
    pub stages: Vec<StageStatus>,
    /// Its controller lease, when a controller ever took it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease: Option<LeaseStatus>,
    /// The latest job that runs (or ran) its controller, when one did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job: Option<ControllerJob>,
}

/// A project's runs and what each needs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProjectStatus {
    /// The project directory.
    pub project: PathBuf,
    /// Its project file, when it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<PathBuf>,
    /// The state root its job records are read from.
    pub state: PathBuf,
    /// Every run found under its run roots, by path.
    pub runs: Vec<RunSummary>,
}

/// The project as a reader sees it whole: its settings as its file resolved
/// them, and every run under its run roots with what it needs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProjectSnapshot {
    /// What the project file pins, every path resolved.
    pub project: Project,
    /// The state root its job records are read from.
    pub state: PathBuf,
    /// Every run found under its run roots, by path, each with the latest
    /// job that runs its controller.
    pub runs: Vec<RunSummary>,
}

/// [`status`] with the project's settings beside the runs.
///
/// # Errors
/// As [`status`].
pub fn snapshot(
    config: &Config,
    jobs: &Jobs<'_>,
    project: &Project,
) -> Result<ProjectSnapshot, Error> {
    let ProjectStatus { state, runs, .. } = status(config, jobs, project)?;
    Ok(ProjectSnapshot {
        project: project.clone(),
        state,
        runs,
    })
}

pub use splinter_factory::templates::InitError;

/// Writes an empty project into `dir` (created when missing) and returns the
/// files written: its [`PROJECT_FILE`], the task collection `tasks/` holds
/// (`collections/tasks.yaml`) and the environment its tasks run in
/// (`environments/default.yaml` and its Dockerfile), with the empty
/// `capabilities/` and `tasks/` directories. Bare `splinter` opens the
/// workbench there.
///
/// # Errors
/// A file it writes is already there (then nothing is written), or a file
/// cannot be written.
pub fn init(dir: &Path) -> Result<Vec<PathBuf>, InitError> {
    splinter_factory::templates::init_empty(dir)
}

/// Whether `dir` is a task repository: it holds a project file or a
/// `recipes/` directory.
#[must_use]
pub fn is_task_repository(dir: &Path) -> bool {
    dir.join(PROJECT_FILE).is_file() || dir.join("recipes").is_dir()
}

/// Every run directory under the project's run roots: a root that is a run
/// itself, and the runs among its subdirectories and theirs (hidden ones
/// passed over); a run's own subdirectories are not searched. A run
/// directory holds the run's lock or its run state.
#[must_use]
pub fn discover(project: &Project) -> Vec<PathBuf> {
    let mut runs = Vec::new();
    for root in &project.runs {
        collect(root, 2, &mut runs);
    }
    runs.sort();
    runs.dedup();
    runs
}

fn collect(dir: &Path, depth: u32, runs: &mut Vec<PathBuf>) {
    if is_run_directory(dir) {
        if let Ok(run) = std::fs::canonicalize(dir) {
            runs.push(run);
        }
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let hidden = entry.file_name().to_string_lossy().starts_with('.');
        if !hidden && entry.file_type().is_ok_and(|t| t.is_dir()) {
            collect(&entry.path(), depth - 1, runs);
        }
    }
}

/// Whether `dir` holds a run: its lock, or its run state.
fn is_run_directory(dir: &Path) -> bool {
    dir.join(LOCK_FILE).is_file() || dir.join(DB_FILE).is_file()
}

/// Every run of `project` and what it needs, read without writing to any
/// run: the run state is opened read-only, a controller job's workers are
/// asked of the operating system, and a run's recipe is resolved again only
/// to compare it with the run's lock.
///
/// # Errors
/// The job records cannot be read.
pub fn status(config: &Config, jobs: &Jobs<'_>, project: &Project) -> Result<ProjectStatus, Error> {
    let controllers = controller_jobs(jobs)?;
    let now = splinter_core::clock::unix_now();
    let runs = discover(project)
        .into_iter()
        .map(|run| {
            let mine: Vec<&ControllerJob> = controllers
                .iter()
                .filter(|(of, _)| *of == run)
                .map(|(_, job)| job)
                .collect();
            summarize(config, &run, &mine, now)
        })
        .collect();
    Ok(ProjectStatus {
        project: project.dir.clone(),
        file: project.file.clone(),
        state: config.state_root.path().to_path_buf(),
        runs,
    })
}

/// What the run in `run` needs, with `jobs` the controller jobs that name it.
fn summarize(config: &Config, run: &Path, jobs: &[&ControllerJob], now: u64) -> RunSummary {
    let latest = jobs
        .iter()
        .max_by(|a, b| a.record.updated_at.cmp(&b.record.updated_at))
        .map(|job| (*job).clone());
    let summary = |verdict, reason: String, action: Option<String>| RunSummary {
        run: run.to_path_buf(),
        verdict,
        reason,
        action,
        read_from: None,
        stages: Vec::new(),
        lease: None,
        job: latest.clone(),
    };
    if !run.join(LOCK_FILE).is_file() {
        return summary(
            Verdict::Attention,
            format!("it holds run state but no {LOCK_FILE}"),
            Some("restore the lock from a copy of the run, or remove the directory".into()),
        );
    }
    let (source, stages, lease) = match run::read_run(run, &config.jobs.owner, now) {
        Ok(read) => (read.source, read.stages, read.lease),
        Err(e) => {
            return summary(
                Verdict::Attention,
                format!("its run state cannot be read: {e}"),
                Some("check the disk and the run's state/ directory".into()),
            )
        }
    };
    let (verdict, reason, action) = judge(config, run, jobs, &stages, lease.as_ref());
    RunSummary {
        read_from: Some(source),
        stages,
        lease,
        ..summary(verdict, reason, action)
    }
}

/// The verdict on a run whose run state was read: `stages` and `lease`.
fn judge(
    config: &Config,
    run: &Path,
    jobs: &[&ControllerJob],
    stages: &[StageStatus],
    lease: Option<&LeaseStatus>,
) -> (Verdict, String, Option<String>) {
    let shown = run.display();
    if run.join(RUN_MANIFEST).is_file() {
        return (Verdict::Complete, "every stage is committed".into(), None);
    }
    if let Some(lease) = lease.filter(|lease| lease.live) {
        return (
            Verdict::Running,
            format!("controller {} holds its lease", lease.owner),
            None,
        );
    }
    let live: Vec<&&ControllerJob> = jobs.iter().filter(|job| job.live).collect();
    match live.as_slice() {
        [] => {}
        [job] => {
            return (
                Verdict::Running,
                format!(
                    "its controller job {} is {}",
                    job.record.spec.as_str(),
                    job.record.state.as_str()
                ),
                None,
            )
        }
        several => {
            let ids: Vec<&str> = several.iter().map(|job| job.record.spec.as_str()).collect();
            return (
                Verdict::Attention,
                format!(
                    "{} controller jobs may run it: {}",
                    ids.len(),
                    ids.join(", ")
                ),
                Some("cancel all but one with `splinter jobs cancel ID`".into()),
            );
        }
    }
    let changes = crate::factory::resolve_run(config, run)
        .map_err(|e| e.to_string())
        .and_then(|resolved| run::lock_changes(run, &resolved).map_err(|e| e.to_string()));
    match changes {
        Err(why) => {
            return (
                Verdict::Attention,
                format!("its recipe does not resolve here: {why}"),
                Some(format!(
                    "fix what the error names, then `splinter resume --detach {shown}`"
                )),
            )
        }
        Ok(changes) if !changes.is_empty() => {
            return (
                Verdict::Changed,
                format!(
                    "the repository changed since it started: {}",
                    changes.join("; ")
                ),
                Some(format!(
                    "start the change as a fork: `splinter fork {shown} --recipe RECIPE --out NEW`"
                )),
            )
        }
        Ok(_) => {}
    }
    let latest = jobs
        .iter()
        .max_by(|a, b| a.record.updated_at.cmp(&b.record.updated_at));
    let job_cancelled =
        latest.is_some_and(|job| job.record.state == splinter_core::job::JobState::Cancelled);
    if run.join(CANCEL_FILE).exists() || job_cancelled {
        return (
            Verdict::Cancelled,
            "it was stopped on request".into(),
            Some(format!("`splinter resume --detach {shown}` continues it")),
        );
    }
    if let Some(failed) = stages.iter().find(|stage| stage.state == "failed") {
        return (
            Verdict::Attention,
            format!(
                "stage {} failed: {}",
                failed.key,
                failed.error.as_deref().unwrap_or("no error was recorded")
            ),
            Some(format!(
                "fix the cause, then `splinter resume --detach {shown}`"
            )),
        );
    }
    if let Some(job) = latest.filter(|job| {
        job.record.state == splinter_core::job::JobState::Lost && job.record.launcher != "local"
    }) {
        let id = job.record.spec.as_str();
        return (
            Verdict::Attention,
            format!(
                "its controller job {id} on {} is lost: whether it still runs is unknown",
                job.record.launcher
            ),
            Some(format!(
                "ask the scheduler; once it is gone, `splinter jobs cancel {id}` and `splinter resume --detach {shown}`"
            )),
        );
    }
    (
        Verdict::Resumable,
        "unfinished, and no controller runs it".into(),
        Some("`splinter project recover --apply` restarts its controller".into()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_project_is_a_task_repository_whose_file_pins_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let written = init(dir.path()).unwrap();
        assert!(written.contains(&dir.path().join(PROJECT_FILE)));
        assert!(is_task_repository(dir.path()));
        let project = Project::load(dir.path()).unwrap();
        assert_eq!(project.runs, [dir.path().to_path_buf()]);
        assert_eq!((project.state, project.bindings), (None, None));
        assert!(matches!(init(dir.path()), Err(InitError::Exists { .. })));
    }
}
