// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runs over hand-picked tasks that need
// no pipeline written for them, for its clients. If your team needs
// expertise in running and recording agent attempts at scale, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Running chosen tasks of a project without writing a recipe: the recipe is
//! generated ([`splinter_factory::task_run`]), planned and shown, kept by the
//! run as its `recipe.yaml`, and carried out like any recipe, as a detached
//! job or in this process.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_factory::external_input::BoundInputs;
use splinter_factory::plan::PlannedStage;
use splinter_factory::resolve::Resolved;
use splinter_factory::run::{RunManifest, RECIPE_FILE};
use splinter_factory::task_run::{agent_choice, TaskRun};

pub use splinter_factory::task_run::PROFILES_DIR;

use super::{locate, run_dir, DEFAULT_ENVIRONMENT};
use crate::jobs::Jobs;
use crate::project::{ControllerCommand, Detached};
use crate::{Config, Error};

/// Attempts per task when a request names none.
pub const DEFAULT_ATTEMPTS: u32 = 1;

/// A run of chosen tasks, as a form or a command line asks for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunRequest {
    /// The tasks, by reference (`ID` or `COLLECTION:ID`), all of one
    /// collection.
    pub tasks: Vec<String>,
    /// The model the agent is given: its role and its reference
    /// (`brain:Qwen/Qwen3-4B`); none for an agent that brings its own.
    pub model: Option<(String, String)>,
    /// The agent: a profile of the project (`profiles/NAME.yaml`, as a
    /// recipe's `agents:` section states one), or an agent the execution
    /// worker runs by name (`sven`, `claude-code`).
    pub agent: String,
    /// The environment file the attempts run in, relative to the project;
    /// [`DEFAULT_ENVIRONMENT`] when not given.
    pub environment: Option<String>,
    /// Attempts per task.
    pub attempts: u32,
    /// The seed the attempts are drawn by; drawn when not given.
    pub seed: Option<u64>,
    /// The run directory; `runs/tasks-HEX` (named by the recipe) when not
    /// given.
    pub out: Option<PathBuf>,
}

/// What a run of chosen tasks will do, before anything runs.
#[derive(Clone, Debug, Serialize)]
pub struct RunPlan {
    /// The run directory.
    pub run: PathBuf,
    /// Where the run keeps its recipe once it starts.
    pub recipe_file: PathBuf,
    /// The collection file the tasks are of.
    pub collection: String,
    /// The tasks' ids.
    pub tasks: Vec<String>,
    /// The seed the attempts are drawn by.
    pub seed: u64,
    /// Whether the seed was drawn (passing it again reproduces the run).
    pub seed_drawn: bool,
    /// The generated recipe.
    pub recipe: String,
    /// Its stages and the work each does.
    pub stages: Vec<PlannedStage>,
}

/// A planned run: what [`plan_tasks_run`] shows, and what
/// [`start_tasks_run`] carries out.
#[derive(Debug)]
pub struct PlannedRun {
    /// What it will do.
    pub plan: RunPlan,
    resolved: Resolved,
}

/// How a started run went.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "started", rename_all = "snake_case")]
pub enum Started {
    /// Its controller runs as a detached job.
    Detached(Detached),
    /// It was carried out in this process to its end.
    Finished {
        /// The run directory.
        run: PathBuf,
        /// What it made.
        manifest: RunManifest,
    },
    /// It was carried out in this process and stopped; what is committed
    /// stays, and `splinter resume RUN` continues it.
    Stopped {
        /// The run directory.
        run: PathBuf,
        /// Why.
        why: String,
    },
}

/// The run `request` asks for in the project of `config` (its working
/// directory), generated, resolved and planned; nothing runs and nothing is
/// written.
///
/// # Errors
/// No task is named, a reference names no task, the tasks are of more than
/// one collection, a profile cannot be read, or the recipe does not resolve
/// (a model no connection reaches, an environment that is refused).
pub fn plan_tasks_run(config: &Config, request: &RunRequest) -> Result<PlannedRun, Error> {
    let project = config.working_dir.as_path();
    if request.tasks.is_empty() {
        return Err(Error::Refused("name at least one task to run".into()));
    }
    if request.attempts == 0 {
        return Err(Error::Refused(
            "a run makes at least one attempt per task".into(),
        ));
    }
    let mut collection: Option<String> = None;
    let mut tasks = Vec::new();
    for reference in &request.tasks {
        let (file, id) = locate(project, reference)?;
        if let Some(other) = collection.as_ref().filter(|c| **c != file) {
            return Err(Error::Refused(format!(
                "{reference} is a task of {file}, the others of {other}: one run attempts the \
                 tasks of one collection"
            )));
        }
        collection = Some(file);
        if !tasks.contains(&id) {
            tasks.push(id);
        }
    }
    let collection = collection.unwrap_or_default();
    let (seed, seed_drawn) = match request.seed {
        Some(seed) => (seed, false),
        None => (splinter_model::seed::draw().value(), true),
    };
    let run = TaskRun {
        collection: collection.clone(),
        tasks: tasks.clone(),
        model: request.model.clone(),
        agent: agent_choice(project, &request.agent).map_err(Error::Refused)?,
        environment: request
            .environment
            .clone()
            .unwrap_or_else(|| DEFAULT_ENVIRONMENT.to_owned()),
        attempts: request.attempts,
        seed,
    };
    let recipe = run.recipe();
    let resolved = crate::factory::resolve_text(config, project, &recipe, &BoundInputs::default())
        .map_err(|e| Error::Refused(e.to_string()))?;
    let dir = match &request.out {
        Some(out) => project.join(out),
        None => run_dir(project, "tasks", &recipe),
    };
    Ok(PlannedRun {
        plan: RunPlan {
            recipe_file: dir.join(RECIPE_FILE),
            run: dir,
            collection,
            tasks,
            seed,
            seed_drawn,
            stages: resolved.plan.stages.clone(),
            recipe,
        },
        resolved,
    })
}

/// Where a started run's controller runs.
pub enum Launch<'a> {
    /// As a detached job of `controller`, recorded in `jobs`, returning once
    /// it is launched.
    Detached {
        /// The state root's jobs.
        jobs: &'a Jobs<'a>,
        /// How this program starts a controller.
        controller: &'a ControllerCommand,
    },
    /// In this process, to the run's end.
    InProcess,
}

/// Starts `planned` as `launch` says. The run keeps the generated recipe as
/// its `recipe.yaml`.
///
/// # Errors
/// The run is refused (another recipe's run in the directory, a live
/// controller), or its job cannot be submitted.
pub fn start_tasks_run(
    config: &Config,
    planned: &PlannedRun,
    launch: Launch<'_>,
) -> Result<Started, Error> {
    start(config, &planned.resolved, &planned.plan.run, launch)
}

/// Starts the generated recipe `resolved` in the run directory `run` as
/// `launch` says.
pub(crate) fn start(
    config: &Config,
    resolved: &Resolved,
    run: &Path,
    launch: Launch<'_>,
) -> Result<Started, Error> {
    let run = run.to_path_buf();
    if let Launch::Detached { jobs, controller } = launch {
        let detached = crate::project::detach(config, jobs, controller, resolved, &run, None)?;
        return Ok(Started::Detached(detached));
    }
    Ok(match crate::factory::carry_out(config, resolved, &run)? {
        Ok(manifest) => Started::Finished { run, manifest },
        Err(e) => Started::Stopped {
            run,
            why: e.to_string(),
        },
    })
}
