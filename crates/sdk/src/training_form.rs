// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning runs configured from a form and
// checked against the training service before they start, for their clients.
// If your team needs expertise in operating fine-tuning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A training run configured as a form over `model.train`
//! ([`splinter_factory::train_form`]): a fork of the run whose dataset it
//! trains on, its recipe the run's own with one more training stage, so
//! nothing the run computed is computed again. [`plan_training`] resolves
//! the fork as a run resolves (every setting checked by the trainer's own
//! rules) and holds the settings to the contract brain publishes for its
//! training action (`GET /v1/capabilities`): a param it does not take, or a
//! value outside its range or values, is refused with brain's words.
//! [`start_training`] forks the run as a detached job.
//!
//! What brain checks only when a job is submitted (the base and its
//! architecture's trainer: whether the method trains that architecture, the
//! precision, the memory the run needs) is said in the plan, not guessed:
//! brain's LoRA `train` action takes no `validate_only`, so no request can
//! ask it without queuing a job.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_agent::CancelToken;
use splinter_factory::plan::PlannedStage;
use splinter_factory::resolve::Resolved;
use splinter_factory::run::RECIPE_FILE;

pub use splinter_factory::train_form::{TrainingForm, BASE_ROLE, TRAIN_STAGE};
use splinter_model::served_train::{check_against_brain, TRAIN_MODEL};

use crate::jobs::Jobs;
use crate::project::{ControllerCommand, ForkedRun};
use crate::{Config, Error};

/// A training run as a form or a command line asks for it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingRequest {
    /// The run whose dataset stage it trains on, relative to the project.
    pub run: PathBuf,
    /// The training configuration.
    pub form: TrainingForm,
    /// The new run's directory; `RUN-trained` when not given.
    pub out: Option<PathBuf>,
}

/// What a training run will do, before anything runs.
#[derive(Clone, Debug, Serialize)]
pub struct TrainingPlan {
    /// The run it forks.
    pub from: PathBuf,
    /// The new run.
    pub run: PathBuf,
    /// Where the new run keeps its recipe once it starts.
    pub recipe_file: PathBuf,
    /// The forked recipe.
    pub recipe: String,
    /// The stages it computes (the forked run's reused ones among them).
    pub stages: Vec<PlannedStage>,
    /// The brain action the request goes to.
    pub action: String,
    /// What brain checked, and what it checks only when the job is sent.
    pub brain: Vec<String>,
}

/// A planned training run: what [`plan_training`] shows and
/// [`start_training`] carries out.
#[derive(Debug)]
pub struct PlannedTraining {
    /// What it will do.
    pub plan: TrainingPlan,
    resolved: Resolved,
}

/// The training run `request` asks for in the project of `config`: the
/// fork's recipe resolved, and its settings held to brain's published
/// contract (on the endpoint `config` names, else on a brain started for the
/// check); nothing runs.
///
/// # Errors
/// The run has no recipe or no such dataset stage, the fork does not resolve
/// (a setting the trainer refuses), brain cannot be reached, or brain's
/// contract refuses a setting (every refusal, in brain's words).
pub fn plan_training(config: &Config, request: &TrainingRequest) -> Result<PlannedTraining, Error> {
    let project = config.working_dir.as_path();
    let from = project.join(&request.run);
    let started = splinter_factory::run::started_with(&from)
        .map_err(|e| Error::Refused(format!("{}: {e}", request.run.display())))?;
    let form = &request.form;
    if form.base.trim().is_empty() {
        return Err(Error::Refused(
            "name the base model (brain:Qwen/Qwen3-4B)".into(),
        ));
    }
    let recipe = form
        .forked_recipe(&started.recipe)
        .map_err(Error::Refused)?;
    let resolved =
        crate::factory::resolve_text(config, &started.repository, &recipe, &started.bound)
            .map_err(|e| Error::Refused(e.to_string()))?;
    let brain = brain_check(config, form)?;
    let run = match &request.out {
        Some(out) => project.join(out),
        None => sibling(&from, "trained"),
    };
    Ok(PlannedTraining {
        plan: TrainingPlan {
            recipe_file: run.join(RECIPE_FILE),
            from,
            run,
            stages: resolved.plan.stages.clone(),
            action: form.brain_action().to_owned(),
            brain,
            recipe,
        },
        resolved,
    })
}

/// Holds `form`'s settings to brain's contract for its action: what was
/// checked, in lines.
pub(crate) fn brain_check(config: &Config, form: &TrainingForm) -> Result<Vec<String>, Error> {
    let connection =
        crate::brain_service::start_brain(config, &CancelToken::new()).map_err(|e| {
            Error::Refused(format!("brain cannot be reached to check the request: {e}"))
        })?;
    let action = form.brain_action();
    let problems = check_against_brain(
        connection.endpoints(),
        TRAIN_MODEL,
        action,
        &form.brain_params(),
        &["data"],
    )
    .map_err(|e| Error::Refused(format!("brain's contract cannot be read: {e}")))?;
    if !problems.is_empty() {
        return Err(Error::Refused(problems.join("; ")));
    }
    Ok(vec![
        format!("brain's {TRAIN_MODEL} {action} takes every setting as given"),
        "brain checks the base and its architecture's trainer (the method, the precision, the \
         memory the run needs) when the job is sent: its train action takes no validate_only"
            .to_owned(),
    ])
}

/// A directory beside `run` named `RUN-suffix`, the first of `-2`, `-3`, ...
/// not taken.
fn sibling(run: &Path, suffix: &str) -> PathBuf {
    let name = run
        .file_name()
        .map_or_else(|| "run".to_owned(), |n| n.to_string_lossy().into_owned());
    let parent = run.parent().unwrap_or(run);
    let mut candidate = parent.join(format!("{name}-{suffix}"));
    let mut n = 2;
    while candidate.exists() {
        candidate = parent.join(format!("{name}-{suffix}-{n}"));
        n += 1;
    }
    candidate
}

/// Forks the run `planned` names into its new run, as a detached job of
/// `controller`: everything the run computed is reused and the training
/// runs.
///
/// # Errors
/// As [`crate::project::fork`].
pub fn start_training(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    planned: &PlannedTraining,
) -> Result<ForkedRun, Error> {
    crate::project::fork(
        config,
        jobs,
        controller,
        &planned.resolved,
        &[planned.plan.from.as_path()],
        &planned.plan.run,
    )
}
