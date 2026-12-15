// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements candidate evaluations and release decisions
// generated from what a capability states, with no pipeline written by hand,
// for its clients. If your team needs expertise in evaluating and releasing
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A candidate evaluated on its capability's collections, and promoted by
//! the capability's requirements when asked, with no recipe written by
//! hand: the recipe is generated from the capability
//! ([`splinter_factory::capability::evaluate`]) over the candidate's run's
//! own, its plans written into the project (named by their content, so a
//! plan a run pinned never changes), and the run forked with it as a
//! detached job, reusing everything it computed. The new run keeps the
//! generated recipe as its `recipe.yaml`. What `splinter capability
//! evaluate` and the workbench's Models and Capabilities views call.

use std::path::PathBuf;

use serde::Serialize;
use splinter_factory::capability::evaluate::{
    generate, write_plans, EvaluationRequest as Generate, EvaluationSettings,
};
use splinter_factory::plan::PlannedStage;
use splinter_factory::resolve::Resolved;
use splinter_factory::run::RECIPE_FILE;

pub use splinter_core::factory::trial::RunBudget;
pub use splinter_factory::capability::evaluate::{
    AddedEvaluation, GeneratedPlan, ALPHA, EVALUATIONS_DIR, PROMOTION_STAGE,
};
pub use splinter_factory::ops::Purpose;

use crate::jobs::Jobs;
use crate::project::{ControllerCommand, ForkedRun};
use crate::{Config, Error};

/// The agent every arm runs when a request names none.
pub const DEFAULT_AGENT: &str = "sven";

/// Attempts per task and arm when a request names none.
pub const DEFAULT_ATTEMPTS: u32 = 1;

/// An evaluation of a candidate, as a command line or the workbench asks
/// for it.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationRequest {
    /// The capability, by name (`capabilities/NAME.yaml`).
    pub capability: String,
    /// The candidate: `RUN#STAGE`, its run relative to the project and the
    /// training stage that made it.
    pub candidate: String,
    /// The agent every arm runs; [`DEFAULT_AGENT`] when not given.
    pub agent: Option<String>,
    /// The environment file every arm runs in, relative to the project;
    /// [`crate::authoring::DEFAULT_ENVIRONMENT`] when not given.
    pub environment: Option<String>,
    /// Attempts per task and arm.
    pub attempts: u32,
    /// The seed every plan's attempts draw from; drawn when not given.
    pub seed: Option<u64>,
    /// The per-trial budget of every arm.
    pub budget: Option<RunBudget>,
    /// Examine the sealed final collection too, through its protected plan.
    pub final_collection: bool,
    /// Promote it by the capability's requirements: `None` does not; an
    /// empty list requires every purpose evaluated; otherwise the purposes
    /// required (the retention limit is judged whatever they are).
    pub promote: Option<Vec<Purpose>>,
    /// The new run's directory, relative to the project; `RUN-evaluated`
    /// beside the candidate's run when not given.
    pub out: Option<PathBuf>,
}

/// What an evaluation will do, before anything runs.
#[derive(Clone, Debug, Serialize)]
pub struct EvaluationPlan {
    /// The capability.
    pub capability: String,
    /// The candidate's training stage.
    pub candidate: String,
    /// The run it forks.
    pub from: PathBuf,
    /// The new run.
    pub run: PathBuf,
    /// Where the new run keeps the generated recipe once it starts.
    pub recipe_file: PathBuf,
    /// The base model's role: every evaluation's baseline.
    pub baseline: String,
    /// The seed every plan's attempts draw from.
    pub seed: u64,
    /// Whether the seed was drawn (passing it again repeats the plans).
    pub seed_drawn: bool,
    /// The generated plans, written into the project.
    pub plans: Vec<GeneratedPlan>,
    /// The evaluation stages it adds.
    pub evaluations: Vec<AddedEvaluation>,
    /// The promotion stage it adds, when one was asked for.
    pub promotion: Option<String>,
    /// The generated recipe.
    pub recipe: String,
    /// Its stages and the work each does (the forked run's reused ones
    /// among them).
    pub stages: Vec<PlannedStage>,
}

/// A planned evaluation: what [`plan_evaluation`] shows and
/// [`start_evaluation`] starts.
#[derive(Debug)]
pub struct PlannedEvaluation {
    /// What it will do.
    pub plan: EvaluationPlan,
    resolved: Resolved,
}

/// The evaluation `request` asks for in the project of `config`: its recipe
/// generated from the capability over the candidate's run's, its plans
/// written into the project and the recipe resolved; nothing runs.
///
/// # Errors
/// The candidate is not `RUN#STAGE` of a run with such a training stage,
/// the capability is unknown or invalid, it measures no purpose a promotion
/// requires, a plan cannot be written, or the recipe does not resolve (an
/// environment refused, a model no connection reaches).
pub fn plan_evaluation(
    config: &Config,
    request: &EvaluationRequest,
) -> Result<PlannedEvaluation, Error> {
    let project = config.working_dir.as_path();
    let (run, stage) = super::stage_reference(&request.candidate).ok_or_else(|| {
        Error::Refused(format!(
            "{} is not RUN#STAGE: the candidate's run and the training stage that made it",
            request.candidate
        ))
    })?;
    if request.attempts == 0 {
        return Err(Error::Refused(
            "an evaluation makes at least one attempt per task and arm".into(),
        ));
    }
    let from = project.join(run);
    let started = splinter_factory::run::started_with(&from)
        .map_err(|e| Error::Refused(format!("{run}: {e}")))?;
    let capability = super::show(project, &request.capability)?;
    let (seed, seed_drawn) = match request.seed {
        Some(seed) => (seed, false),
        None => (splinter_model::seed::draw().value(), true),
    };
    let generated = generate(&Generate {
        capability: &capability,
        recipe: &started.recipe,
        candidate: stage,
        settings: EvaluationSettings {
            agent: request
                .agent
                .clone()
                .unwrap_or_else(|| DEFAULT_AGENT.to_owned()),
            environment: request
                .environment
                .clone()
                .unwrap_or_else(|| crate::authoring::DEFAULT_ENVIRONMENT.to_owned()),
            attempts: request.attempts,
            seed,
            budget: request.budget,
        },
        final_collection: request.final_collection,
        promote: request.promote.clone(),
    })
    .map_err(|e| Error::Refused(format!("{}: {e}", request.candidate)))?;
    write_plans(&started.repository, &generated.plans).map_err(Error::Refused)?;
    let resolved = crate::factory::resolve_text(
        config,
        &started.repository,
        &generated.recipe,
        &started.bound,
    )
    .map_err(|e| Error::Refused(e.to_string()))?;
    let out = match &request.out {
        Some(out) => project.join(out),
        None => crate::training_form::sibling(&from, "evaluated"),
    };
    Ok(PlannedEvaluation {
        plan: EvaluationPlan {
            capability: capability.name,
            candidate: stage.to_owned(),
            recipe_file: out.join(RECIPE_FILE),
            from,
            run: out,
            baseline: generated.baseline,
            seed,
            seed_drawn,
            plans: generated.plans,
            evaluations: generated.evaluations,
            promotion: generated.promotion,
            recipe: generated.recipe,
            stages: resolved.plan.stages.clone(),
        },
        resolved,
    })
}

/// Forks the candidate's run into the new run `planned` names, as a
/// detached job of `controller`: everything the run computed is reused, the
/// evaluations run, and the promotion decides when one was asked for.
///
/// # Errors
/// As [`crate::project::fork`].
pub fn start_evaluation(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    planned: &PlannedEvaluation,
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
