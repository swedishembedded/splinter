// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories that a program embeds and
// a person can interrupt without losing what was committed, for its clients.
// If your team needs expertise in embedding durable model-training pipelines
// in your own software, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Carrying a resolved recipe out: the run directory opened with this
//! machine's execution worker, trainer and models, and run to its end or to
//! an interrupt.

use std::path::Path;

use splinter_factory::backend::{ExecutionBackend, NoWorker};
use splinter_factory::resolve::Resolved;
use splinter_factory::run::{self, Factory, RunError, RunManifest, Services};
use splinter_factory::training::BrainTrainer;
use splinter_orchestrator::config::Config;

use super::{host_variable, trainer, worker, HostModels};
use crate::endpoint::{Bind, Serving};

/// The execution worker (or, on a machine that offers none, a backend that
/// refuses with why, for a recipe that executes no attempts) and the trainer.
fn services(config: &Config) -> (Box<dyn ExecutionBackend>, Option<BrainTrainer>) {
    let backend: Box<dyn ExecutionBackend> = match worker(config) {
        Ok(worker) => Box::new(worker),
        Err(why) => Box::new(NoWorker(why.to_string())),
    };
    (backend, trainer(config))
}

/// Carries out `resolved` in the run directory `dir` with this machine's
/// worker, trainer and models: the run's manifest, or why it stopped. Ctrl-C
/// and SIGTERM (when the process handles them, [`crate::interrupt`]) stop the
/// run as `splinter cancel` does, killing the attempts it runs and dropping
/// the model calls it waits for, instead of exiting and leaving them running.
///
/// # Errors
/// The outer error: the run was not started (the machine offers no trainer
/// to a recipe that trains, the directory is not a run of this recipe). The
/// inner one: the run started and stopped, what is committed stays and the
/// same call continues it.
pub fn carry_out(
    config: &Config,
    resolved: &Resolved,
    dir: &Path,
) -> Result<Result<RunManifest, RunError>, crate::Error> {
    carry_out_served(config, resolved, dir, None, |_| {})
}

/// [`carry_out`], serving the run's read-only status endpoint while its
/// controller runs: at `endpoint` when given (and recorded in the run, so
/// every later controller serves it), else as the run's record asks, if it
/// does ([`crate::endpoint::serve_run`]). `serving` is told where it
/// answers once it does.
///
/// # Errors
/// As [`carry_out`]; and the endpoint may not or cannot be bound.
pub fn carry_out_served(
    config: &Config,
    resolved: &Resolved,
    dir: &Path,
    endpoint: Option<Bind>,
    serving: impl FnOnce(&Serving),
) -> Result<Result<RunManifest, RunError>, crate::Error> {
    let outcome = opened(config, resolved, dir, |factory| {
        // The run directory is prepared now (its lock written), so the
        // endpoint's record and token join a run.
        let plan = Some(resolved.plan.clone());
        let sven = crate::attempts::sven_of(config);
        let served =
            crate::endpoint::serve_run(dir, &config.jobs.owner, plan, endpoint, Some(&sven))?;
        if let Some(at) = served.as_ref().and_then(|s| s.serving()) {
            serving(at);
        }
        let _in_progress = crate::interrupt::InProgress::enter();
        let mut factory = factory.with_cancel(crate::interrupt::interrupted);
        Ok(factory.run())
    })?;
    // A run that asked for its tasks to be proposed proposes them once it
    // finished; again after a crash between its last commit and now.
    if let Ok(Ok(_)) = &outcome {
        splinter_factory::task_proposals::settle(dir)
            .map_err(|e| crate::Error::Refused(e.to_string()))?;
    }
    outcome
}

/// Prepares the run directory `dir` for `resolved` exactly as
/// [`carry_out`] does before its first stage (the recipe, its lock and
/// origin written, or a run already there checked against the repository;
/// the build pinned; the trainer and servers checked; the lease taken and
/// any publish in flight recovered), then gives the lease back without
/// running a stage: what a run started as a detached job is checked with,
/// so a refusal is said here and not in the job's output.
///
/// # Errors
/// As [`carry_out`]'s outer error.
pub fn prepare(config: &Config, resolved: &Resolved, dir: &Path) -> Result<(), crate::Error> {
    opened(config, resolved, dir, |factory| drop(factory))
}

/// `then` given the controller of `dir` for `resolved`, opened with this
/// machine's worker, trainer and models.
fn opened<T>(
    config: &Config,
    resolved: &Resolved,
    dir: &Path,
    then: impl for<'f> FnOnce(Factory<'f>) -> T,
) -> Result<T, crate::Error> {
    let refused = |why: String| crate::Error::Refused(why);
    // Training, evaluating, a served model's own jobs and serving a champion
    // go through brain.
    let needs_trainer = !resolved.champions.is_empty()
        || resolved.plan.stages.iter().any(|s| {
            [
                splinter_factory::ops::names::TRAIN,
                splinter_factory::ops::names::EVALUATION,
                splinter_factory::model_job::MODEL_FIT,
                splinter_factory::model_job::MODEL_ASSESS,
                splinter_factory::vision_ops::VISION_PACK,
                splinter_factory::vision_ops::VISION_SCORE,
                splinter_factory::vision_ops::VISION_MERGE,
            ]
            .contains(&s.operation.as_str())
        });
    let online_stage = resolved
        .plan
        .stages
        .iter()
        .any(|s| s.operation == splinter_factory::run::online::ONLINE);
    // An evaluation whose plan runs in process asks its models through the
    // same rollouts.
    let online = online_stage
        || resolved
            .eval_plans
            .values()
            .any(|(plan, _)| plan.executor == splinter_factory::eval_plan::Executor::InProcess);
    let (backend, brain) = services(config);
    if (needs_trainer || online) && brain.is_none() {
        return Err(refused(
            "the recipe trains or evaluates; give brain with --brain-endpoint (and --brain-artifact-store, --brain-adapter-dir)"
                .into(),
        ));
    }
    // An online stage's rollouts run here, as sven sessions against the
    // version its learner serves; so do an in-process evaluation's.
    let context = online
        .then(|| crate::Context::new(config.clone(), false))
        .transpose()?;
    let rollouts = context
        .as_ref()
        .and_then(|ctx| super::online_rollouts(config, ctx));
    // The servers an online run's watchdog evaluates on, each with the in-process rollouts that reach it.
    let eval_rollouts: Vec<_> = match (&context, &config.brain_eval) {
        (Some(ctx), Some(eval)) if online_stage => eval
            .urls()
            .iter()
            .filter_map(|url| {
                let mut reaching = config.clone();
                reaching.brain = eval.clone().reaching_only(url);
                super::online_rollouts(&reaching, ctx)
            })
            .collect(),
        _ => Vec::new(),
    };
    let evaluation = config
        .brain_eval
        .clone()
        .filter(|_| online_stage)
        .map(|endpoints| run::EvaluationServers {
            endpoints,
            rollouts: eval_rollouts.iter().map(|r| r as _).collect(),
        });
    let host_models = HostModels::of(config);
    let withdrawals = super::withdrawals_of(config).map_err(|e| refused(e.to_string()))?;
    let services = Services {
        withdrawals: Some(&withdrawals),
        backend: backend.as_ref(),
        trainer: brain.as_ref().map(|b| b as _),
        models: Some(&host_models),
        variables: Some(&host_variable),
        online: rollouts.as_ref().map(|r| r as _),
        build: &config.build,
    };
    let owner = run::controller_owner(&config.jobs.owner);
    let mut factory =
        Factory::open(resolved, dir, services, &owner).map_err(|e| refused(e.to_string()))?;
    if let Some(bound) = config.factory.concurrent_stages {
        factory = factory.with_concurrent_stages(bound);
    }
    if let Some(servers) = &evaluation {
        factory = factory.with_evaluation_servers(servers);
    }
    Ok(then(factory))
}
