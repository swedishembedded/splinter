// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Counterfactuals of the trajectories a project's runs recorded: what
//! `splinter trajectories branch|transform|correct|counterfactuals|compare|
//! choose|propose|proposals|accept|batch` and the workbench's message editor
//! call. The formats and the operations are the learning factory's
//! ([`splinter_factory::refine::counterfactual`],
//! [`splinter_factory::trajectories`]); this module adds what needs this
//! machine: a counterfactual's run started as a detached job, and a batch
//! resolved with this machine's connections and carried out.
//!
//! - [`derive`] makes a counterfactual of a trial (a branch, a corrected or
//!   replaced action, removed actions or instructions, an alternative, an
//!   injected fault, a shortened solution, a generated correction); the
//!   trial is not changed. [`start`] makes one and starts its run (the
//!   replay that restores the environment before the branch point and
//!   continues through sven, verified by the task's verifier) as a detached
//!   job; [`crate::trajectories::replay`] runs one in this process.
//! - [`counterfactuals`], [`compare`] and [`choose`]: a trial's
//!   counterfactuals with their runs and evidence, one set beside its source,
//!   and which side trains.
//! - [`run_batch`] and [`start_batch`]: a model's proposals, or a
//!   transformation that names no message, over a selection of
//!   trajectories, one factory item each, resumed without doing one twice;
//!   [`proposals`] and [`accept`] read them back and make a counterfactual
//!   of an accepted one; [`batch_progress`] reads where each batch run
//!   stands.

use std::path::{Path, PathBuf};

use serde::Serialize;

pub use splinter_factory::batch_progress::BatchProgress as BatchProgressOf;
pub use splinter_factory::counterfactual_ops::{ApplyParams, Made, ProposeParams, APPLY, PROPOSE};
pub use splinter_factory::refine::counterfactual::{continued, Counterfactual, DEFAULT_FAILURE};
pub use splinter_factory::refine::{Arity, Transformation, TransformationKind};
pub use splinter_factory::trajectories::{
    accept, check_derive, choose, compare, counterfactual, counterfactuals, derive, import_batch,
    import_batches, plan_batch, preview_batch, proposals, AcceptRequest, BatchMode, BatchPlan,
    BatchReport, BatchRequest, Choice, Comparison, CounterfactualRequest, CounterfactualStatus,
    Execution, ProposalStatus, Side, SideMessage, Trains, BATCHES_DIR, BATCH_RUNS_DIR,
    CORRECTIONS_DIR, DEFAULT_CONCURRENCY,
};
pub use splinter_factory::trajectories::{BatchKind, BatchProgress, BatchState, FailedItem};
pub use splinter_factory::transform_proposal::{
    Proposed, TransformationProposal, PROPOSALS_FILE, PROPOSAL_SCHEMA,
};

use splinter_factory::external_input::BoundInputs;
use splinter_factory::resolve::Resolved;
use splinter_factory::trajectories::{Committed, ReplayRequest};

use crate::authoring::{Launch, Started};
use crate::jobs::{JobSubmission, Jobs};
use crate::project::ControllerCommand;
use crate::{Config, Error};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// How a counterfactual's run is carried out.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RunSettings {
    /// The run's directory; beside the source run, named for the
    /// counterfactual, when `None`.
    pub out: Option<PathBuf>,
    /// The model role that continues; the source stage's own when `None`.
    pub model: Option<String>,
    /// The model role that writes a generated correction's guidance.
    pub teacher: Option<String>,
    /// The run's seed.
    pub seed: u64,
}

/// A counterfactual made and its run started.
#[derive(Debug, Serialize)]
pub struct StartedRun {
    /// The counterfactual.
    pub committed: Committed,
    /// Its run's directory.
    pub out: PathBuf,
    /// The job carrying the run out.
    pub job: JobSubmission,
}

/// A run directory beside the run `source` of `project`, named for the
/// counterfactual `derived`, that is not there yet.
#[must_use]
pub fn run_dir_for(
    project: &Path,
    source: &str,
    derived: &splinter_core::digest::Digest,
) -> PathBuf {
    let source = splinter_factory::refine::replay::run_dir(project, source);
    let name = source
        .file_name()
        .map_or_else(|| "run".into(), |n| n.to_string_lossy().into_owned());
    let base = format!("{name}-cf-{}", &derived.hex()[..8]);
    let parent = source.parent().unwrap_or(&source).to_path_buf();
    (1..)
        .map(|n| match n {
            1 => parent.join(&base),
            n => parent.join(format!("{base}-{n}")),
        })
        .find(|dir| !dir.exists())
        .unwrap_or_else(|| parent.join(base))
}

/// The replay that runs `committed` under `settings`, asked by `author`.
#[must_use]
pub fn run_request(
    config: &Config,
    committed: &Committed,
    settings: &RunSettings,
    author: &str,
) -> ReplayRequest {
    ReplayRequest {
        derived: committed.id.clone(),
        out: settings.out.clone().unwrap_or_else(|| {
            run_dir_for(
                &config.working_dir,
                &committed.derived.source.run,
                &committed.id,
            )
        }),
        model: settings.model.clone(),
        seed: settings.seed,
        author: author.to_owned(),
        teacher: settings.teacher.clone(),
    }
}

/// Makes the counterfactual `request` asks of the project of `config` and
/// starts its run as a detached job of `controller`
/// ([`crate::trajectories::start_replay`]): the run goes on when the caller
/// ends, and its verdict is recorded as a `replay` event when it does.
///
/// # Errors
/// The counterfactual cannot be made ([`derive`]); its run is refused (a
/// generated correction names no teacher, ...) or cannot be submitted. A
/// counterfactual made whose run is refused stays made, and is run later.
pub fn start(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    request: &CounterfactualRequest,
    settings: &RunSettings,
) -> Result<StartedRun, Error> {
    let committed = derive(&config.working_dir, request).map_err(refused)?;
    let replay = run_request(config, &committed, settings, &request.author);
    let job = crate::trajectories::start_replay(config, jobs, controller, &replay)?;
    Ok(StartedRun {
        out: replay.out,
        committed,
        job,
    })
}

/// The recipe `text` of the project resolved with this machine's
/// connections.
fn resolver(config: &Config) -> impl Fn(&Path, &str) -> Result<Resolved, String> + '_ {
    move |repository, text| {
        crate::factory::resolve_text(config, repository, text, &BoundInputs::default())
            .map_err(|e| e.to_string())
    }
}

/// A batch's run carried out in this process on this machine's models.
fn executor(config: &Config) -> impl Fn(&Resolved, &Path) -> Result<(), String> + '_ {
    move |resolved, dir| match crate::factory::carry_out(config, resolved, dir) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) => Err(e.to_string()),
        Err(e) => Err(e.to_string()),
    }
}

/// Runs the batch `request` over the project of `config` (its working
/// directory): planned, resolved with this machine's connections, carried
/// out in this process, every committed item stored.
///
/// # Errors
/// As [`splinter_factory::trajectories::run_batch`]: the batch cannot be
/// planned or resolved, or its run stopped (what it committed is stored;
/// the same request continues it).
pub fn run_batch(config: &Config, request: &BatchRequest) -> Result<BatchReport, Error> {
    splinter_factory::trajectories::run_batch(
        &config.working_dir,
        request,
        resolver(config),
        executor(config),
    )
    .map_err(refused)
}

/// Starts the batch `request` asks of the project of `config` as `launch`
/// says: planned (its items written) and its run started. What a detached
/// batch commits is stored by [`import_batches`] (the next batch planned,
/// or the workbench as it reads), or by the same request run again.
///
/// # Errors
/// The batch cannot be planned or resolved; nothing is left to do; the run
/// cannot be started.
pub fn start_batch(
    config: &Config,
    request: &BatchRequest,
    launch: Launch<'_>,
) -> Result<(BatchPlan, Started), Error> {
    let project = config.working_dir.as_path();
    let plan = plan_batch(project, request).map_err(refused)?;
    if plan.pending.is_empty() {
        return Err(refused(format!(
            "every selected trajectory was done before ({}){}",
            plan.done.len(),
            if plan.refused.is_empty() {
                String::new()
            } else {
                format!(", {} refused", plan.refused.len())
            }
        )));
    }
    let resolved =
        crate::factory::resolve_text(config, project, &plan.recipe, &BoundInputs::default())
            .map_err(refused)?;
    let started = crate::authoring::start_run(config, &resolved, &plan.run, launch)?;
    Ok((plan, started))
}

/// Where each counterfactual batch run of `project` stands (items done,
/// failed with why, a batch nobody holds any more as stalled), the newest
/// first and bounded, read by a reader on the host `host` as a run is read
/// and without writing.
#[must_use]
pub fn batch_progress(project: &Path, host: &str) -> Vec<BatchProgress> {
    splinter_factory::trajectories::batch_progress(project, host, splinter_core::clock::unix_now())
}
