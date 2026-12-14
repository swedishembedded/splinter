// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Grading and curating the trajectories a project's runs recorded: what
//! `splinter curation` and the workbench's Curation view call. The formats
//! and the operations are the learning factory's
//! ([`splinter_factory::curation`], [`splinter_factory::curate`]); this
//! module adds what needs this machine: a batch or a calibration resolved
//! with its connections and carried out in this process on its models.
//!
//! - Grades apart from verification: [`grade_by_code`], [`grade_by_person`],
//!   [`grades`], [`disagreements`]; a grading policy with model criteria is
//!   graded by [`run_batch`] (`BatchKind::Grade`).
//! - Curation examples: [`record_example`], [`examples`].
//! - Proposals: [`run_batch`] (`BatchKind::Propose`), one factory item per
//!   trajectory, stored as each completes and resumed without asking twice.
//! - Progress: [`batch_progress`] reads where each batch run stands from its
//!   run state alone, without writing.
//! - Calibration: [`calibrate`], on a labelled collection disjoint by trace
//!   from the policy's examples.
//! - The review queue: [`queue`], [`decide`] (accept, reject or change a
//!   proposal, written through the review and annotation files),
//!   [`accept_routine`].
//! - A specialised decision model: [`decision_dataset`] projects reviewed
//!   examples into chat records a `dataset.import` and `model.train` recipe
//!   trains through brain; [`compare_decision_models`] holds a candidate's
//!   calibration to the policy's criteria. [`start_decision_training`]
//!   generates and starts that recipe (no recipe written by hand) and
//!   [`release_decision_model`] serves the trained adapter as the policy's
//!   decision role, calibrates it, compares it with the current decision
//!   model and releases it only when it meets every criterion; a batch that
//!   names no model asks the released one ([`decision_model_of`]).
//!
//! Every function takes the project (the working directory of a
//! [`Config`]); every record is appended under its `curation/`.

use std::path::Path;

use serde::Serialize;

pub use splinter_factory::curate::{
    accept_routine, batch_progress as batch_progress_at, calibrations, check_decision,
    compare_decision_models, curation_policy, decide, decision_dataset, decision_models,
    decision_training, disagreements, examples, grade_by_code, grade_by_person, grades,
    grading_policy, import_batch, import_batches, in_project, item_of, labels, plan_batch,
    plan_decision_training, policy_files, policy_problems, policy_text_problems, preview_batch,
    queue, record_example, released_decision_model, select, BatchKind, BatchPlan, BatchProgress,
    BatchReport, BatchRequest, BatchState, CalibrateRequest, CurateError, DatasetRequest,
    DecisionDataset, DecisionModelOutcome, DecisionModelRelease, DecisionReleaseRequest,
    DecisionTraining, DecisionTrainingRequest, ExampleRequest, FailedItem, ModelComparison,
    PersonGrade, PolicyFile, PolicyKind, Queue, QueueEntry, Verdict, DECISION_MODELS_DIR,
    DECISION_RUNS_DIR, DEFAULT_CONCURRENCY, DEFAULT_VALIDATION_SHARE, MAX_BATCHES, MAX_FAILURES,
};
pub use splinter_factory::curation::calibration::{
    CalibrationRecord, Label, Measured, CALIBRATION_SCHEMA,
};
pub use splinter_factory::curation::examples::{CurationExample, ExampleSource, EXAMPLE_SCHEMA};
pub use splinter_factory::curation::grading::{
    By, Criterion, CriterionKind, Disagreement, Grade, Grader, GradingPolicy, Measure, PolicyRef,
    Scale, Score, GRADE_SCHEMA, GRADING_POLICY_SCHEMA,
};
pub use splinter_factory::curation::item::{CurationItem, GradeSummary, Measures, ITEM_SCHEMA};
pub use splinter_factory::curation::policy::{
    policy_path, Admission, CalibrationCriteria, CurationPolicy, GradingRequirement, ReviewRule,
    CURATION_POLICY_SCHEMA,
};
pub use splinter_factory::curation::proposal::{
    decision_schema, AdmissionDecision, Admit, DecisionReply, MessageDecision, Proposal,
    PROPOSAL_SCHEMA,
};
pub use splinter_factory::curation::queue::{CurationDecision, Group, DECISION_SCHEMA};
pub use splinter_factory::curation::{
    CALIBRATIONS_FILE, DECISIONS_FILE, DECISION_MODELS_FILE, EXAMPLES_FILE, GRADES_FILE,
    POLICIES_DIR, PROPOSALS_FILE,
};

use splinter_factory::external_input::BoundInputs;
use splinter_factory::resolve::Resolved;

use crate::authoring::{Launch, Started};
use crate::{Config, Error};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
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
/// As [`splinter_factory::curate::run_batch`]: the batch cannot be planned
/// or resolved, or its run stopped (what it committed is stored; the same
/// request continues it).
pub fn run_batch(config: &Config, request: &BatchRequest) -> Result<BatchReport, Error> {
    splinter_factory::curate::run_batch(
        &config.working_dir,
        request,
        resolver(config),
        executor(config),
    )
    .map_err(refused)
}

/// Calibrates a curation policy's decision model on the labelled
/// collection `request` names, in the project of `config`.
///
/// # Errors
/// As [`splinter_factory::curate::calibrate`].
pub fn calibrate(config: &Config, request: &CalibrateRequest) -> Result<CalibrationRecord, Error> {
    splinter_factory::curate::calibrate(
        &config.working_dir,
        request,
        resolver(config),
        executor(config),
    )
    .map_err(refused)
}

/// The model reference a batch of the curation policy `policy` asks:
/// `given` when named, else the decision model the policy was last
/// released with.
///
/// # Errors
/// None is named and the policy has released none, or the policy cannot be
/// read.
pub fn decision_model_of(
    config: &Config,
    policy: &str,
    given: Option<String>,
) -> Result<String, Error> {
    if let Some(model) = given {
        return Ok(model);
    }
    released_decision_model(&config.working_dir, policy)
        .map_err(refused)?
        .map(|r| r.model)
        .ok_or_else(|| {
            refused(format!(
                "policy {policy} has released no decision model: name the model with --model"
            ))
        })
}

/// A decision model's training planned: where it goes, the recipe that
/// makes it, and what brain checked of its settings.
#[derive(Clone, Debug, Serialize)]
pub struct PlannedDecisionTraining {
    /// Its directory, run and recipe.
    pub plan: DecisionTraining,
    /// What brain checked of the training settings; the run itself is
    /// checked by brain once its records are written, before it starts.
    pub brain: Vec<String>,
}

/// Plans the decision model `request` asks for in the project of `config`:
/// its directory, run and generated recipe, its training settings held to
/// brain's published contract; nothing is written.
///
/// # Errors
/// As [`plan_decision_training`]; brain cannot be reached or refuses a
/// setting.
pub fn plan_decision_model(
    config: &Config,
    request: &DecisionTrainingRequest,
) -> Result<PlannedDecisionTraining, Error> {
    let plan = plan_decision_training(&config.working_dir, request).map_err(refused)?;
    let brain = crate::training_form::brain_check(config, &request.form)?;
    Ok(PlannedDecisionTraining { plan, brain })
}

/// A decision model's training started.
#[derive(Debug, Serialize)]
pub struct StartedDecisionTraining {
    /// The records its run trains on.
    pub dataset: DecisionDataset,
    /// brain's answer to its run checked over those records.
    pub validation: crate::training_form::TrainCheck,
    /// Its run.
    pub started: Started,
}

/// Trains the decision model `planned` (planned for `request`) in the
/// project of `config` without a recipe written by hand: its records
/// projected from the policy's examples and the generated recipe
/// (`dataset.import`, then `model.train`) started as `launch` says.
///
/// # Errors
/// As [`splinter_factory::curate::write_decision_dataset`]; the recipe does
/// not resolve; the run cannot be started.
pub fn start_decision_training(
    config: &Config,
    request: &DecisionTrainingRequest,
    planned: &PlannedDecisionTraining,
    launch: Launch<'_>,
) -> Result<StartedDecisionTraining, Error> {
    let project = config.working_dir.as_path();
    let plan = &planned.plan;
    let dataset = splinter_factory::curate::write_decision_dataset(project, plan, request)
        .map_err(refused)?;
    // brain checks the run as it will be sent, over the records just written,
    // before anything is started.
    let records = project.join(&dataset.dir);
    let validation = crate::training_form::validate_records(
        config,
        &request.form,
        &crate::training_form::Records {
            train: &records.join("train.jsonl"),
            validation: &records.join("validation.jsonl"),
            objective: "sft",
            thinking: false,
        },
    )?;
    let resolved =
        crate::factory::resolve_text(config, project, &plan.recipe, &BoundInputs::default())
            .map_err(refused)?;
    let started = crate::authoring::start_run(config, &resolved, &project.join(&plan.run), launch)?;
    Ok(StartedDecisionTraining {
        dataset,
        validation,
        started,
    })
}

/// Releases the decision model `request` names in the project of `config`
/// once its training run finished: served from its adapter as the
/// policy's decision role, calibrated on the labelled collection in this
/// process, compared with the current decision model, released only when
/// it meets every criterion.
///
/// # Errors
/// As [`splinter_factory::curate::release_decision_model`].
pub fn release_decision_model(
    config: &Config,
    request: &DecisionReleaseRequest,
) -> Result<DecisionModelOutcome, Error> {
    splinter_factory::curate::release_decision_model(
        &config.working_dir,
        request,
        resolver(config),
        executor(config),
    )
    .map_err(refused)
}

/// Starts the batch `request` asks of the project of `config` as `launch`
/// says: planned (its inputs written), and its run resolved and started,
/// detached or in this process. What a detached batch commits is stored by
/// [`import_batches`] (the workbench's Curation view does so as it reads),
/// or by the same request run again.
///
/// # Errors
/// The batch cannot be planned or resolved; nothing is left to ask; the
/// run cannot be started.
pub fn start_batch(
    config: &Config,
    request: &BatchRequest,
    launch: Launch<'_>,
) -> Result<(BatchPlan, Started), Error> {
    let project = config.working_dir.as_path();
    let plan = plan_batch(project, request).map_err(refused)?;
    if plan.pending.is_empty() {
        return Err(refused(format!(
            "every selected trajectory was decided before under the same policy and examples ({})",
            plan.decided.len()
        )));
    }
    let resolved =
        crate::factory::resolve_text(config, project, &plan.recipe, &BoundInputs::default())
            .map_err(refused)?;
    let started = crate::authoring::start_run(config, &resolved, &plan.run, launch)?;
    Ok((plan, started))
}

/// Where each batch run of the project in `project` stands (items done,
/// failed with why, a batch nobody holds any more as stalled), the newest
/// first and bounded, read by a reader on the host `host` as a run is read
/// and without writing.
#[must_use]
pub fn batch_progress(project: &Path, host: &str) -> Vec<BatchProgress> {
    batch_progress_at(project, host, splinter_core::clock::unix_now())
}
