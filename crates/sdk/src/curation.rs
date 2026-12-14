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
//! - Calibration: [`calibrate`], on a labelled collection disjoint by trace
//!   from the policy's examples.
//! - The review queue: [`queue`], [`decide`] (accept, reject or change a
//!   proposal, written through the review and annotation files),
//!   [`accept_routine`].
//! - A specialised decision model: [`decision_dataset`] projects reviewed
//!   examples into chat records a `dataset.import` and `model.train` recipe
//!   trains through brain; [`compare_decision_models`] holds a candidate's
//!   calibration to the policy's criteria.
//!
//! Every function takes the project (the working directory of a
//! [`Config`]); every record is appended under its `curation/`.

use std::path::Path;

pub use splinter_factory::curate::{
    accept_routine, compare_decision_models, curation_policy, decide, decision_dataset,
    disagreements, examples, grade_by_code, grade_by_person, grades, grading_policy, import_batch,
    in_project, item_of, labels, plan_batch, policy_problems, queue, record_example, select,
    BatchKind, BatchPlan, BatchReport, BatchRequest, CalibrateRequest, CurateError, DatasetRequest,
    DecisionDataset, ExampleRequest, ModelComparison, PersonGrade, Queue, QueueEntry, Verdict,
    DEFAULT_CONCURRENCY, DEFAULT_VALIDATION_SHARE,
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
    CALIBRATIONS_FILE, DECISIONS_FILE, EXAMPLES_FILE, GRADES_FILE, POLICIES_DIR, PROPOSALS_FILE,
};

use splinter_factory::external_input::BoundInputs;
use splinter_factory::resolve::Resolved;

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
