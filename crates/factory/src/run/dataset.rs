// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements faithful fine-tuning datasets built from
// verified agent trials, with every exclusion accounted for, for its
// clients. If your team needs expertise in agent training data, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The dataset stage: committed rollout trials projected into training
//! records, with nothing removed silently.
//!
//! **Admission** (`verified-success`): a trial is a candidate when it was
//! counted and passed at full credit with no veto. Every other trial is
//! excluded as `not_a_success:<status>`; a security violation never
//! becomes a demonstration whatever its score.
//!
//! **Projection** (`native-sft`, or `portable-sft` for an agent whose model
//! calls were not recorded, rebuilt from its ATIF trajectory by
//! [`splinter_data::portable_record`]): an admitted trial's own recorded model
//! calls become one record ([`splinter_data::native_record`]): the
//! conversation exactly as the agent's model was sent it, its system prompt
//! and tools included, every action of the agent supervised. A trial whose
//! calls cannot be read, or do not match its trajectory, is excluded with
//! the exact reason; so is one whose record is longer than `max_block`
//! tokens of the target when a bound is set (counted by the trainer).
//!
//! **Source**: every record's `metadata.trial` names the pass that holds its
//! trial, the slot, the agent and model, whether a person guided it, what
//! the target was produced with that the record leaves out (`withheld`: a
//! hint, a fork's guidance; privileged context is never supervised
//! silently), and, for an imported trial, the Harbor job and trial it came
//! from: the records of one dataset are told apart by it.
//!
//! **Validation**: whole groups (tasks, or task families) are held out, so
//! no task is in both files; the groups held out are drawn by the dataset's
//! seed.
//!
//! The product holds `train.jsonl` and `validation.jsonl`
//! (`generic-messages-v2`), `accepted.jsonl` and `excluded.jsonl` (one line
//! per trial), `supervision.jsonl` (each record's trial, split and
//! supervised messages), `dataset.json` (the [`DatasetProduct`]) and
//! `report.md`.

mod answers;
mod composition;
mod control;
pub(crate) mod plan;
mod provenance;
mod records;
mod report;
pub(crate) mod screen;
mod selection;
pub(crate) mod sft;
mod supervision;
pub(crate) mod trial_record;
pub(crate) mod views;

pub(crate) use crate::holdout::held_out;

use serde::{Deserialize, Serialize};
use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::factory::identity::StageIdentity;
use splinter_data::{Record, RecordBody};
use splinter_store::factory::products::Staging;

pub use composition::{measure, Composition, RecordMeasure, COMPOSITION_FILE};
pub(crate) use provenance::RunPlan;
pub(crate) use records::{
    reason_name, write_records, write_rows, RecordFiles, TRAIN_FILE, VALIDATION_FILE,
};
use sft::Admitted;
pub(crate) use views::supervised;

use super::{stage_error, Factory, RunError};
use crate::ops::{
    Continued, Control, MinStrength, Prefer, PreferenceOptions, ProjectParams, RewardOptions,
    Sessions, Supervise, ValidationSplit,
};
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;

/// The projections the stage implements.
pub const PROJECTIONS: &[&str] = &["native-sft", "portable-sft"];
/// The admission rules the stage implements.
pub const ADMISSIONS: &[&str] = &["verified-success"];
/// The agent's ATIF trajectory in a trial directory.
pub const TRAJECTORY: &str = "agent/trajectory.json";

/// The projections each objective is made by: an `sft` dataset by one of
/// `dataset.project`'s SFT projections, every other objective by its own
/// view, named after it.
#[must_use]
pub fn projections_of(objective: &str) -> Vec<String> {
    if objective == "sft" {
        PROJECTIONS.iter().map(|p| (*p).to_owned()).collect()
    } else {
        vec![objective.to_owned()]
    }
}

/// The projection `objective` is made by under `projection` (its own when
/// `None`).
///
/// # Errors
/// The objective is unknown, or the projection is not one it is made by,
/// with why.
pub fn compatible(objective: &str, projection: Option<&str>) -> Result<String, String> {
    if !crate::ops::OBJECTIVES.contains(&objective) {
        return Err(format!(
            "objective {objective} is not one of {:?}",
            crate::ops::OBJECTIVES
        ));
    }
    let made_by = projections_of(objective);
    match projection {
        None => Ok(made_by[0].clone()),
        Some(p) if made_by.iter().any(|m| m == p) => Ok(p.to_owned()),
        Some(p) => Err(format!(
            "a {objective} dataset is made by {}, not {p}: {}",
            made_by.join(" or "),
            if objective == "sft" {
                "an sft record is a trial's own conversation".to_owned()
            } else {
                format!("{p} writes another objective's records, which a {objective} trainer cannot read")
            }
        )),
    }
}

/// One trial the dataset admitted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Accepted {
    /// The rollout pass.
    pub pass: String,
    /// The slot.
    pub slot: String,
    /// The task.
    pub task: String,
    /// The agent and model.
    pub agent: String,
    /// The model, when bound.
    pub model: Option<String>,
    /// The supervised actions.
    pub actions: usize,
    /// The split it went to.
    pub split: String,
    /// A person typed into the session.
    pub guided: bool,
}

/// One trial the dataset excluded, with the exact reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Excluded {
    /// The rollout pass.
    pub pass: String,
    /// The slot.
    pub slot: String,
    /// The task.
    pub task: String,
    /// The reason code.
    pub reason: String,
    /// What exactly, for a person.
    pub detail: String,
}

/// A `dataset.project` stage with its target resolved and its sources named.
pub(crate) struct Dataset {
    pub(crate) name: String,
    pub(crate) sources: Vec<String>,
    /// `answer.collect` products, projected by a view's objective.
    pub(crate) answers: Vec<String>,
    /// The `tasks.pin` stage whose tasks alone are admitted, when bound.
    pub(crate) tasks: Option<String>,
    pub(crate) objective: String,
    pub(crate) admission: String,
    pub(crate) projection: String,
    pub(crate) preference: Option<PreferenceOptions>,
    pub(crate) reward: Option<RewardOptions>,
    pub(crate) target: ModelRef,
    pub(crate) max_block: Option<u64>,
    pub(crate) thinking: bool,
    pub(crate) validation: Option<ValidationSplit>,
    pub(crate) supervise: Supervise,
    /// The most trials kept per task, and which.
    pub(crate) per_task: Option<(usize, Prefer)>,
    pub(crate) control: Option<Control>,
    /// How a policy-gradient dataset writes a session.
    pub(crate) sessions: Sessions,
    /// The weakest verdict of answers a record rests on.
    pub(crate) min_strength: MinStrength,
    /// An empty projection is an empty product, not a failure.
    pub(crate) allow_empty: bool,
    /// How a continued attempt is written.
    pub(crate) continued: Continued,
    /// The attempt stages that ran each continued task's later steps alone.
    pub(crate) solved_alone: Vec<String>,
    /// The review file it reads, with its pinned digest.
    pub(crate) reviews: Option<(String, Digest)>,
    /// The annotation file it reads, with its pinned digest.
    pub(crate) annotations: Option<(String, Digest)>,
    /// The evidence classes it admits.
    pub(crate) admit: Vec<crate::refine::EvidenceClass>,
    pub(crate) seed: u64,
}

fn section(factory: &Factory<'_>, stage: &PlannedStage) -> Result<Dataset, RunError> {
    let params: ProjectParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let target = factory
        .resolved
        .model(&params.target)
        .cloned()
        .ok_or_else(|| {
            stage_error(
                &stage.key,
                format!("model role {} is not bound", params.target),
            )
        })?;
    Ok(Dataset {
        name: stage.key.clone(),
        sources: stage
            .sources("attempts")
            .into_iter()
            .map(str::to_owned)
            .collect(),
        tasks: stage.source("tasks").map(str::to_owned),
        answers: stage
            .sources("answers")
            .into_iter()
            .map(str::to_owned)
            .collect(),
        objective: params.objective,
        admission: params.admission,
        projection: params.projection,
        preference: params.preference,
        reward: params.reward,
        target,
        max_block: params.max_block,
        thinking: params.thinking,
        validation: params.validation,
        supervise: params.supervise,
        sessions: params.sessions,
        per_task: params
            .per_task
            .map(|limit| (limit, params.prefer.unwrap_or_default())),
        control: params.control,
        min_strength: params.min_strength,
        allow_empty: params.allow_empty,
        continued: params.continued,
        solved_alone: stage
            .sources("solved_alone")
            .into_iter()
            .map(str::to_owned)
            .collect(),
        reviews: params
            .reviews
            .map(|p| factory.pinned(&stage.key, &p).map(|d| (p, d)))
            .transpose()?,
        annotations: params
            .annotations
            .map(|p| factory.pinned(&stage.key, &p).map(|d| (p, d)))
            .transpose()?,
        admit: params
            .admit
            .unwrap_or_else(|| crate::refine::EvidenceClass::DEFAULT_ADMITTED.to_vec()),
        seed: params.seed,
    })
}

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(plan::check),
    describe: Some(plan::describe),
    identity,
    produce,
    records_revisions: false,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let dataset = section(factory, stage)?;
    let sft = dataset.objective == "sft";
    if sft {
        compatible(&dataset.objective, Some(&dataset.projection))
            .map_err(|why| stage_error(&stage.key, why))?;
    }
    if sft && !ADMISSIONS.contains(&dataset.admission.as_str()) {
        return Err(stage_error(
            &stage.key,
            format!(
                "admission {} is not one of {ADMISSIONS:?}",
                dataset.admission
            ),
        ));
    }
    if dataset.max_block.is_some() && factory.services.trainer.is_none() {
        return Err(stage_error(
            &stage.key,
            "max_block needs the trainer to count the target's tokens",
        ));
    }
    let mut inputs = Vec::new();
    // An unbound `tasks` adds no input, so the identity is the one it had
    // before the input existed.
    for source in dataset
        .sources
        .iter()
        .chain(&dataset.answers)
        .chain(&dataset.tasks)
        .chain(&dataset.solved_alone)
    {
        inputs.push((source.clone(), factory.product(source)?.1.digest()));
    }
    let trainer = factory
        .services
        .trainer
        .filter(|_| dataset.max_block.is_some())
        .map(|t| t.identity());
    let parameters = json!({
        "objective": dataset.objective, "admission": dataset.admission, "projection": dataset.projection,
        "target": dataset.target, "max_block": dataset.max_block, "validation": dataset.validation,
        "policy_role": "first-request", "thinking": dataset.thinking,
    });
    let mut parameters = parameters;
    if let Some(options) = &dataset.reward {
        parameters["reward"] = json!(options);
    }
    if let Some(options) = &dataset.preference {
        parameters["preference"] = json!(options);
    }
    // A parameter at its default is left out, so a recipe that does not name
    // it keeps the identity it had before the parameter existed.
    if dataset.supervise != Supervise::All {
        parameters["supervise"] = json!(dataset.supervise);
    }
    if let Some((limit, prefer)) = dataset.per_task {
        parameters["per_task"] = json!(limit);
        parameters["prefer"] = json!(prefer);
    }
    if let Some(control) = dataset.control {
        parameters["control"] = json!(control);
    }
    if dataset.sessions != Sessions::PerCall {
        parameters["sessions"] = json!(dataset.sessions);
    }
    if dataset.min_strength != MinStrength::Formal {
        parameters["min_strength"] = json!(dataset.min_strength);
    }
    if dataset.allow_empty {
        parameters["allow_empty"] = json!(true);
    }
    if dataset.continued != Continued::Context {
        parameters["continued"] = json!(dataset.continued);
    }
    if let Some((_, digest)) = &dataset.reviews {
        parameters["reviews"] = json!(digest);
    }
    if let Some((_, digest)) = &dataset.annotations {
        parameters["annotations"] = json!(digest);
    }
    if dataset.admit != crate::refine::EvidenceClass::DEFAULT_ADMITTED {
        parameters["admit"] = json!(dataset.admit);
    }
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &dataset.name,
        parameters,
        inputs,
        trainer.as_deref().unwrap_or_default(),
        Some(dataset.seed),
    ))
}

/// The group `task` is held out with: itself, or its family (from whichever
/// pinned collection holds it) when the split is by family.
fn group_of(factory: &Factory<'_>, dataset: &Dataset, task: &str) -> String {
    match dataset.validation.as_ref().map(|v| v.group_by.as_str()) {
        Some("task_family") => factory
            .resolved
            .collections
            .values()
            .find_map(|c| c.collection.task(task))
            .and_then(|t| t.family.clone())
            .unwrap_or_else(|| task.to_owned()),
        _ => task.to_owned(),
    }
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let dataset = section(factory, stage)?;
    if dataset.objective != "sft" || !dataset.answers.is_empty() {
        return views::produce(factory, stage, staging, &dataset);
    }
    sft::produce(factory, staging, &dataset)
}

/// Takes the reasoning out of every turn of `records`, and says how many
/// turns held some. A target trained for no-think mode is never shown a
/// turn's reasoning: its prompt opens no thinking block, and a supervised
/// turn holding one would teach it to emit reasoning it is never asked for
/// (and its chat template renders such a turn as no prompt can lead to).
pub(crate) fn remove_reasoning<'a>(records: impl Iterator<Item = &'a mut Record>) -> u64 {
    let mut removed = 0;
    for record in records {
        if let RecordBody::Chat { messages, .. } = &mut record.body {
            for message in messages.iter_mut() {
                if message.reasoning_content.take().is_some() {
                    removed += 1;
                }
            }
        }
    }
    removed
}
