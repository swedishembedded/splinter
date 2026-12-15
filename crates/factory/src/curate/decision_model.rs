// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements specialised decision models trained on a
// person's reviews and released only on measured decision quality, for its
// clients. If your team needs expertise in curating training data at scale,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! A curation policy's decision model trained, served, calibrated, compared
//! and released without a recipe written by hand.
//!
//! [`plan_decision_training`] names a decision model by what it is made
//! from (the policy, its examples, the base and the training settings) and
//! generates the recipe that makes it: a `dataset.import` of the records
//! [`decision_dataset`](super::decision_dataset) projects, and the
//! `model.train` stage a training form adds
//! ([`TrainingForm::forked_recipe`]). [`write_decision_dataset`] writes the
//! records the recipe reads; the caller runs it (detached, as any run).
//!
//! [`release_decision_model`] takes the trained candidate from that run and
//! keeps it as a champion record under the model's directory, so the
//! existing champion reference (`champion:DIR#model`) serves its base and
//! adapter as the policy's decision role. The candidate is calibrated on
//! the labelled collection, compared with the current decision model
//! ([`compare_decision_models`](super::compare_decision_models)) and
//! released as the policy's decision model
//! (`splinter.curation-decision-model/v1`, appended to
//! `curation/decision-models.jsonl`) only when it meets every criterion on
//! trajectories it was not trained on.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::json;
use splinter_core::digest::{digest_of, Digest};

use super::calibrate::{calibrate, CalibrateRequest};
use super::dataset::{compare_decision_models, decision_dataset, DatasetRequest, DATASET_MANIFEST};
use super::{curation_policy, CurateError, DecisionDataset, ModelComparison};
use crate::champion::{ChampionRecord, ADAPTER_FILE, RELEASE_FILE};
use crate::curation::calibration::CalibrationRecord;
use crate::curation::examples;
use crate::curation::grading::PolicyRef;
use crate::curation::{file, DECISION_MODELS_FILE, EXAMPLES_FILE};
use crate::recipe::{ModelRef, CHAMPION};
use crate::refine::TrialName;
use crate::resolve::Resolved;
use crate::task_run::{map, value, yaml};
use crate::train_form::{TrainingForm, BASE_ROLE, TRAIN_STAGE};

/// The directory of a project its decision models are kept in, one
/// directory each, named by what the model is made from.
pub const DECISION_MODELS_DIR: &str = "curation/decision-models";
/// The directory of a project its decision models' training runs go in.
pub const DECISION_RUNS_DIR: &str = "runs/curation/decision-models";
/// The stage of a decision model's training run that imports its records.
pub const IMPORT_STAGE: &str = "dataset";
/// The directory, inside a decision model's own, its champion record and
/// adapter are kept in: what `champion:DIR#model` names.
pub const SERVED_STAGE: &str = "model";
/// The file, inside a decision model's directory, saying what it was made
/// from.
pub const TRAINING_FILE: &str = "training.json";
/// The schema of a decision model's training record.
pub const TRAINING_SCHEMA: &str = "splinter.curation-decision-training/v1";
/// The schema of a decision model's champion record.
pub const SERVED_SCHEMA: &str = "splinter.curation-decision-candidate/v1";
/// The schema of a decision model's release.
pub const RELEASE_SCHEMA: &str = "splinter.curation-decision-model/v1";

/// A decision model to train.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionTrainingRequest {
    /// The curation policy, by name or path.
    pub policy: String,
    /// The training settings: the base, the method and the trainer's
    /// settings; its `dataset` and `replay` are the generated recipe's own.
    pub form: TrainingForm,
    /// The share of examples held for validation, in `[0, 1)`.
    pub validation_share: f64,
    /// The seed of the split into training and validation records.
    pub split_seed: u64,
}

/// A decision model's training planned: where it goes and the recipe that
/// makes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionTraining {
    /// Always [`TRAINING_SCHEMA`].
    pub schema: String,
    /// Its identity: the policy, the examples, the base and the settings.
    pub id: Digest,
    /// The policy.
    pub policy: PolicyRef,
    /// Its directory, relative to the project.
    pub dir: PathBuf,
    /// Its training records' directory, relative to the project.
    pub dataset: PathBuf,
    /// Its training run, relative to the project.
    pub run: PathBuf,
    /// The base it trains from (`brain:Qwen/Qwen3-4B`).
    pub base: String,
    /// The recipe the run carries out.
    pub recipe: String,
}

impl DecisionTraining {
    /// The model reference it is served by once trained: the champion
    /// record under its directory.
    #[must_use]
    pub fn reference(&self) -> String {
        format!("{CHAMPION}:{}#{SERVED_STAGE}", self.dir.display())
    }
}

/// Plans the decision model `request` asks for in `project`; nothing is
/// written.
///
/// # Errors
/// The policy or its examples cannot be read; the base is not a model
/// reference; the policy has no example; the share is out of range.
pub fn plan_decision_training(
    project: &Path,
    request: &DecisionTrainingRequest,
) -> Result<DecisionTraining, CurateError> {
    let (policy, _) = curation_policy(project, &request.policy)?;
    let base: ModelRef = request.form.base.parse().map_err(CurateError::one)?;
    if base.is_champion() {
        return Err(CurateError::one(
            "a decision model trains from a base model, not a champion",
        ));
    }
    if !(0.0..1.0).contains(&request.validation_share) {
        return Err(CurateError::one("the validation share is in [0, 1)"));
    }
    let all = examples::read(&file(project, EXAMPLES_FILE))?;
    let chosen: Vec<&Digest> = examples::select(&all, usize::MAX)
        .into_iter()
        .map(|e| &e.id)
        .collect();
    if chosen.is_empty() {
        return Err(CurateError::one(format!(
            "policy {} has no curation example to train on: review trajectories first",
            policy.name
        )));
    }
    let form = &request.form;
    let id = digest_of(&(
        policy.digest(),
        &chosen,
        base.to_string(),
        &form.method,
        (form.rank, form.steps, form.seed),
        format!("{:?}", (form.learning_rate, form.epochs, &form.precision)),
        (form.max_block, form.grad_accum, form.eval_every),
        request.validation_share.to_string(),
        request.split_seed,
    ));
    let short = id.hex()[..16].to_owned();
    let dir = PathBuf::from(DECISION_MODELS_DIR).join(&short);
    let dataset = dir.join(IMPORT_STAGE);
    let recipe = recipe(&base, form, &dataset)?;
    Ok(DecisionTraining {
        schema: TRAINING_SCHEMA.into(),
        policy: policy.reference(),
        run: PathBuf::from(DECISION_RUNS_DIR).join(&short),
        base: base.to_string(),
        id,
        dir,
        dataset,
        recipe,
    })
}

/// The recipe that imports the records at `dataset` and trains `base` on
/// them with `form`'s settings.
fn recipe(base: &ModelRef, form: &TrainingForm, dataset: &Path) -> Result<String, CurateError> {
    let import = map(vec![
        ("id", value(IMPORT_STAGE)),
        ("uses", value(crate::ops::names::IMPORT_DATASET)),
        ("inputs", map(vec![("records", value("$inputs.records"))])),
        ("with", map(vec![("target", value(BASE_ROLE))])),
    ]);
    let imported = yaml(&map(vec![
        ("schema", value("splinter.recipe/v2")),
        ("name", value("decision-model")),
        (
            "inputs",
            map(vec![(
                "records",
                map(vec![
                    ("kind", value("files")),
                    ("path", value(dataset.to_string_lossy())),
                ]),
            )]),
        ),
        ("models", map(vec![(BASE_ROLE, value(base.to_string()))])),
        ("stages", serde_yaml::Value::Sequence(vec![import])),
    ]));
    TrainingForm {
        dataset: IMPORT_STAGE.into(),
        replay: Vec::new(),
        replay_share: None,
        ..form.clone()
    }
    .forked_recipe(&imported)
    .map_err(CurateError::one)
}

/// Writes the training records and the training record of `plan` into the
/// project: the policy's examples projected as
/// [`decision_dataset`](super::decision_dataset) projects them; the dataset.
/// Written once: a plan whose records exist reads them back.
///
/// # Errors
/// As [`decision_dataset`](super::decision_dataset); the training record
/// cannot be written.
pub fn write_decision_dataset(
    project: &Path,
    plan: &DecisionTraining,
    request: &DecisionTrainingRequest,
) -> Result<DecisionDataset, CurateError> {
    let manifest = project.join(&plan.dataset).join(DATASET_MANIFEST);
    let made = if manifest.is_file() {
        read_json(&manifest)?
    } else {
        decision_dataset(
            project,
            &DatasetRequest {
                policy: request.policy.clone(),
                out: plan.dataset.clone(),
                validation_share: request.validation_share,
                seed: request.split_seed,
            },
        )?
    };
    write_json(&project.join(&plan.dir).join(TRAINING_FILE), plan)?;
    Ok(made)
}

/// The decision model planned in `dir` (relative to the project).
///
/// # Errors
/// Its training record cannot be read.
pub fn decision_training(project: &Path, dir: &Path) -> Result<DecisionTraining, CurateError> {
    read_json(&project.join(dir).join(TRAINING_FILE))
}

/// A decision model to release.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionReleaseRequest {
    /// The curation policy, by name or path.
    pub policy: String,
    /// The decision model's directory, relative to the project.
    pub model: PathBuf,
    /// The labelled collection it is calibrated on.
    pub labelled: Vec<TrialName>,
    /// The current decision model's reference; the policy's released one
    /// when `None`.
    #[serde(default)]
    pub current: Option<String>,
    /// How many trajectories are asked about at once.
    pub concurrency: usize,
    /// Who releases it.
    pub author: String,
}

/// A decision model released as a policy's decision model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionModelRelease {
    /// Always [`RELEASE_SCHEMA`].
    pub schema: String,
    /// The policy.
    pub policy: PolicyRef,
    /// The reference its role is bound to (`champion:DIR#model`).
    pub model: String,
    /// The base it is served from.
    pub base: String,
    /// The digest of its adapter.
    pub adapter_digest: Option<Digest>,
    /// The run that trained it, relative to the project.
    pub run: PathBuf,
    /// Its training records, relative to the project.
    pub dataset: PathBuf,
    /// The decision model it replaced, when there was one.
    pub replaced: Option<String>,
    /// Who released it.
    pub author: String,
    /// When, in Unix seconds.
    pub at: u64,
}

/// What became of a decision model offered for release.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecisionModelOutcome {
    /// The reference it is served by.
    pub reference: String,
    /// Its calibration on the labelled collection.
    pub calibration: CalibrationRecord,
    /// It beside the current decision model.
    pub comparison: ModelComparison,
    /// Its release, when it met every criterion.
    pub released: Option<DecisionModelRelease>,
}

/// Every decision model released for the curation policy named `policy`,
/// in the order released.
///
/// # Errors
/// The release file holds a line that is not a release.
pub fn decision_models(
    project: &Path,
    policy: &str,
) -> Result<Vec<DecisionModelRelease>, CurateError> {
    let all: Vec<DecisionModelRelease> =
        crate::project_records::read_from(&file(project, DECISION_MODELS_FILE))?;
    Ok(all
        .into_iter()
        .filter(|r| r.policy.name == policy)
        .collect())
}

/// The decision model the curation policy `policy` of `project` was last
/// released with, if any: what its role is bound to when no model is named.
///
/// # Errors
/// The policy or the release file cannot be read.
pub fn released_decision_model(
    project: &Path,
    policy: &str,
) -> Result<Option<DecisionModelRelease>, CurateError> {
    let (policy, _) = curation_policy(project, policy)?;
    Ok(decision_models(project, &policy.name)?.pop())
}

/// Takes the decision model `request.model` names from its finished
/// training run, serves it as the policy's decision role, calibrates it on
/// the labelled collection (`resolve` and `execute` run the batch),
/// compares it with the current decision model, and releases it only when
/// it meets every criterion.
///
/// # Errors
/// Its training record cannot be read; its run committed no candidate (it
/// has not finished, or it halted); the candidate holds no adapter; the
/// calibration or the comparison is refused; a record cannot be written.
pub fn release_decision_model(
    project: &Path,
    request: &DecisionReleaseRequest,
    resolve: impl Fn(&Path, &str) -> Result<Resolved, String>,
    execute: impl Fn(&Resolved, &Path) -> Result<(), String>,
) -> Result<DecisionModelOutcome, CurateError> {
    if request.author.trim().is_empty() {
        return Err(CurateError::one("a release names who made it"));
    }
    let (policy, _) = curation_policy(project, &request.policy)?;
    let training = decision_training(project, &request.model)?;
    if training.policy.name != policy.name {
        return Err(CurateError::one(format!(
            "{} was trained for policy {}, not {}",
            training.dir.display(),
            training.policy.name,
            policy.name
        )));
    }
    let record = serve_candidate(project, &training)?;
    let reference = training.reference();
    let calibration = calibrate(
        project,
        &CalibrateRequest {
            policy: request.policy.clone(),
            labelled: request.labelled.clone(),
            model: reference.clone(),
            concurrency: request.concurrency,
            out: None,
        },
        resolve,
        execute,
    )?;
    let current = match &request.current {
        Some(current) => Some(current.clone()),
        None => decision_models(project, &policy.name)?
            .pop()
            .map(|r| r.model),
    };
    let comparison = compare_decision_models(
        project,
        &request.policy,
        current.as_deref(),
        &reference,
        &training.dataset,
    )?;
    let released = if comparison.release {
        let release = DecisionModelRelease {
            schema: RELEASE_SCHEMA.into(),
            policy: policy.reference(),
            model: reference.clone(),
            base: record.base.to_string(),
            adapter_digest: record.adapter_digest,
            run: training.run.clone(),
            dataset: training.dataset.clone(),
            replaced: current,
            author: request.author.clone(),
            at: crate::curation::now(),
        };
        crate::project_records::append_to(&file(project, DECISION_MODELS_FILE), &release)?;
        Some(release)
    } else {
        None
    };
    Ok(DecisionModelOutcome {
        reference,
        calibration,
        comparison,
        released,
    })
}

/// The candidate `training`'s run committed, kept as a champion record
/// with its adapter under the model's directory; the record. Written once:
/// a record already kept is checked against the candidate.
fn serve_candidate(
    project: &Path,
    training: &DecisionTraining,
) -> Result<ChampionRecord, CurateError> {
    let view = project.join(&training.run).join(TRAIN_STAGE);
    let candidate = crate::run::training::candidate_of(&view).map_err(|_| {
        CurateError::one(format!(
            "{} holds no trained candidate: its training run has not finished (or trained nothing)",
            training.run.display()
        ))
    })?;
    let adapter = crate::run::training::adapter_of(&view, &candidate).ok_or_else(|| {
        CurateError::one(format!(
            "the candidate of {} holds no adapter: a decision model is served as an adapter of its base",
            training.run.display()
        ))
    })?;
    let digest = std::fs::File::open(&adapter)
        .and_then(Digest::sha256_of_reader)
        .map_err(|e| CurateError::one(format!("{}: {e}", adapter.display())))?;
    let base: ModelRef = candidate.base.parse().map_err(CurateError::one)?;
    let record = ChampionRecord {
        base,
        adapter: Some(ADAPTER_FILE.into()),
        adapter_digest: Some(digest),
        candidate: Some(format!("{}#{TRAIN_STAGE}", training.run.display())),
        checkpoint: None,
    };
    let served = project.join(&training.dir).join(SERVED_STAGE);
    let path = served.join(RELEASE_FILE);
    if path.is_file() {
        #[derive(Deserialize)]
        struct Kept {
            champion: ChampionRecord,
        }
        let kept: Kept = read_json(&path)?;
        if kept.champion != record {
            return Err(CurateError::one(format!(
                "{} holds another candidate than its training run committed",
                path.display()
            )));
        }
        return Ok(record);
    }
    let copy = served.join(ADAPTER_FILE);
    if let Some(parent) = copy.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| CurateError::one(format!("{}: {e}", parent.display())))?;
    }
    std::fs::copy(&adapter, &copy)
        .map_err(|e| CurateError::one(format!("{}: {e}", copy.display())))?;
    write_json(
        &path,
        &json!({ "schema": SERVED_SCHEMA, "policy": training.policy, "champion": record }),
    )?;
    Ok(record)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, CurateError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| CurateError::one(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| CurateError::one(format!("{}: {e}", path.display())))
}

/// Writes `value` to `path` whole: to a sibling first, then renamed over it.
fn write_json(path: &Path, value: &impl Serialize) -> Result<(), CurateError> {
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)
        .map_err(|e| CurateError::one(format!("{}: {e}", dir.display())))?;
    let text = serde_json::to_string_pretty(value).map_err(|e| CurateError::one(e.to_string()))?;
    let staging = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&staging, text + "\n")
        .and_then(|()| std::fs::rename(&staging, path))
        .map_err(|e| CurateError::one(format!("{}: {e}", path.display())))
}
