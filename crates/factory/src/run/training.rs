// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning pipelines whose interrupted
// runs resume and whose finished candidates are served automatically, for
// its clients. If your team needs expertise in model training
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A training stage: one variant trained on the dataset product, then
//! served once so it counts only when the trainer's server loads it.
//!
//! The stage identity is the dataset product, the base, the method, the
//! parameters, the seed and the trainer: a changed rank is a new candidate,
//! and the dataset and rollouts it was built from are reused. The trainer
//! is asked under a resume key derived from the identity, so a run cut short
//! continues where its last checkpoint left it.
//!
//! The product holds the trained files, `candidate.json` (the
//! [`ModelCandidate`]), `report.json` (the trainer's report) and, when the
//! trainer kept them, the progress frames it received (`progress.jsonl`,
//! appended to in the working directory across restarts).

mod plan;

use serde_json::json;
use splinter_core::factory::execution::FileRef;
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{CandidateKind, ModelCandidate, CANDIDATE_SCHEMA};
use splinter_store::factory::products::Staging;

use super::transmission::{permit_trainer_terms, permit_training};
use super::withdrawn::permit_unwithdrawn;
use super::{io, stage_error, write_json, Factory, RunError};
use crate::budget::{Draws, EpochBudget};
use crate::floor_op::{floor_for, write_halt};
use crate::ops::TrainParams;
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::training::{sha256, TrainRequest, TrainedModel, Trainer};
use crate::view::{dataset_of, records_in};

/// The candidate's description in a training product.
pub const CANDIDATE_FILE: &str = "candidate.json";

/// Where in a training product a full candidate's checkpoint is kept.
pub const CHECKPOINT_DIR: &str = "checkpoint";

/// Where the trained file `file` of `model` is committed in the product: a
/// checkpoint's files under [`CHECKPOINT_DIR`] at their place in it, every
/// other file at the product's top by its name.
fn committed_path(model: &TrainedModel, file: &std::path::Path) -> Option<String> {
    if let TrainedModel::Checkpoint { dir, .. } = model {
        if let Ok(relative) = file.strip_prefix(dir) {
            let parts: Vec<String> = relative
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            return (!parts.is_empty()).then(|| format!("{CHECKPOINT_DIR}/{}", parts.join("/")));
        }
    }
    file.file_name().and_then(|n| n.to_str()).map(str::to_owned)
}

/// The model a checkpoint installed as `installed_as` is served from: the
/// trainer's model of that name, on the connection of the base it was
/// trained from.
pub(crate) fn installed(base: &ModelRef, installed_as: &str) -> ModelRef {
    ModelRef {
        connection: base.connection.clone(),
        model: installed_as.to_owned(),
    }
}

/// A `model.train` stage with its base resolved.
pub(crate) struct Variant {
    /// The champion whose adapter the candidate continues (`start`).
    pub(crate) start: Option<crate::champion::Champion>,
    /// The adapter of the candidate of the run it continues (the `start`
    /// input).
    pub(crate) continues: Option<std::path::PathBuf>,
    pub(crate) name: String,
    pub(crate) engine: String,
    pub(crate) base: ModelRef,
    pub(crate) method: String,
    pub(crate) params: serde_json::Value,
    pub(crate) seed: u64,
}

pub(crate) fn variant(factory: &Factory<'_>, stage: &PlannedStage) -> Result<Variant, RunError> {
    let params: TrainParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let base = factory
        .resolved
        .model(&params.base)
        .cloned()
        .ok_or_else(|| {
            stage_error(
                &stage.key,
                format!("model role {} is not bound", params.base),
            )
        })?;
    let start = params
        .start
        .as_deref()
        .map(|role| {
            let reference = factory.resolved.model(role).ok_or_else(|| {
                stage_error(&stage.key, format!("model role {role} is not bound"))
            })?;
            let champion = factory
                .champion(&stage.key, reference)?
                .ok_or_else(|| stage_error(&stage.key, format!("start {role} is not a champion")))?;
            if champion.record.base != base {
                return Err(stage_error(
                    &stage.key,
                    format!(
                        "start {role} is served from {}, not from the base {base} the candidate trains on",
                        champion.record.base
                    ),
                ));
            }
            if champion.adapter.is_none() {
                return Err(stage_error(&stage.key, format!("start {role} has no adapter to continue")));
            }
            Ok(champion)
        })
        .transpose()?;
    let continues = stage
        .source("start")
        .map(|key| {
            adapter_for(&factory.view(key), &base)
                .map_err(|why| stage_error(&stage.key, format!("start {key} {why}")))
        })
        .transpose()?;
    Ok(Variant {
        start,
        continues,
        name: stage.key.clone(),
        engine: params.engine,
        base,
        method: params.method,
        params: params.params,
        seed: params.seed,
    })
}

fn trainer<'a>(factory: &Factory<'a>, stage: &PlannedStage) -> Result<&'a dyn Trainer, RunError> {
    factory
        .services
        .trainer
        .ok_or_else(|| stage_error(&stage.key, "no trainer is configured"))
}

fn dataset_key(stage: &PlannedStage) -> Result<String, RunError> {
    stage
        .source("dataset")
        .map(str::to_owned)
        .ok_or_else(|| stage_error(&stage.key, "trains on no dataset"))
}

/// The variant's parameters with an epoch budget resolved into steps over
/// the records the stage draws from (the dataset's training split and every
/// replayed one's), and the budget as resolved.
fn budgeted(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    variant: &Variant,
) -> Result<(serde_json::Value, Option<EpochBudget>), RunError> {
    if !crate::budget::in_epochs(&variant.params) {
        return Ok((variant.params.clone(), None));
    }
    let train_file = |key: &str| -> Result<std::path::PathBuf, RunError> {
        let view = factory.view(key);
        Ok(view.join(dataset_of(&view)?.train.path))
    };
    let dataset = records_in(&train_file(&dataset_key(stage)?)?)?;
    let mut replay = 0;
    for replayed in stage.sources("replay") {
        replay += records_in(&train_file(replayed)?)?;
    }
    let replay_share = replay_share_over(
        stage
            .params::<TrainParams>()
            .map_err(|e| stage_error(&stage.key, e))?
            .replay_share,
        replay,
    );
    let draws = Draws {
        dataset,
        replay,
        replay_share,
    };
    let trainer = trainer(factory, stage)?;
    crate::budget::resolve(&variant.params, draws, |params| {
        trainer
            .records_per_step(&variant.method, params)
            .map_err(|e| e.to_string())
    })
    .map_err(|e| stage_error(&stage.key, e))
}

/// The share of draws taken from a replay of `replay_records` records: none
/// when the replay holds no record, since a share of nothing would only
/// repeat the dataset's own records to fill it.
fn replay_share_over(share: Option<f64>, replay_records: u64) -> Option<f64> {
    share.filter(|_| replay_records > 0)
}

/// Write `budget` into the trainer's training record, a JSON object.
fn record_budget(record: &std::path::Path, budget: &EpochBudget) -> Result<(), RunError> {
    let text = std::fs::read_to_string(record).map_err(io(record))?;
    let refused = |message: String| RunError::Io {
        path: record.to_path_buf(),
        message,
    };
    let mut value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| refused(format!("the training record is not JSON: {e}")))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| refused("the training record is not an object".into()))?;
    object.insert("budget".into(), json!(budget));
    write_json(record, &value)
}

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(plan::check),
    describe: Some(plan::describe),
    identity,
    produce,
    records_revisions: true,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let variant = variant(factory, stage)?;
    let key = dataset_key(stage)?;
    let mut inputs = vec![(key.clone(), factory.product(&key)?.1.digest())];
    // The candidate continued is an input like the dataset: trained again, so is this.
    if let Some(continued) = stage.source("start") {
        inputs.push((continued.to_owned(), factory.product(continued)?.1.digest()));
    }
    for replayed in stage.sources("replay") {
        inputs.push((replayed.to_owned(), factory.product(replayed)?.1.digest()));
    }
    let train_params = stage
        .params::<crate::ops::TrainParams>()
        .map_err(|e| stage_error(&stage.key, e))?;
    let share = train_params.replay_share;
    let (params, budget) = budgeted(factory, stage, &variant)?;
    let mut parameters = json!({
        "engine": variant.engine, "base": variant.base, "method": variant.method,
        // As the trainer will train them: a changed default is a new candidate.
        "params": trainer(factory, stage)?.resolve(&variant.method, &params).map_err(|e| stage_error(&stage.key, e))?,
    });
    if let Some(budget) = budget {
        // The same epochs over other records is another budget. A budget in
        // steps keeps the identity it had before epochs could be named.
        parameters["budget"] = json!(budget);
    }
    if let Some(start) = &variant.start {
        // By content: the same adapter continued is the same input, wherever its run is. A candidate
        // trained from nothing keeps the identity it had before a start could be named.
        parameters["start"] = json!(start.digest.hex());
    }
    if !stage.sources("replay").is_empty() {
        parameters["replay_share"] = json!(share);
    }
    if let Some(floor) = train_params.min_records {
        // The floor decides whether anything is trained at all.
        parameters["min_records"] = json!(floor);
    }
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &variant.name,
        parameters,
        inputs,
        &trainer(factory, stage)?.identity(),
        Some(variant.seed),
    ))
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let variant = variant(factory, stage)?;
    let trainer = trainer(factory, stage)?;
    let key = dataset_key(stage)?;
    let view = factory.view(&key);
    let dataset = dataset_of(&view)?;
    let floor = stage
        .params::<crate::ops::TrainParams>()
        .map_err(|e| stage_error(&stage.key, e))?
        .min_records
        .map(|floor| floor_for(&dataset.objective, floor));
    if let Some(floor) = floor {
        let records = records_in(&view.join(&dataset.train.path))?;
        if records < floor {
            return halt(stage, staging, records, floor);
        }
    }
    permit_training("the dataset to train on", &key, dataset.terms.as_ref())
        .map_err(|why| stage_error(&stage.key, why))?;
    permit_unwithdrawn(
        factory.services.withdrawals,
        "the dataset to train on",
        &key,
        &dataset,
    )
    .map_err(|why| stage_error(&stage.key, why))?;
    permit_trainer_terms(
        trainer,
        "the dataset to train on",
        &key,
        dataset.terms.as_ref(),
    )
    .map_err(|why| stage_error(&stage.key, why))?;
    // Each replayed dataset's training records.
    let mut replay = Vec::new();
    let mut rehearsal = Vec::new();
    for replayed in stage.sources("replay") {
        let at = factory.view(replayed);
        let rehearsed = dataset_of(&at)?;
        permit_training("a dataset to rehearse", replayed, rehearsed.terms.as_ref())
            .map_err(|why| stage_error(&stage.key, why))?;
        permit_unwithdrawn(
            factory.services.withdrawals,
            "a dataset to rehearse",
            replayed,
            &rehearsed,
        )
        .map_err(|why| stage_error(&stage.key, why))?;
        permit_trainer_terms(
            trainer,
            "a dataset to rehearse",
            replayed,
            rehearsed.terms.as_ref(),
        )
        .map_err(|why| stage_error(&stage.key, why))?;
        let records = at.join(rehearsed.train.path);
        let count = records_in(&records)?;
        rehearsal.push(format!("{replayed}: {count} records"));
        // A dataset without a record rehearses nothing.
        if count > 0 {
            replay.push(records);
        }
    }
    let share = replay_share_over(
        stage
            .params::<crate::ops::TrainParams>()
            .map_err(|e| stage_error(&stage.key, e))?
            .replay_share,
        replay.len() as u64,
    );
    let stage_id = identity.digest();
    // The tag names the candidate at the trainer; it is the identity, so a
    // changed variant is a different candidate there too.
    let tag = format!("{}-{}", variant.name, &stage_id.hex()[..12]);
    let out = factory.work(&stage.key).join(&tag);
    std::fs::create_dir_all(&out).map_err(io(&out))?;
    let (params, budget) = budgeted(factory, stage, &variant)?;
    let mut trained = trainer
        .train(&TrainRequest {
            base: &variant.base,
            method: &variant.method,
            params: &params,
            objective: &dataset.objective,
            train: &view.join(&dataset.train.path),
            validation: &view.join(&dataset.validation.path),
            replay: &replay,
            replay_share: share.map(|s| s as f32),
            seed: variant.seed,
            // The mode the dataset was built for.
            thinking: dataset.thinking,
            resume_key: &tag,
            out: &out,
            start: variant
                .continues
                .as_deref()
                .or_else(|| variant.start.as_ref().and_then(|c| c.adapter.as_deref())),
        })
        .map_err(|e| stage_error(&stage.key, e))?;
    // brain's account of the job, when the trainer delivered one: the devices
    // it held and for how long, which device-hour budgets are counted in.
    let account = out.join(splinter_model::served_train::ACCOUNT_FILE);
    if account.is_file() {
        let account: serde_json::Value = super::read_json(&account)?;
        trained.report["device_seconds"] = json!(device_seconds(&account));
        trained.report["account"] = account;
    }
    if let Some(budget) = &budget {
        trained.report["budget"] = json!(budget);
        if let Some(record) = &trained.record {
            record_budget(record, budget)?;
        }
    }
    let mut artifacts = Vec::new();
    for file in &trained.files {
        let name = committed_path(&trained.model, file).ok_or_else(|| {
            stage_error(&stage.key, format!("{} has no file name", file.display()))
        })?;
        let target = staging.path().join(&name);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        std::fs::copy(file, &target).map_err(io(file))?;
        artifacts.push(FileRef {
            path: name,
            digest: sha256(file).map_err(io(file))?,
        });
    }
    // The load check: the candidate counts only once the trainer's server lists it.
    let (kind, served_as) = match &trained.model {
        TrainedModel::Adapter(adapter) => {
            let committed = adapter.file_name().map(|n| staging.path().join(n));
            let served = trainer
                .serve(&variant.base, committed.as_deref())
                .map_err(|e| stage_error(&stage.key, e))?;
            (CandidateKind::Adapter, served)
        }
        TrainedModel::Checkpoint {
            installed_as,
            served,
            ..
        } => {
            // A trainer that says it did not serve the checkpoint is asked
            // anyway: the load check is what lists the model, and its
            // refusal is why the candidate is none.
            let listed = trainer
                .serve(&installed(&variant.base, installed_as), None)
                .map_err(|e| match served {
                    Some(false) => stage_error(
                        &stage.key,
                        format!("the trainer installed {installed_as} but did not serve it: {e}"),
                    ),
                    _ => stage_error(&stage.key, e),
                })?;
            (CandidateKind::Full, listed)
        }
    };
    let (installed_as, base_manifest_digest, installed_manifest_digest) = match &trained.model {
        TrainedModel::Adapter(_) => (None, None, None),
        TrainedModel::Checkpoint {
            installed_as,
            base_manifest_digest,
            installed_manifest_digest,
            ..
        } => (
            Some(installed_as.clone()),
            base_manifest_digest.clone(),
            installed_manifest_digest.clone(),
        ),
    };
    let candidate = ModelCandidate {
        schema: CANDIDATE_SCHEMA.into(),
        name: variant.name.clone(),
        kind,
        base: variant.base.to_string(),
        artifacts,
        dataset: factory.product(&key)?.1.digest(),
        method: variant.method.clone(),
        params: trained.params,
        trainer: trainer.identity(),
        seed: variant.seed,
        report: trained.report.clone(),
        served_as: Some(served_as),
        installed_as,
        base_manifest_digest,
        installed_manifest_digest,
        load_checked: true,
    };
    write_json(&staging.path().join("report.json"), &trained.report)?;
    // The frames the trainer received, across every restart of the job.
    let progress = out.join(splinter_model::served_train::PROGRESS_FILE);
    if progress.is_file() {
        let kept = staging
            .path()
            .join(splinter_model::served_train::PROGRESS_FILE);
        std::fs::copy(&progress, &kept).map_err(io(&progress))?;
    }
    // The base the training job reports it trained on, by digest.
    let models = trained.report["base_digest"]
        .as_str()
        .map(|digest| splinter_core::revision::ModelDigests {
            base_digest: Some(digest.to_owned()),
            tokenizer_digest: None,
        })
        .into_iter()
        .collect();
    write_json(
        &staging.path().join(splinter_core::revision::REVISIONS_FILE),
        &factory.stage_revisions(identity, models),
    )?;
    if !rehearsal.is_empty() {
        let line = if replay.is_empty() {
            format!(
                "replay: none, trained on the dataset alone ({}), so nothing rehearsed protects what the base could do; the dataset's report says why it is empty",
                rehearsal.join(", ")
            )
        } else {
            format!("replay: {}", rehearsal.join(", "))
        };
        let path = staging.path().join("report.md");
        std::fs::write(&path, format!("# Training\n\n{line}\n")).map_err(io(&path))?;
    }
    write_json(&staging.path().join(CANDIDATE_FILE), &candidate)
}

/// Commits a product that says the stage did not train, and why, in place of
/// a candidate.
fn halt(stage: &PlannedStage, staging: &Staging, records: u64, floor: u64) -> Result<(), RunError> {
    let reason = format!(
        "{} trained nothing: its dataset holds {records} training records and the floor (min_records) is {floor}; \
         the run ends at its datasets and exports, and nothing that depends on a trained candidate ran",
        stage.key
    );
    write_halt(staging.path(), records, floor, &reason).map_err(|e| stage_error(&stage.key, e))
}

/// The candidate of a committed training view.
///
/// # Errors
/// Its description cannot be read.
pub fn candidate_of(view: &std::path::Path) -> Result<ModelCandidate, RunError> {
    super::read_json(&view.join(CANDIDATE_FILE))
}

/// The adapter file of `candidate`, committed at `view`, when it is an
/// adapter.
pub(crate) fn adapter_of(
    view: &std::path::Path,
    candidate: &ModelCandidate,
) -> Option<std::path::PathBuf> {
    candidate.adapter_artifact().map(|a| view.join(&a.path))
}

/// What serves the candidate committed at `view`: the model it is served
/// from and the adapter on it. An adapter rides on `base`, the base it was
/// trained from; a full candidate is the model the trainer installed it as,
/// on no adapter.
///
/// # Errors
/// A full candidate the trainer did not install (an online run's weights)
/// is not served by name.
pub(crate) fn served_from(
    view: &std::path::Path,
    candidate: &ModelCandidate,
    base: &ModelRef,
) -> Result<(ModelRef, Option<std::path::PathBuf>), String> {
    match candidate.kind {
        CandidateKind::Adapter => Ok((base.clone(), adapter_of(view, candidate))),
        CandidateKind::Full => candidate
            .installed_as
            .as_deref()
            .map(|name| (installed(base, name), None))
            .ok_or_else(|| {
                format!(
                    "{} is a full candidate its trainer did not install, so nothing serves it by name",
                    candidate.name
                )
            }),
    }
}

/// The adapter of the candidate committed at `view`, which must be an
/// adapter of `base`: what a stage that continues or serves a candidate
/// from a model role of its own is given.
///
/// # Errors
/// The candidate is another base's, or is not an adapter, or holds no adapter
/// file.
pub(crate) fn adapter_for(
    view: &std::path::Path,
    base: &crate::recipe::ModelRef,
) -> Result<std::path::PathBuf, String> {
    let candidate = candidate_of(view).map_err(|e| e.to_string())?;
    if candidate.base != base.to_string() || candidate.kind != CandidateKind::Adapter {
        return Err(format!(
            "is a {:?} candidate of {}, not an adapter of the base {base}",
            candidate.kind, candidate.base
        ));
    }
    adapter_of(view, &candidate).ok_or_else(|| "holds no adapter file".to_owned())
}

/// The device-seconds brain's `account` of a training job says it held: its
/// devices times the time it ran, its wait for a card left out.
fn device_seconds(account: &serde_json::Value) -> f64 {
    let devices = account["devices"].as_array().map_or(0, Vec::len) as f64;
    let wall = account["wall_secs"].as_f64().unwrap_or(0.0);
    let waiting = account["phases_secs"]["waiting_for_card"]
        .as_f64()
        .unwrap_or(0.0);
    devices * (wall - waiting).max(0.0)
}
