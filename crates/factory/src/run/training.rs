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
//! [`ModelCandidate`]) and `report.json` (the trainer's report).

use serde_json::json;
use splinter_core::factory::execution::FileRef;
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{CandidateKind, ModelCandidate, CANDIDATE_SCHEMA};
use splinter_store::factory::products::Staging;

use super::dataset::dataset_of;
use super::transmission::permit_trainer_terms;
use super::{io, stage_error, write_json, Factory, RunError};
use crate::budget::{Draws, EpochBudget};
use crate::describe::Describing;
use crate::ops::TrainParams;
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::resolve::StageCheck;
use crate::training::{sha256, TrainRequest, Trainer};

/// The candidate's description in a training product.
pub const CANDIDATE_FILE: &str = "candidate.json";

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

/// The training records of a dataset file: its non-blank lines.
pub(crate) fn records_in(path: &std::path::Path) -> Result<u64, RunError> {
    let text = std::fs::read_to_string(path).map_err(io(path))?;
    Ok(text.lines().filter(|l| !l.trim().is_empty()).count() as u64)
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
    check: Some(check),
    describe: Some(describe),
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
        let name = file.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
            stage_error(&stage.key, format!("{} has no file name", file.display()))
        })?;
        std::fs::copy(file, staging.path().join(name)).map_err(io(file))?;
        artifacts.push(FileRef {
            path: name.to_owned(),
            digest: sha256(file).map_err(io(file))?,
        });
    }
    let adapter = trained
        .adapter
        .as_ref()
        .and_then(|a| a.file_name())
        .map(|n| staging.path().join(n));
    // The load check: the candidate counts only once the trainer's server lists it.
    let served_as = trainer
        .serve(&variant.base, adapter.as_deref())
        .map_err(|e| stage_error(&stage.key, e))?;
    let candidate = ModelCandidate {
        schema: CANDIDATE_SCHEMA.into(),
        name: variant.name.clone(),
        kind: if trained.adapter.is_some() {
            CandidateKind::Adapter
        } else {
            CandidateKind::Full
        },
        base: variant.base.to_string(),
        artifacts,
        dataset: factory.product(&key)?.1.digest(),
        method: variant.method.clone(),
        params: trained.params,
        trainer: trainer.identity(),
        seed: variant.seed,
        report: trained.report.clone(),
        served_as: Some(served_as),
        load_checked: true,
    };
    write_json(&staging.path().join("report.json"), &trained.report)?;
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

/// The file of a training stage that trained nothing because its dataset was
/// below the stage's floor: the run ends at it, and stages that depend on it
/// do not run.
pub const HALTED_FILE: &str = "halted.json";

/// The records a dataset of `objective` needs to be trained on, given the
/// floor `min_records` states for supervised records. Continued pretraining
/// reads text in blocks, a corpus of a few long ones is a corpus, and what
/// that stage needs is a block.
pub(crate) fn floor_for(objective: &str, min_records: u64) -> u64 {
    if objective == "cpt" {
        1
    } else {
        min_records
    }
}

/// Commits a product that says the stage did not train, and why, in place of
/// a candidate.
fn halt(stage: &PlannedStage, staging: &Staging, records: u64, floor: u64) -> Result<(), RunError> {
    let reason = format!(
        "{} trained nothing: its dataset holds {records} training records and the floor (min_records) is {floor}; \
         the run ends at its datasets and exports, and nothing that depends on a trained candidate ran",
        stage.key
    );
    write_halt(staging.path(), records, floor, &reason)
}

/// Writes into `dir` the product of a stage that ended the run where it
/// stood: [`HALTED_FILE`] and a report saying `reason`.
pub(crate) fn write_halt(
    dir: &std::path::Path,
    records: u64,
    floor: u64,
    reason: &str,
) -> Result<(), RunError> {
    write_json(
        &dir.join(HALTED_FILE),
        &json!({ "records": records, "floor": floor, "reason": reason }),
    )?;
    let report = dir.join("report.md");
    std::fs::write(&report, format!("# Training stopped\n\n{reason}\n")).map_err(io(&report))
}

/// Why the training stage committed at `view` trained nothing, when it did
/// not.
pub(crate) fn halted(view: &std::path::Path) -> Option<String> {
    let value: serde_json::Value = super::read_json(&view.join(HALTED_FILE)).ok()?;
    value["reason"].as_str().map(str::to_owned)
}

/// The candidate of a committed training view.
///
/// # Errors
/// Its description cannot be read.
pub fn candidate_of(view: &std::path::Path) -> Result<ModelCandidate, RunError> {
    super::read_json(&view.join(CANDIDATE_FILE))
}

/// The adapter file of `candidate`, committed at `view`, when it holds one.
pub(crate) fn adapter_of(
    view: &std::path::Path,
    candidate: &ModelCandidate,
) -> Option<std::path::PathBuf> {
    candidate
        .artifacts
        .iter()
        .find(|a| a.path.ends_with(".safetensors"))
        .map(|a| view.join(&a.path))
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

/// Resolving's checks of the stage: a base model that is no champion, an
/// objective its dataset holds, its replay and its budget.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<TrainParams>() else {
        return;
    };
    if compiled
        .models
        .get(&params.base)
        .is_some_and(crate::champion::is_champion)
    {
        c.problem("a champion is served, never trained from: a variant trains from a base model");
    }
    let problems = crate::stage_checks::trained_objective_problems(stage, compiled)
        .into_iter()
        .chain(crate::stage_checks::replay_problems(stage, compiled))
        .chain(crate::stage_checks::budget_problems(stage));
    for text in problems {
        c.problem(&text);
    }
}

/// Which engine trains which base how.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<TrainParams>().map_or_else(
        |_| String::new(),
        |p| {
            format!(
                "{} {} of {} with {}",
                p.engine,
                p.method,
                d.model(&p.base),
                p.params
            )
        },
    )
}
