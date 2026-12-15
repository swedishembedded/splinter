// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning that trains a
// served policy on its own rollouts and ships what it trained, for its
// clients. If your team needs expertise in turning a continuously trained
// policy into a releasable model, you can procure our services by sending an
// email to info@swedishembedded.com.

//! `train.online`'s product: the candidate the ended learner leaves (the
//! adapter it trained, or the checkpoint of every weight it trained) and the
//! base and tokenizer its versions name.

use serde_json::{json, Value};
use splinter_core::factory::execution::FileRef;
use splinter_core::factory::product::{CandidateKind, ModelCandidate, CANDIDATE_SCHEMA};
use splinter_core::revision::ModelDigests;
use splinter_store::factory::products::Staging;

use super::online::{tasks_key, OnlineParams, TrainedPolicy, ONLINE};
use super::online_train::Trained;
use super::{stage_error, Factory, RunError};
use crate::online::seams::LearnerTelemetry;
use crate::plan::PlannedStage;
use crate::training::{sha256, Trainer};

/// What a stage's training left in its product: the files of the model, how it is served and what the learner
/// reported of it.
struct ModelOutput {
    kind: CandidateKind,
    artifacts: Vec<FileRef>,
    served_as: Option<String>,
    load_checked: bool,
    report: Value,
}

/// The candidate: the newest version a checkpoint holds.
pub(super) fn candidate(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    params: &OnlineParams,
    base: &crate::recipe::ModelRef,
    trained: &mut Trained,
    staging: &Staging,
) -> Result<ModelCandidate, RunError> {
    let fail = |e: String| stage_error(&stage.key, e);
    let (version, _) = trained
        .telemetry
        .committed_version()
        .ok_or_else(|| fail("the learner committed no published version".into()))?;
    let trainer = factory
        .services
        .trainer
        .ok_or_else(|| fail("no trainer".into()))?;
    let mut model = match params.policy {
        TrainedPolicy::Adapter => adapter_model(trainer, base, trained, staging),
        TrainedPolicy::Weights => weights_model(trained, staging),
    }
    .map_err(fail)?;
    model.report["version"] = json!(version);
    model.report["steps"] = json!(trained.telemetry.steps);
    Ok(ModelCandidate {
        schema: CANDIDATE_SCHEMA.into(),
        name: stage.key.clone(),
        kind: model.kind,
        base: base.to_string(),
        artifacts: model.artifacts,
        dataset: factory.product(&tasks_key(stage)?)?.1.digest(),
        method: ONLINE.into(),
        params: json!({"params": params, "version": version}),
        trainer: trainer.identity(),
        seed: params.seed,
        report: model.report,
        served_as: model.served_as,
        installed_as: None,
        base_manifest_digest: None,
        installed_manifest_digest: None,
        load_checked: model.load_checked,
    })
}

/// The adapter the ended run left, served once: the candidate counts only once the trainer's server lists it.
fn adapter_model(
    trainer: &dyn Trainer,
    base: &crate::recipe::ModelRef,
    trained: &mut Trained,
    staging: &Staging,
) -> Result<ModelOutput, String> {
    let name = "adapter.safetensors";
    let adapter = staging.path().join(name);
    trained
        .learner
        .final_adapter(&adapter)
        .map_err(|e| e.to_string())?;
    let served_as = trainer
        .serve(base, Some(&adapter))
        .map_err(|e| e.to_string())?;
    Ok(ModelOutput {
        kind: CandidateKind::Adapter,
        artifacts: vec![FileRef {
            path: name.into(),
            digest: sha256(&adapter).map_err(|e| format!("{}: {e}", adapter.display()))?,
        }],
        served_as: Some(served_as),
        load_checked: true,
        report: json!({}),
    })
}

/// The checkpoint the ended weights run left, in the product's `checkpoint` folder. Its server serves the versions
/// of a run while it runs and installs no checkpoint here, so the candidate is not load-checked.
fn weights_model(trained: &mut Trained, staging: &Staging) -> Result<ModelOutput, String> {
    let folder = "checkpoint";
    let dir = staging.path().join(folder);
    let checkpoint = trained
        .learner
        .final_weights(&dir)
        .map_err(|e| e.to_string())?;
    let artifacts = checkpoint
        .files
        .iter()
        .map(|file| {
            let relative = file.strip_prefix(&dir).map_err(|e| e.to_string())?;
            Ok(FileRef {
                path: format!("{folder}/{}", relative.display()),
                digest: sha256(file).map_err(|e| format!("{}: {e}", file.display()))?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(ModelOutput {
        kind: CandidateKind::Full,
        artifacts,
        served_as: None,
        load_checked: false,
        report: json!({"weights_sha256": checkpoint.weights_sha256,
                       "checkpoint_digest": checkpoint.checkpoint_digest}),
    })
}

/// The base and tokenizer the learner's versions name: each base digest a
/// published version's lineage names, with the tokenizer the run streamed
/// against; none when the server named neither.
pub(super) fn served_models(telemetry: &LearnerTelemetry) -> Vec<ModelDigests> {
    let mut models: Vec<ModelDigests> = telemetry
        .published
        .iter()
        .filter_map(|p| p.lineage.as_ref())
        .map(|lineage| ModelDigests {
            base_digest: Some(lineage.base_digest.clone()),
            tokenizer_digest: telemetry.tokenizer_digest.clone(),
        })
        .collect();
    if models.is_empty() && telemetry.tokenizer_digest.is_some() {
        models.push(ModelDigests {
            base_digest: None,
            tokenizer_digest: telemetry.tokenizer_digest.clone(),
        });
    }
    models.sort();
    models.dedup();
    models
}
