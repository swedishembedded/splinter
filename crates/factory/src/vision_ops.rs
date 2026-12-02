// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running image data pipelines
// and vision model training as one reproducible factory, for its clients. If
// your team needs expertise in vision training pipelines then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The vision operations: what a recipe does with an annotated image dataset
//! beyond training on it, done by brain through its API so the format has one
//! implementation.
//!
//! `vision.pack` turns a `vision.dataset/v1` directory (a product: the
//! dataset's files, beside the controller's records) into the one
//! `vision.shard/v1` file the vision training and evaluation actions read: the
//! directory is archived (plain ustar), published to the trainer's artifact
//! store and checked and packed by brain's `vision_pack`; the shard is fetched
//! into the product.
//!
//! `vision.score` scores a reading pipeline's predictions (the
//! `predictions.jsonl` of a `model.assess` of `vision_eval`) against a split of
//! a truth shard by brain's `vision_score`; the report (`score.json`) is the
//! product, an evaluation.

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::model_job::{content_dir, is_record, one_file, JOB_FILE};
use crate::registry::OperationSpec;

/// `vision.pack`.
pub const VISION_PACK: &str = "vision.pack";
/// `vision.score`.
pub const VISION_SCORE: &str = "vision.score";
/// The served model whose actions take vision datasets.
const TRAINER: &str = "brain/train";
const PACK_ACTION: &str = "vision_pack";
const SCORE_ACTION: &str = "vision_score";
/// The predictions file a reading pipeline's evaluation holds.
const PREDICTIONS_FILE: &str = "predictions.jsonl";

fn port(name: &str, kind: ArtifactKind) -> Port {
    Port {
        name: name.into(),
        kind,
        many: false,
        optional: false,
    }
}

/// The first product bound to `name`.
fn input<'a>(call: &'a Call<'_>, op: &str, name: &str) -> Result<&'a std::path::PathBuf, String> {
    call.inputs
        .get(name)
        .and_then(|p| p.first())
        .ok_or_else(|| format!("{op} has no {name} bound"))
}

/// Run `action` of brain's trainer with `params` and `artifacts` (published by
/// digest), its files fetched into the product, and record the job there.
fn run_action(
    call: &Call<'_>,
    op: &str,
    action: &str,
    params: &Map<String, Value>,
    artifacts: &[(String, std::path::PathBuf)],
) -> Result<(), String> {
    let trainer = call
        .trainer
        .ok_or_else(|| format!("{op} runs through brain, and this run has no training engine"))?;
    let result = call
        .abortable(|_| trainer.run_job(TRAINER, action, params, artifacts, &call.out, &mut |_| {}))
        .map_err(|e| e.to_string())?;
    let record = json!({ "model": TRAINER, "action": action, "params": params, "result": result });
    let text = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
    std::fs::write(call.out.join(JOB_FILE), text + "\n").map_err(|e| e.to_string())
}

/// `vision.pack` takes no params.
#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PackParams {}

/// `vision.pack`.
pub struct Pack;

impl OperationSpec for Pack {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: VISION_PACK.into(),
            revision: 1,
            summary: "check a vision.dataset/v1 directory and pack it into the one vision.shard/v1 file vision training and evaluation read (by the trainer's own reader of the format)".into(),
            inputs: vec![port("dataset", ArtifactKind::Files)],
            outputs: vec![port("shard", ArtifactKind::Files)],
            parameters: serde_json::to_value(schema_for!(PackParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        serde_json::from_value::<PackParams>(value.clone())
            .map(drop)
            .map_err(|e| e.to_string())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Pack {
    fn implementation(&self) -> String {
        format!("{VISION_PACK} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let dataset = input(call, VISION_PACK, "dataset")?;
        let scratch =
            tempfile::tempdir().map_err(|e| format!("{VISION_PACK}: a scratch directory: {e}"))?;
        let archive = scratch.path().join("dataset.tar");
        let top_records = |relative: &std::path::Path| {
            relative.parent() == Some(std::path::Path::new("")) && is_record(relative)
        };
        if let Err(e) =
            splinter_store::bundle::pack_tree(&content_dir(dataset), &archive, &top_records)
        {
            return Ok(Outcome::Rejected(format!(
                "the dataset {}: {e}",
                dataset.display()
            )));
        }
        let artifacts = [("archive_digest".to_string(), archive)];
        run_action(call, VISION_PACK, PACK_ACTION, &Map::new(), &artifacts)?;
        Ok(Outcome::Produced)
    }
}

/// `vision.score`'s params: the split scored and the IoU a match needs.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreParams {
    /// The split scored: `train`, `val` or `test` (the default).
    #[serde(default = "default_split")]
    pub split: String,
    /// The IoU a detection needs to match a truth object, in (0, 1]; 0.5 by default.
    #[serde(default = "default_iou")]
    pub iou: f64,
}

fn default_split() -> String {
    "test".into()
}

fn default_iou() -> f64 {
    0.5
}

fn score_params(value: &Value) -> Result<ScoreParams, String> {
    let p: ScoreParams = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    if !["train", "val", "test"].contains(&p.split.as_str()) || !(p.iou > 0.0 && p.iou <= 1.0) {
        return Err(format!(
            "split {:?} must be train, val or test, and iou {} in (0, 1]",
            p.split, p.iou
        ));
    }
    Ok(p)
}

/// `vision.score`.
pub struct Score;

impl OperationSpec for Score {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: VISION_SCORE.into(),
            revision: 1,
            summary: "score a reading pipeline's predictions against a split of a truth vision shard: detection, end-to-end text, character error, per-region and timing metrics with every miss and misread".into(),
            inputs: vec![
                port("truth", ArtifactKind::Files),
                port("predictions", ArtifactKind::Evaluation),
            ],
            outputs: vec![port("score", ArtifactKind::Evaluation)],
            parameters: serde_json::to_value(schema_for!(ScoreParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        score_params(value).map(drop)
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Score {
    fn implementation(&self) -> String {
        format!("{VISION_SCORE} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = score_params(call.params)?;
        let truth = match one_file(input(call, VISION_SCORE, "truth")?) {
            Ok(file) => file,
            Err(found) => {
                return Ok(Outcome::Rejected(format!(
                    "the truth is not one shard file: {found}"
                )))
            }
        };
        let evaluation = input(call, VISION_SCORE, "predictions")?;
        let predictions = content_dir(evaluation).join(PREDICTIONS_FILE);
        if !predictions.is_file() {
            return Ok(Outcome::Rejected(format!(
                "{} holds no {PREDICTIONS_FILE}",
                evaluation.display()
            )));
        }
        let params = Map::from_iter([
            ("split".to_string(), json!(p.split)),
            ("iou".to_string(), json!(p.iou)),
        ]);
        let artifacts = [
            ("dataset_digest".to_string(), truth),
            ("predictions_digest".to_string(), predictions),
        ];
        run_action(call, VISION_SCORE, SCORE_ACTION, &params, &artifacts)?;
        Ok(Outcome::Produced)
    }
}
