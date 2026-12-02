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

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::model_job::{content_dir, is_record, JOB_FILE};
use crate::registry::OperationSpec;

/// `vision.pack`.
pub const VISION_PACK: &str = "vision.pack";
/// The served model whose actions take vision datasets.
const TRAINER: &str = "brain/train";
const PACK_ACTION: &str = "vision_pack";

/// `vision.pack` takes no params.
#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PackParams {}

/// `vision.pack`.
pub struct Pack;

fn port(name: &str, many: bool) -> Port {
    Port {
        name: name.into(),
        kind: ArtifactKind::Files,
        many,
        optional: false,
    }
}

impl OperationSpec for Pack {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: VISION_PACK.into(),
            revision: 1,
            summary: "check a vision.dataset/v1 directory and pack it into the one vision.shard/v1 file vision training and evaluation read (by the trainer's own reader of the format)".into(),
            inputs: vec![port("dataset", false)],
            outputs: vec![port("shard", false)],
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
        let trainer = call.trainer.ok_or_else(|| {
            format!("{VISION_PACK} packs through brain, and this run has no training engine")
        })?;
        let dataset = call
            .inputs
            .get("dataset")
            .and_then(|p| p.first())
            .ok_or_else(|| format!("{VISION_PACK} has no dataset bound"))?;
        let scratch =
            tempfile::tempdir().map_err(|e| format!("{VISION_PACK}: a scratch directory: {e}"))?;
        let archive = scratch.path().join("dataset.tar");
        let content = content_dir(dataset);
        let top_records = |relative: &std::path::Path| {
            relative.parent() == Some(std::path::Path::new("")) && is_record(relative)
        };
        match splinter_store::bundle::pack_tree(&content, &archive, &top_records) {
            Ok(_) => {}
            Err(e) => {
                return Ok(Outcome::Rejected(format!(
                    "the dataset {}: {e}",
                    dataset.display()
                )))
            }
        }
        let artifacts = vec![("archive_digest".to_string(), archive)];
        let result = call
            .abortable(|_| {
                trainer.run_job(
                    TRAINER,
                    PACK_ACTION,
                    &Map::new(),
                    &artifacts,
                    &call.out,
                    &mut |_| {},
                )
            })
            .map_err(|e| e.to_string())?;
        let record = json!({ "model": TRAINER, "action": PACK_ACTION, "result": result });
        let text = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
        std::fs::write(call.out.join(JOB_FILE), text + "\n").map_err(|e| e.to_string())?;
        Ok(Outcome::Produced)
    }
}
