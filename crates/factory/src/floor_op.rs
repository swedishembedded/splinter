// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training pipelines that stop before they
// spend model calls on a run that cannot train, for its clients. If your
// team needs expertise in cost-aware machine-learning data pipelines, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `dataset.floor`: whether a dataset holds enough training records to be
//! trained on, decided before anything that only a trained candidate needs
//! is paid for.
//!
//! A run that halts at its record floor ([`crate::ops::TrainParams`]'s
//! `min_records`) learns it only when the training stage runs, after every
//! stage that feeds the training stage has spent its model calls. This stage
//! reads the same dataset and applies the same floor ahead of them: a stage
//! that names this stage in its `after` does not run once this stage has
//! halted the run, and the product says so as a training stage's does.

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::registry::OperationSpec;
use crate::run::dataset::dataset_of;
use crate::run::training::{floor_for, records_in, write_halt};

/// The operation's name.
pub const DATASET_FLOOR: &str = "dataset.floor";

/// The file of a dataset that met its floor.
const FLOOR_FILE: &str = "floor.json";

/// `dataset.floor`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FloorParams {
    /// The fewest supervised training records the dataset may hold, as a
    /// training stage's `min_records` states it.
    pub min_records: u64,
}

/// The `dataset.floor` operation.
pub struct Floor;

fn params(value: &Value) -> Result<FloorParams, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

impl OperationSpec for Floor {
    fn may_halt(&self) -> bool {
        true
    }
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: DATASET_FLOOR.into(),
            revision: 1,
            summary: "ends the run at its datasets when a dataset holds fewer training records than a floor"
                .into(),
            inputs: vec![Port {
                name: "dataset".into(),
                kind: ArtifactKind::Dataset,
                many: false,
                optional: false,
            }],
            outputs: vec![Port {
                name: "floor".into(),
                kind: ArtifactKind::Files,
                many: false,
                optional: false,
            }],
            parameters: serde_json::to_value(schema_for!(FloorParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Floor {
    fn implementation(&self) -> String {
        format!("{DATASET_FLOOR} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params(call.params)?;
        let view = call.inputs["dataset"]
            .first()
            .ok_or("no dataset is bound")?;
        let dataset = dataset_of(view).map_err(|e| e.to_string())?;
        let floor = floor_for(&dataset.objective, p.min_records);
        let records = records_in(&view.join(&dataset.train.path)).map_err(|e| e.to_string())?;
        if records < floor {
            let reason = format!(
                "the {} dataset holds {records} training records and the floor (min_records) is {floor}; \
                 the run ends at its datasets and exports, and neither the answers a trained \
                 candidate would rehearse nor the candidate were made",
                dataset.name
            );
            write_halt(&call.out, records, floor, &reason).map_err(|e| e.to_string())?;
        } else {
            let text = serde_json::to_string_pretty(&json!({ "records": records, "floor": floor }))
                .map_err(|e| e.to_string())?;
            std::fs::write(call.out.join(FLOOR_FILE), text + "\n").map_err(|e| e.to_string())?;
        }
        Ok(Outcome::Produced)
    }
}
