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

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};

use crate::execute::{write_json, Call, Execute, Outcome};
use crate::registry::{params, Contract, OperationSpec};
use crate::view::{dataset_of, records_in, HALTED_FILE};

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

/// Writes into `dir` the product of a stage that ended the run where it
/// stood: [`HALTED_FILE`] and a report saying `reason`.
///
/// # Errors
/// A file cannot be written.
pub(crate) fn write_halt(
    dir: &std::path::Path,
    records: u64,
    floor: u64,
    reason: &str,
) -> Result<(), String> {
    write_json(
        &dir.join(HALTED_FILE),
        &json!({ "records": records, "floor": floor, "reason": reason }),
    )?;
    let report = dir.join("report.md");
    std::fs::write(&report, format!("# Training stopped\n\n{reason}\n"))
        .map_err(|e| format!("{}: {e}", report.display()))
}

impl OperationSpec for Floor {
    fn may_halt(&self) -> bool {
        true
    }
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: DATASET_FLOOR,
            revision: 1,
            summary:
                "ends the run at its datasets when a dataset holds fewer training records than a \
                floor",
            inputs: vec![Port::new("dataset", ArtifactKind::Dataset)],
            output: Port::new("floor", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<FloorParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params::<FloorParams>(value).map(|_| ())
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
        let p = params::<FloorParams>(call.params)?;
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
            write_halt(&call.out, records, floor, &reason)?;
        } else {
            let text = serde_json::to_string_pretty(&json!({ "records": records, "floor": floor }))
                .map_err(|e| e.to_string())?;
            std::fs::write(call.out.join(FLOOR_FILE), text + "\n").map_err(|e| e.to_string())?;
        }
        Ok(Outcome::Produced)
    }
}
