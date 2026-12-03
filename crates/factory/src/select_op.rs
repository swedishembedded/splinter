// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for machine learning factories that
// only keep a new model when it measures better, for its clients. If your team
// needs expertise in model selection and continuous improvement pipelines then
// you can procure our services by sending an email to info@swedishembedded.com.

//! `model.select`: the best of several candidate models by a metric their
//! evaluations report, so a generation that measures worse never replaces the
//! one before it.
//!
//! `candidates` and `evaluations` are bound in the same order, one evaluation
//! per candidate (each typically a `model.assess` on held-out development
//! data, never the benchmark). `metric` is a JSON pointer into each
//! evaluation's job record (`job.json`, e.g. `/result/score/accuracy`);
//! `maximize` says which way is better. Ties keep the earlier candidate, so a
//! later generation must improve to be chosen. The product is the chosen
//! candidate's files with `selection.json`: every candidate's value and which
//! was chosen. A missing or non-numeric metric is an error, never a silent
//! pass.

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::model_job::{content_dir, is_record, JOB_FILE};
use crate::registry::OperationSpec;

/// `model.select`.
pub const MODEL_SELECT: &str = "model.select";
/// The record of the choice in the product.
pub const SELECTION_FILE: &str = "selection.json";

/// `model.select`'s params.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectParams {
    /// A JSON pointer into each evaluation's `job.json` naming the number compared (`/result/score/accuracy`).
    pub metric: String,
    /// Whether a larger value is better (true, the default) or a smaller one.
    #[serde(default = "default_maximize")]
    pub maximize: bool,
}

fn default_maximize() -> bool {
    true
}

fn params(value: &Value) -> Result<SelectParams, String> {
    let p: SelectParams = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    if !p.metric.starts_with('/') {
        return Err(format!(
            "metric {:?} is a JSON pointer, starting with /",
            p.metric
        ));
    }
    Ok(p)
}

/// The index of the best of `values`; ties keep the earliest.
pub fn best(values: &[f64], maximize: bool) -> Option<usize> {
    let better = |a: f64, b: f64| if maximize { a > b } else { a < b };
    values
        .iter()
        .enumerate()
        .fold(None, |best: Option<usize>, (i, &v)| match best {
            Some(b) if !better(v, values[b]) => Some(b),
            _ => Some(i),
        })
}

/// `model.select`.
pub struct Select;

fn port(name: &str, kind: ArtifactKind, many: bool) -> Port {
    Port {
        name: name.into(),
        kind,
        many,
        optional: false,
    }
}

impl OperationSpec for Select {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: MODEL_SELECT.into(),
            revision: 1,
            summary: "keep the best of several candidate models by a metric their evaluations report (ties keep the earlier candidate)".into(),
            inputs: vec![port("candidates", ArtifactKind::Model, true), port("evaluations", ArtifactKind::Evaluation, true)],
            outputs: vec![port("model", ArtifactKind::Model, false)],
            parameters: serde_json::to_value(schema_for!(SelectParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params(value).map(drop)
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// Copy the content of the product `from` (its files, not its records) into `to`.
fn copy_content(from: &std::path::Path, to: &std::path::Path) -> Result<(), String> {
    let content = content_dir(from);
    let mut dirs = vec![content.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            let relative = path
                .strip_prefix(&content)
                .map_err(|e| e.to_string())?
                .to_path_buf();
            if path.is_dir() {
                std::fs::create_dir_all(to.join(&relative)).map_err(|e| e.to_string())?;
                dirs.push(path);
            } else if !(dir == content && is_record(&relative)) {
                let dest = to.join(&relative);
                if std::fs::hard_link(&path, &dest).is_err() {
                    std::fs::copy(&path, &dest).map_err(|e| format!("{}: {e}", path.display()))?;
                }
            }
        }
    }
    Ok(())
}

impl Execute for Select {
    fn implementation(&self) -> String {
        format!("{MODEL_SELECT} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params(call.params)?;
        let candidates = call.inputs.get("candidates").cloned().unwrap_or_default();
        let evaluations = call.inputs.get("evaluations").cloned().unwrap_or_default();
        if candidates.is_empty() || candidates.len() != evaluations.len() {
            return Ok(Outcome::Rejected(format!("{} candidates and {} evaluations: bind one evaluation per candidate, in the same order", candidates.len(), evaluations.len())));
        }
        let mut values = Vec::with_capacity(evaluations.len());
        for (n, evaluation) in evaluations.iter().enumerate() {
            let record = content_dir(evaluation).join(JOB_FILE);
            let text = std::fs::read_to_string(&record)
                .map_err(|e| format!("evaluation {n}: {}: {e}", record.display()))?;
            let job: Value =
                serde_json::from_str(&text).map_err(|e| format!("evaluation {n}: {e}"))?;
            match job
                .pointer(&p.metric)
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
            {
                Some(v) => values.push(v),
                None => {
                    return Ok(Outcome::Rejected(format!(
                        "evaluation {n} has no number at {}",
                        p.metric
                    )))
                }
            }
        }
        let chosen = best(&values, p.maximize).ok_or("no candidate")?;
        copy_content(&candidates[chosen], &call.out)?;
        let record = json!({ "metric": p.metric, "maximize": p.maximize, "values": values, "chosen": chosen });
        std::fs::write(
            call.out.join(SELECTION_FILE),
            serde_json::to_string_pretty(&record).map_err(|e| e.to_string())? + "\n",
        )
        .map_err(|e| e.to_string())?;
        Ok(Outcome::Produced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_value_wins_and_a_tie_keeps_the_earlier_candidate() {
        assert_eq!(best(&[0.8, 0.9, 0.7], true), Some(1));
        assert_eq!(
            best(&[0.8, 0.8], true),
            Some(0),
            "a later generation must improve to replace the earlier one"
        );
        assert_eq!(best(&[0.3, 0.1, 0.1], false), Some(1));
        assert_eq!(best(&[], true), None);
        assert!(
            params(&json!({"metric": "result/score"})).is_err(),
            "a metric is a JSON pointer"
        );
    }
}
