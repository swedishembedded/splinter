// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements curricula that spend training on what a
// model can just learn, for its clients. If your team needs expertise in
// efficient continual training of agent models, you can procure our services
// by sending an email to info@swedishembedded.com.

//! `tasks.select`: the curriculum step. Of a pinned collection, the tasks a
//! model's attempts show it can just learn: each task's pass rate among the
//! attempts given, kept when it lies in a band (by default strictly between
//! never and always), ordered by its learning signal - the expected reward
//! variance of its Beta posterior, the measure the online frontier draws by,
//! largest where the model passes sometimes - and optionally capped per
//! family and in all. The product holds the selected tasks' directories at
//! their ids, which a `tasks.pin` pins, and `selection.json`: every task's
//! counts, signal and whether and why it was kept.

use std::collections::BTreeMap;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::online::frontier::Posterior;
use crate::registry::OperationSpec;
use crate::run::rollout::trials_of;
use crate::run::tasks::tasks_of;

/// The operation's name.
pub const SELECT: &str = "tasks.select";
/// The record of what was selected and why.
pub const SELECTION_FILE: &str = "selection.json";

fn above_never() -> f64 {
    0.0
}

fn below_always() -> f64 {
    1.0
}

/// The parameters of `tasks.select`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectParams {
    /// A task is kept when its pass rate is above this (0: passed at least once).
    #[serde(default = "above_never")]
    pub above: f64,
    /// A task is kept when its pass rate is below this (1: failed at least once).
    #[serde(default = "below_always")]
    pub below: f64,
    /// Whether a task no attempt was made at is kept (with the signal of no evidence).
    #[serde(default)]
    pub keep_unattempted: bool,
    /// Whether a task every attempt solved is kept too: what admission
    /// asks (solved at least once), where a curriculum asks the band.
    #[serde(default)]
    pub keep_mastered: bool,
    /// The most tasks of one family kept, the strongest signals first.
    #[serde(default)]
    pub per_family: Option<usize>,
    /// The most tasks kept in all, the strongest signals first.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// `tasks.select`.
pub struct Select;

fn port(name: &str, kind: ArtifactKind, many: bool) -> Port {
    Port {
        name: name.into(),
        kind,
        many,
        optional: false,
    }
}

fn params(value: &Value) -> Result<SelectParams, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

impl OperationSpec for Select {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: SELECT.into(),
            revision: 1,
            summary:
                "the tasks attempts show a model can just learn, strongest learning signal first"
                    .into(),
            inputs: vec![
                port("tasks", ArtifactKind::Tasks, false),
                port("attempts", ArtifactKind::Attempts, true),
            ],
            outputs: vec![port("selected", ArtifactKind::Files, false)],
            parameters: serde_json::to_value(schema_for!(SelectParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = params(value)?;
        if !(0.0..=1.0).contains(&p.above) || !(0.0..=1.0).contains(&p.below) || p.above >= p.below
        {
            return Err(format!(
                "the band is above {} and below {}: both in [0, 1], above less than below",
                p.above, p.below
            ));
        }
        if p.per_family == Some(0) || p.limit == Some(0) {
            return Err("per_family and limit keep at least one task".into());
        }
        Ok(())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Select {
    fn implementation(&self) -> String {
        format!("{SELECT} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params(call.params)?;
        let tasks = call.inputs["tasks"].first().ok_or("tasks is not bound")?;
        let collection = tasks_of(tasks).map_err(|e| e.to_string())?;
        let mut evidence: BTreeMap<String, Posterior> = BTreeMap::new();
        for view in &call.inputs["attempts"] {
            for trial in trials_of(view).map_err(|e| e.to_string())? {
                let posterior = evidence.entry(trial.task.clone()).or_default();
                if trial.verified_success() {
                    posterior.passes += 1.0;
                } else {
                    posterior.failures += 1.0;
                }
            }
        }
        // Every task with its counts, signal and whether the band keeps it.
        let mut candidates = Vec::new();
        let mut record = Vec::new();
        for task in &collection.tasks {
            let posterior = evidence.get(&task.id).copied().unwrap_or_default();
            let attempts = posterior.passes + posterior.failures;
            let rate = (attempts > 0.0).then(|| posterior.passes / attempts);
            let in_band = match rate {
                Some(rate) => {
                    rate > p.above && (rate < p.below || (p.keep_mastered && rate >= 1.0))
                }
                None => p.keep_unattempted,
            };
            let reason = match rate {
                None if !in_band => "no attempt was made at it".to_owned(),
                Some(rate) if !in_band => {
                    format!("pass rate {rate:.2} outside ({}, {})", p.above, p.below)
                }
                _ => String::new(),
            };
            if in_band {
                candidates.push((posterior.signal(), task));
            }
            record.push(json!({
                "task": task.id, "family": task.family, "passes": posterior.passes,
                "failures": posterior.failures, "signal": posterior.signal(), "reason": reason,
            }));
        }
        // The strongest signals first; ties by family and id, so the order is a function of the evidence alone.
        candidates.sort_by(|(a, ta), (b, tb)| {
            b.total_cmp(a)
                .then_with(|| ta.family.cmp(&tb.family))
                .then_with(|| ta.id.cmp(&tb.id))
        });
        let mut per_family: BTreeMap<Option<String>, usize> = BTreeMap::new();
        let mut kept = Vec::new();
        for (_, task) in candidates {
            if p.limit.is_some_and(|limit| kept.len() >= limit) {
                break;
            }
            let count = per_family.entry(task.family.clone()).or_default();
            if p.per_family.is_some_and(|cap| *count >= cap) {
                continue;
            }
            *count += 1;
            kept.push(task.id.clone());
        }
        for entry in &mut record {
            let id = entry["task"].as_str().unwrap_or_default().to_owned();
            let selected = kept.contains(&id);
            if !selected && entry["reason"] == "" {
                entry["reason"] = json!("over the family's or the total cap");
            }
            entry["selected"] = json!(selected);
        }
        for id in &kept {
            crate::tree::link_tree(&tasks.join(id), &call.out.join(id))
                .map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(&json!({ "selected": kept, "tasks": record }))
            .map_err(|e| e.to_string())?;
        std::fs::write(call.out.join(SELECTION_FILE), text + "\n").map_err(|e| e.to_string())?;
        if kept.is_empty() {
            return Ok(Outcome::Rejected(format!(
                "no task's pass rate is above {} and below {}",
                p.above, p.below
            )));
        }
        Ok(Outcome::Produced)
    }
}
