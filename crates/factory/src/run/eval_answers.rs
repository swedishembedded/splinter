// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations of what a model learned from
// documents that cannot be flattered by questions it never answered, for its
// clients. If your team needs expertise in measuring knowledge acquisition
// fairly, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `evaluation.paired`: a candidate's answers to a collection of closed-book
//! tasks against the base's answers to the same tasks.
//!
//! Both arms are the products of `answer.collect` run over one collection of
//! tasks, the candidate's bound to the candidate it answers as. A slot is a
//! task and an attempt of it; a slot is counted in an arm when the arm
//! answered it and the verdicts on the answer reach a decision
//! ([`splinter_store::decision::reward`]). The decision is the one
//! [`super::eval::decide_slots`] makes for every evaluation, the exact
//! one-sided paired sign test over the slots both arms counted, at `alpha`
//! divided among the comparisons: a slot only one arm holds, or one an arm
//! could not decide, leaves the evaluation inconclusive rather than
//! counting for or against the candidate.
//!
//! The product is the [`EvalResult`] an `evaluation` writes (`result.json`,
//! `report.md`), so `promotion` reads its purpose, its decision and its
//! statistics as it reads any evaluation's, and `slots.jsonl`, which holds
//! every slot's outcome in both arms.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use schemars::schema_for;
use serde_json::{json, Value};
use splinter_core::digest::digest_of;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_core::factory::product::{ArmResult, EvalResult, EVAL_SCHEMA};
use splinter_store::decision::reward;

use super::eval::{decide_slots, report};
use super::training::candidate_of;
use crate::execute::{Call, Execute, Outcome};
use crate::knowledge_ops::{read_index, write};
use crate::ops::{params, PairedParams};
use crate::registry::OperationSpec;
use crate::task_ops::read_attempts;

/// `evaluation.paired`.
pub const PAIRED: &str = "evaluation.paired";

/// The product's evaluation result, which `promotion` reads.
const RESULT_FILE: &str = super::eval::RESULT_FILE;

/// Each slot beside what each arm made of it.
const SLOTS_FILE: &str = "slots.jsonl";

/// The `evaluation.paired` operation.
pub struct Paired;

fn port(name: &str, kind: ArtifactKind) -> Port {
    Port {
        name: name.into(),
        kind,
        many: false,
        optional: false,
    }
}

impl OperationSpec for Paired {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: PAIRED.into(),
            revision: 1,
            summary: "a candidate's answers against the base's answers to the same tasks, \
                      decided by the paired sign test"
                .into(),
            inputs: vec![
                port("candidate", ArtifactKind::Model),
                port("baseline", ArtifactKind::Files),
                port("answers", ArtifactKind::Files),
            ],
            outputs: vec![port("evaluation", ArtifactKind::Evaluation)],
            parameters: serde_json::to_value(schema_for!(PairedParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p: PairedParams = params(value)?;
        if !(p.decision.alpha > 0.0 && p.decision.alpha < 0.5) {
            return Err(format!("alpha {} is not in (0, 0.5)", p.decision.alpha));
        }
        if !(0.0..=1.0).contains(&p.decision.min_difference) {
            return Err("min_difference is a share of the slots, between 0 and 1".into());
        }
        if p.comparisons == Some(0) {
            return Err("comparisons is at least 1".into());
        }
        Ok(())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// What an arm made of each slot, by task and attempt: `Some(passed)` where
/// the verdicts on its answer decide, `None` where they do not.
type Arm = BTreeMap<(String, usize), Option<bool>>;

/// The slots of the answers collection at `view`.
fn arm_of(view: &Path) -> Result<Arm, String> {
    let mut arm = Arm::new();
    for item in read_index(view)?.items {
        for attempt in read_attempts(&view.join(&item.path))? {
            let passed = reward(&attempt.notes).map(|r| r > 0.0);
            arm.insert((item.id.clone(), attempt.number), passed);
        }
    }
    Ok(arm)
}

/// The arm as a result: every slot a trial, those decided counted.
fn arm_result(arm: &str, model: &str, slots: &Arm) -> ArmResult {
    let counted = slots.values().flatten().count() as u64;
    let passed = slots.values().flatten().filter(|p| **p).count() as u64;
    let trials = slots.len() as u64;
    ArmResult {
        arm: arm.into(),
        model: model.into(),
        trials,
        counted,
        passed,
        pass_rate: (counted > 0).then(|| passed as f64 / counted as f64),
        pass_rate_of_trials: (trials > 0).then(|| passed as f64 / trials as f64),
        trials_product: digest_of(&slots.iter().collect::<Vec<_>>()),
    }
}

impl Execute for Paired {
    fn implementation(&self) -> String {
        format!("{PAIRED} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: PairedParams = params(call.params)?;
        let one = |port: &str| {
            call.inputs
                .get(port)
                .and_then(|v| v.first())
                .ok_or_else(|| format!("{port} is not bound"))
        };
        let candidate = candidate_of(one("candidate")?).map_err(|e| e.to_string())?;
        let baseline = arm_of(one("baseline")?)?;
        let answered = arm_of(one("answers")?)?;
        let slots: BTreeSet<&(String, usize)> = baseline.keys().chain(answered.keys()).collect();
        let outcome = |arm: &Arm, slot: &(String, usize)| arm.get(slot).copied().flatten();
        let alpha = p.decision.alpha / f64::from(p.comparisons.unwrap_or(1));
        let (decision, statistics) = decide_slots(
            slots
                .iter()
                .map(|slot| (outcome(&baseline, slot), outcome(&answered, slot))),
            alpha,
            p.decision.min_difference,
        );
        let served = candidate
            .served_as
            .clone()
            .unwrap_or_else(|| candidate.name.clone());
        let result = EvalResult {
            schema: EVAL_SCHEMA.into(),
            plan: digest_of(&p),
            protected: false,
            name: candidate.name.clone(),
            baseline: Some(arm_result("baseline", &candidate.base, &baseline)),
            candidate: Some(arm_result(&candidate.name, &served, &answered)),
            decision,
            statistics,
            signature: None,
        };
        write(&call.out.join(RESULT_FILE), &result)?;
        std::fs::write(call.out.join("report.md"), report::report(&result))
            .map_err(|e| format!("report.md: {e}"))?;
        let lines: Vec<String> = slots
            .iter()
            .map(|slot| {
                json!({
                    "task": slot.0, "attempt": slot.1,
                    "baseline": baseline.get(slot).copied(), "candidate": answered.get(slot).copied(),
                })
                .to_string()
            })
            .collect();
        std::fs::write(call.out.join(SLOTS_FILE), lines.join("\n") + "\n")
            .map_err(|e| format!("{SLOTS_FILE}: {e}"))?;
        Ok(Outcome::Produced)
    }
}
