// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations that decide, before anything is
// asked, which questions a grader can settle, for its clients. If your team
// needs expertise in exams whose grading is measured before it is trusted,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! `task.gradable`: the tasks of a collection that an exam can grade.
//!
//! A task is first left out when no answer to it could be graded, decided
//! from the task and its kind alone: its kind needs what only a run has
//! (other answers to compare, a workspace), or a code verifier of its kind
//! cannot read its reference (a final-number kind whose reference is "11
//! galleries"), so it would abstain identically in every arm. Of the rest, a task whose kind names a verifier other than a judge is graded by code,
//! which may abstain on an answer but can decide. A task whose kind is graded
//! by a judge alone has no deciding verifier unless the judge's calibration
//! reaches `min_precision` on passes and on fails; where it does not, an exam
//! that kept the task would be decided by the answers the judge happened to
//! condemn, and left to the briefer arm. Such a task is listed as ungradable
//! among the rejected items and left out up front, decided from the
//! calibration and the task's kind and never from an outcome.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::experience::Task;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{Item, ItemIndex, Rejection, ITEMS_FILE};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_eval::verifiers::calibration::DEFAULT_MIN_PRECISION;
use splinter_knowledge::tasks::VerifierKind;

use super::grading::{item_kind, ungradable, JUDGE_ALONE};
use super::TASK_FILE;
use crate::collection_ops::link;
use crate::execute::{write_json, Call, Execute, Outcome};
use crate::judge_ops::{read_calibration, CALIBRATION_FILE, UNCALIBRATED_FILE};
use crate::knowledge_ops::read_index;
use crate::registry::{params, Contract, OperationSpec};

/// `task.gradable`.
pub const GRADABLE: &str = "task.gradable";

fn min_precision() -> f64 {
    DEFAULT_MIN_PRECISION
}

/// `task.gradable`'s parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GradableParams {
    /// The precision a judge needs on its passes and on its fails to be a
    /// verifier that decides.
    #[serde(default = "min_precision")]
    pub min_precision: f64,
}

/// The `task.gradable` operation.
pub struct Gradable;

impl OperationSpec for Gradable {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: GRADABLE,
            revision: 1,
            summary:
                "the tasks an exam can grade: those code decides, and those a judge decides where \
                it is precise on passes and on fails",
            inputs: vec![
                Port::new("tasks", ArtifactKind::Files),
                Port::new("calibration", ArtifactKind::Files).optional(),
            ],
            output: Port::new("tasks", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<GradableParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = params::<GradableParams>(value)?;
        if !(0.0..=1.0).contains(&p.min_precision) {
            return Err(format!(
                "min_precision {} is not in [0, 1]",
                p.min_precision
            ));
        }
        Ok(())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// Whether the judge the calibration `view` measured decides: it is precise
/// enough on passes and on fails, and says why it is not otherwise. A
/// calibration the run left out, or none bound, measured no judge.
fn judge_decides(view: Option<&std::path::Path>, min: f64) -> Result<(), String> {
    let Some(view) = view else {
        return Err("no calibration is bound".into());
    };
    if view.join(UNCALIBRATED_FILE).is_file() && !view.join(CALIBRATION_FILE).is_file() {
        return Err("the judge was not calibrated".into());
    }
    let calibration = read_calibration(view)?;
    let measured =
        |precision: Option<f64>| precision.map_or("unmeasured".to_owned(), |p| format!("{p:.2}"));
    let precise = |precision: Option<f64>| precision.is_some_and(|p| p >= min);
    if precise(calibration.precision_pass) && precise(calibration.precision_fail) {
        Ok(())
    } else {
        Err(format!(
            "the judge's precision is {} on passes and {} on fails, and {min:.2} is needed on both",
            measured(calibration.precision_pass),
            measured(calibration.precision_fail)
        ))
    }
}

/// What the stage kept and left out, with the reasons and how many tasks each
/// applied to: the exam is narrowed to what a verifier can decide, and the
/// run says by how much.
fn narrowing(kept: usize, left_out: &[String]) -> String {
    let mut reasons: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for reason in left_out {
        *reasons.entry(reason).or_default() += 1;
    }
    let mut report = format!(
        "# Gradable tasks\n\nkept {kept} of {}; left out {}.\n",
        kept + left_out.len(),
        left_out.len()
    );
    for (reason, count) in reasons {
        report.push_str(&format!("\n- {count} tasks: {reason}"));
    }
    report.push('\n');
    report
}

impl Execute for Gradable {
    fn implementation(&self) -> String {
        format!("{GRADABLE} 3")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params::<GradableParams>(call.params)?;
        let view = call
            .inputs
            .get("tasks")
            .and_then(|v| v.first())
            .ok_or("tasks is not bound")?;
        let judge = judge_decides(
            call.inputs
                .get("calibration")
                .and_then(|v| v.first())
                .map(std::path::PathBuf::as_path),
            p.min_precision,
        );
        let (mut items, mut rejected) = (Vec::new(), Vec::new());
        let mut left_out: Vec<String> = Vec::new();
        let index = read_index(view)?;
        rejected.extend(index.rejected);
        for item in index.items {
            let dir = view.join(&item.path);
            let path = dir.join(TASK_FILE);
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let task: Task =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let kind = item_kind(&dir, &task).map_err(|e| format!("{}: {e}", item.id))?;
            if let Some(why) = ungradable(&kind, &task) {
                let reason = format!("ungradable: {why}");
                left_out.push(reason.clone());
                rejected.push(Rejection {
                    id: item.id,
                    reason,
                });
                continue;
            }
            let decided_by_code = kind.verifiers.iter().any(|v| *v != VerifierKind::Judged);
            match (&judge, decided_by_code) {
                (_, true) | (Ok(()), false) => {
                    link(&dir, &call.out.join(&item.id))?;
                    items.push(Item {
                        path: item.id.clone(),
                        id: item.id,
                    });
                }
                (Err(why), false) => {
                    let reason = format!(
                        "ungradable: its kind {} {JUDGE_ALONE}, and {why}",
                        kind.name
                    );
                    left_out.push(reason.clone());
                    rejected.push(Rejection {
                        id: item.id,
                        reason,
                    });
                }
            }
        }
        let kept = items.len();
        write_json(
            &call.out.join(ITEMS_FILE),
            &ItemIndex::new(items, rejected).map_err(|e| e.to_string())?,
        )?;
        std::fs::write(call.out.join("report.md"), narrowing(kept, &left_out))
            .map_err(|e| format!("report.md: {e}"))?;
        Ok(Outcome::Produced)
    }
}
