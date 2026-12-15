// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from how customers
// judged an agent's work, for its clients. If your team needs expertise in
// turning verification results and review feedback into training signal,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What a host recorded about how an execution turned out, read as
//! annotations.
//!
//! A host that runs an agent for a customer keeps, per execution, one
//! directory of records beside the trajectory:
//!
//! | file | what it is | read as |
//! |---|---|---|
//! | `trajectory.json` | the ATIF session | the experiences |
//! | `summary.json` | the run's finish summary: plan digest, steps, each gate's last verdict | the verification verdict |
//! | `feedback.json` | the customer's review: accepted or rejected, by whom, why, and corrections by step | the acceptance verdict and correction labels |
//! | `trace.jsonl`, `audit.jsonl` | the run's trace and audit log | their SHA-256, cited by the verification verdict |
//!
//! `summary.json`:
//!
//! ```json
//! {"plan_digest": "ab12...", "bundle_digest": "cd34...", "steps": 7,
//!  "gates": [{"gate": "tests", "task": "fix", "passed": true, "kind": "passed",
//!             "exit_code": 0, "evaluations": 2}]}
//! ```
//!
//! `feedback.json`:
//!
//! ```json
//! {"decision": "rejected", "by": "person", "reason": "the totals do not add up",
//!  "corrections": [{"step": 4, "correction": "Sum the net amounts, not the gross."}]}
//! ```
//!
//! Verification and acceptance are two judgements by two producers, never
//! merged: the gates say whether the work executed and checked, the
//! customer whether it was what they wanted. A decision the review period
//! made (`by: review_period`) is no one's judgement and reads as an
//! abstention. Fields this reader does not know are ignored; a value it
//! does not define is refused.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::annotation::{AnnotationBody, Label, Outcome, Strength};
use crate::digest::Digest;

/// The trajectory's name in an execution directory.
pub const TRAJECTORY_FILE: &str = "trajectory.json";
/// The finish summary's name in an execution directory.
pub const SUMMARY_FILE: &str = "summary.json";
/// The review's name in an execution directory.
pub const FEEDBACK_FILE: &str = "feedback.json";
/// The run's other records, cited by digest and not interpreted.
pub const RUN_RECORDS: [&str; 2] = ["trace.jsonl", "audit.jsonl"];
/// Who states the verification verdict.
pub const VERIFICATION_PRODUCER: &str = "host/verification";
/// Who states the acceptance verdict.
pub const ACCEPTANCE_PRODUCER: &str = "host/acceptance";
/// Who states a correction's step label.
pub const CORRECTION_PRODUCER: &str = "host/correction";
/// The longest reason or correction text kept, in bytes.
pub const MAX_TEXT_BYTES: usize = 16 * 1024;

/// One gate's last evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateResult {
    /// The gate's name in the workflow.
    pub gate: String,
    /// The task it checks; none for a success check of the whole run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// Whether its last evaluation passed.
    pub passed: bool,
    /// `passed`, `failed`, `timeout` or `exec_error`.
    pub kind: String,
    /// The command's exit code, when it exited.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i64>,
    /// How many times it was evaluated.
    pub evaluations: u64,
}

/// The run's finish summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunSummary {
    /// The compiled plan's digest.
    pub plan_digest: String,
    /// The harness bundle's digest, when there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_digest: Option<String>,
    /// Step executions.
    pub steps: u64,
    /// Every gate the run evaluated.
    #[serde(default)]
    pub gates: Vec<GateResult>,
}

impl RunSummary {
    /// The verification verdict: a pass when every gate's last evaluation
    /// passed, a fail when one did not, no judgement when there was no
    /// gate. `records` is the digest of each run record that was present.
    #[must_use]
    pub fn verdict(&self, records: &BTreeMap<String, Digest>) -> AnnotationBody {
        let outcome = if self.gates.is_empty() {
            Outcome::Abstain
        } else if self.gates.iter().all(|g| g.passed) {
            Outcome::Pass
        } else {
            Outcome::Fail
        };
        AnnotationBody::Verdict {
            outcome,
            strength: Strength::Executable,
            evidence: json!({
                "plan_digest": self.plan_digest,
                "bundle_digest": self.bundle_digest,
                "steps": self.steps,
                "gates": self.gates,
                "records": records,
            }),
        }
    }
}

/// What the customer decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// The work was accepted.
    Accepted,
    /// The work was rejected.
    Rejected,
}

/// Who decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecidedBy {
    /// A person reviewed it.
    Person,
    /// Nobody did before the published review period ended.
    ReviewPeriod,
}

/// A step the customer said should have been otherwise, and what instead.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Correction {
    /// The ATIF `step_id` corrected.
    pub step: u64,
    /// What should have been done or said.
    pub correction: String,
}

/// The customer's review of one execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Feedback {
    /// Accepted or rejected.
    pub decision: Decision,
    /// By a person or by the review period.
    pub by: DecidedBy,
    /// Why, in the customer's words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Corrections by step.
    #[serde(default)]
    pub corrections: Vec<Correction>,
}

impl Feedback {
    /// Refuses a review that cannot be read as stated: a decision of the
    /// review period that carries a reason or corrections (nobody gave
    /// them), an empty correction, or a text longer than
    /// [`MAX_TEXT_BYTES`].
    pub fn validate(&self) -> Result<(), String> {
        if self.by == DecidedBy::ReviewPeriod
            && (self.reason.is_some() || !self.corrections.is_empty())
        {
            return Err("a decision of the review period carries no reason or correction".into());
        }
        let long = |text: &str| text.len() > MAX_TEXT_BYTES;
        if self.reason.as_deref().is_some_and(long) {
            return Err(format!("the reason is longer than {MAX_TEXT_BYTES} bytes"));
        }
        for c in &self.corrections {
            if c.correction.trim().is_empty() {
                return Err(format!("the correction of step {} is empty", c.step));
            }
            if long(&c.correction) {
                return Err(format!(
                    "the correction of step {} is longer than {MAX_TEXT_BYTES} bytes",
                    c.step
                ));
            }
        }
        Ok(())
    }

    /// The acceptance verdict: a person's acceptance passes, a rejection
    /// fails, the review period's decision abstains.
    #[must_use]
    pub fn verdict(&self) -> AnnotationBody {
        let outcome = match (self.by, self.decision) {
            (DecidedBy::ReviewPeriod, _) => Outcome::Abstain,
            (DecidedBy::Person, Decision::Accepted) => Outcome::Pass,
            (DecidedBy::Person, Decision::Rejected) => Outcome::Fail,
        };
        AnnotationBody::Verdict {
            outcome,
            strength: Strength::Judged,
            evidence: json!({
                "decision": self.decision,
                "by": self.by,
                "reason": self.reason,
            }),
        }
    }

    /// The step label of each correction: the corrected step hurt, with what
    /// should have happened as its evidence.
    #[must_use]
    pub fn correction_labels(&self) -> Vec<AnnotationBody> {
        self.corrections
            .iter()
            .map(|c| AnnotationBody::StepLabel {
                step: c.step,
                label: Label::Bad,
                evidence: json!({ "reason": "corrected", "correction": c.correction }),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn outcome_of(body: &AnnotationBody) -> Outcome {
        match body {
            AnnotationBody::Verdict { outcome, .. } => *outcome,
            other => panic!("not a verdict: {other:?}"),
        }
    }

    fn summary(gates: Value) -> RunSummary {
        serde_json::from_value(json!({"plan_digest": "p", "steps": 3, "gates": gates,
                                      "records": [{"path": "trace.jsonl", "uri": "u"}]}))
        .unwrap()
    }

    #[test]
    fn gates_decide_verification_and_no_gate_is_no_judgement() {
        let gate = |passed| json!({"gate": "g", "passed": passed, "kind": "k", "evaluations": 1});
        let none = BTreeMap::new();
        assert_eq!(
            outcome_of(&summary(json!([gate(true)])).verdict(&none)),
            Outcome::Pass
        );
        assert_eq!(
            outcome_of(&summary(json!([gate(true), gate(false)])).verdict(&none)),
            Outcome::Fail
        );
        assert_eq!(
            outcome_of(&summary(json!([])).verdict(&none)),
            Outcome::Abstain
        );
    }

    #[test]
    fn acceptance_is_a_persons_judgement_and_the_review_period_judges_nothing() {
        let review = |v: Value| serde_json::from_value::<Feedback>(v).unwrap();
        let rejected = review(
            json!({"decision": "rejected", "by": "person", "reason": "wrong",
                                     "corrections": [{"step": 4, "correction": "Sum net."}]}),
        );
        rejected.validate().unwrap();
        assert_eq!(outcome_of(&rejected.verdict()), Outcome::Fail);
        assert!(matches!(
            rejected.correction_labels()[..],
            [AnnotationBody::StepLabel {
                step: 4,
                label: Label::Bad,
                ..
            }]
        ));
        let accepted = review(json!({"decision": "accepted", "by": "person"}));
        assert_eq!(outcome_of(&accepted.verdict()), Outcome::Pass);
        let lapsed = review(json!({"decision": "accepted", "by": "review_period"}));
        assert_eq!(outcome_of(&lapsed.verdict()), Outcome::Abstain);

        for bad in [
            json!({"decision": "accepted", "by": "review_period", "reason": "x"}),
            json!({"decision": "rejected", "by": "person", "corrections": [{"step": 1, "correction": " "}]}),
        ] {
            assert!(review(bad.clone()).validate().is_err(), "{bad}");
        }
        assert!(
            serde_json::from_value::<Feedback>(json!({"decision": "maybe", "by": "person"}))
                .is_err()
        );
    }
}
