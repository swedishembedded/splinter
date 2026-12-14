// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements release decisions that hold every candidate
// model to the requirements its capability states, each with its evidence,
// for its clients. If your team needs expertise in acceptance criteria for
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A candidate judged against its capability's requirements, one by one,
//! each with the evaluation that measured it.
//!
//! | Requirement | Measured on | Met when |
//! |---|---|---|
//! | `acceptance.min_pass_rate` | every evaluation on its evaluation collections | the candidate's pass rate is at least the limit on each |
//! | `acceptance.min_difference` | the same evaluations | the candidate's pass rate minus its baseline's is at least the limit on each |
//! | `retention.max_drop` | every evaluation on its retention collections | the pass rate fell below the baseline's by no more than the limit on each |
//!
//! A requirement no evaluation measured is `unmeasured`, never met: a
//! candidate is accepted only on evidence. Only evaluations count; a
//! training stage's own accuracy on what it trained on is never read, so
//! it can never stand in for transfer. Both the release gate (`promotion`
//! with `capability:`) and `capability status` judge through [`judge`].

use serde::{Deserialize, Serialize};

use super::CapabilityFile;

/// What one evaluation measured of a candidate, as a requirement reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// The evaluation stage.
    pub stage: String,
    /// What it measured the candidate on: [`ON_EVALUATION`],
    /// [`ON_RETENTION`] or another kind, which no requirement reads.
    pub purpose: &'static str,
    /// The candidate's pass rate.
    pub candidate_pass_rate: Option<f64>,
    /// The candidate's pass rate minus its baseline's.
    pub difference: Option<f64>,
}

/// The purpose of an evaluation on the capability's evaluation collections.
pub const ON_EVALUATION: &str = "evaluation";
/// The purpose of an evaluation on the capability's retention collections.
pub const ON_RETENTION: &str = "retention";

/// Whether a requirement holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RequirementState {
    /// Every evaluation it reads meets it.
    Met,
    /// An evaluation it reads does not meet it.
    Failed,
    /// No evaluation measured it.
    Unmeasured,
}

/// The learning operation that answers a requirement not met.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NextStep {
    /// Evaluate the candidate on the collections the requirement reads.
    Evaluate,
    /// Teach it more: review and curate more attempts at its task
    /// collections, build a new dataset revision and train again.
    Teach,
    /// Keep what it knew: add its retention collections' material to the
    /// training data, or train it less far.
    Retain,
}

impl NextStep {
    /// The step in words, for a person.
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            Self::Evaluate => "evaluate the candidate on the collections this requirement reads",
            Self::Teach => {
                "curate more attempts at its task collections, build a new dataset revision and train again"
            }
            Self::Retain => {
                "add material of its retention collections to the dataset, or train less far, and train again"
            }
        }
    }
}

/// One requirement of a capability, judged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequirementEvidence {
    /// The requirement, as its capability file spells it
    /// (`acceptance.min_pass_rate`, `acceptance.min_difference`,
    /// `retention.max_drop`).
    pub requirement: String,
    /// The limit the capability states.
    pub limit: f64,
    /// Whether it holds.
    pub state: RequirementState,
    /// The value that decided: the worst one measured; absent when none
    /// was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<f64>,
    /// The evaluation stage that measured it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<String>,
    /// Why, in words.
    pub why: String,
    /// What to do next when it does not hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<NextStep>,
}

impl RequirementEvidence {
    /// Whether it holds.
    #[must_use]
    pub fn met(&self) -> bool {
        self.state == RequirementState::Met
    }
}

/// Every requirement `file` states, judged on `evaluations` (all of one
/// candidate). A capability that states none has none to judge.
#[must_use]
pub fn judge(file: &CapabilityFile, evaluations: &[Measured]) -> Vec<RequirementEvidence> {
    let mut out = Vec::new();
    if let Some(limit) = file.acceptance.min_pass_rate {
        out.push(least(
            "acceptance.min_pass_rate",
            limit,
            evaluations,
            ON_EVALUATION,
            |e| e.candidate_pass_rate,
            NextStep::Teach,
        ));
    }
    if let Some(limit) = file.acceptance.min_difference {
        out.push(least(
            "acceptance.min_difference",
            limit,
            evaluations,
            ON_EVALUATION,
            |e| e.difference,
            NextStep::Teach,
        ));
    }
    if let Some(retention) = &file.retention {
        let mut judged = least(
            "retention.max_drop",
            -retention.max_drop,
            evaluations,
            ON_RETENTION,
            |e| e.difference,
            NextStep::Retain,
        );
        judged.limit = retention.max_drop;
        judged.measured = judged.measured.map(|d| -d);
        judged.why = match judged.state {
            RequirementState::Met => format!(
                "the pass rate on its retention collections fell by at most {:.3}, within {}",
                judged.measured.unwrap_or_default().max(0.0),
                retention.max_drop
            ),
            RequirementState::Failed => format!(
                "{}: the pass rate on its retention collections fell by {:.3}, more than {}",
                judged.evaluation.as_deref().unwrap_or_default(),
                judged.measured.unwrap_or_default(),
                retention.max_drop
            ),
            RequirementState::Unmeasured => judged.why,
        };
        out.push(judged);
    }
    out
}

/// The requirement `name` that `value` be at least `limit` on every
/// evaluation of `purpose`.
fn least(
    name: &str,
    limit: f64,
    evaluations: &[Measured],
    purpose: &str,
    value: impl Fn(&Measured) -> Option<f64>,
    remedy: NextStep,
) -> RequirementEvidence {
    let read: Vec<&Measured> = evaluations
        .iter()
        .filter(|e| e.purpose == purpose)
        .collect();
    let unmeasured = |why: String| RequirementEvidence {
        requirement: name.to_owned(),
        limit,
        state: RequirementState::Unmeasured,
        measured: None,
        evaluation: None,
        why,
        next: Some(NextStep::Evaluate),
    };
    if read.is_empty() {
        return unmeasured(format!(
            "no evaluation on its {purpose} collections measured the candidate"
        ));
    }
    if let Some(e) = read.iter().find(|e| value(e).is_none()) {
        return unmeasured(format!("{} measured no value for it", e.stage));
    }
    let worst = read
        .iter()
        .map(|e| (value(e).unwrap_or_default(), e.stage.as_str()))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or((0.0, ""));
    let met = worst.0 >= limit;
    RequirementEvidence {
        requirement: name.to_owned(),
        limit,
        state: if met {
            RequirementState::Met
        } else {
            RequirementState::Failed
        },
        measured: Some(worst.0),
        evaluation: Some(worst.1.to_owned()),
        why: if met {
            format!("{}: {:.3}, at least {limit}", worst.1, worst.0)
        } else {
            format!("{}: {:.3}, below {limit}", worst.1, worst.0)
        },
        next: (!met).then_some(remedy),
    }
}

#[cfg(test)]
mod spec {
    use super::*;

    fn file(text: &str) -> CapabilityFile {
        serde_yaml::from_str(text).unwrap()
    }

    fn measured(purpose: &'static str, rate: Option<f64>, difference: Option<f64>) -> Measured {
        Measured {
            stage: format!("eval-{purpose}"),
            purpose,
            candidate_pass_rate: rate,
            difference,
        }
    }

    /// Each requirement is judged on its own evaluations, the worst value
    /// deciding; one nothing measured is unmeasured, never met.
    #[test]
    fn every_requirement_is_judged_on_its_own_evidence() {
        let capability = file(
            "schema: splinter.capability/v1\ndescription: d\nevaluations: [e.yaml]\n\
             acceptance: { min_pass_rate: 0.8, min_difference: 0.1 }\n\
             retention: { collections: [r.yaml], max_drop: 0.05 }\n",
        );
        let judged = judge(
            &capability,
            &[
                measured(ON_EVALUATION, Some(0.75), Some(0.5)),
                measured("transfer", Some(0.1), Some(-0.9)),
            ],
        );
        let states: Vec<(&str, RequirementState)> = judged
            .iter()
            .map(|r| (r.requirement.as_str(), r.state))
            .collect();
        assert_eq!(
            states,
            [
                ("acceptance.min_pass_rate", RequirementState::Failed),
                ("acceptance.min_difference", RequirementState::Met),
                ("retention.max_drop", RequirementState::Unmeasured),
            ]
        );
        assert_eq!(judged[0].measured, Some(0.75));
        assert_eq!(judged[0].next, Some(NextStep::Teach));
        assert_eq!(judged[2].next, Some(NextStep::Evaluate));

        let dropped = judge(
            &capability,
            &[
                measured(ON_EVALUATION, Some(0.9), Some(0.5)),
                measured(ON_RETENTION, Some(0.5), Some(-0.25)),
            ],
        );
        assert!(dropped[..2].iter().all(RequirementEvidence::met));
        assert_eq!(dropped[2].state, RequirementState::Failed);
        assert_eq!(dropped[2].measured, Some(0.25));
        assert_eq!(dropped[2].next, Some(NextStep::Retain));
        assert!(
            dropped[2].why.contains("more than 0.05"),
            "{}",
            dropped[2].why
        );
    }
}
