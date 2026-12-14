// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A curation policy (`splinter.curation-policy/v1`, versioned YAML under
//! `policies/`): what a trajectory must be to be admitted, the rules for
//! its messages, the grades it needs, the decision model's role and brief,
//! when a person must review, the decision quality the model must be
//! measured at before its proposals stand without a person, and how many
//! curation examples the model is shown.
//!
//! ```yaml
//! schema: splinter.curation-policy/v1
//! name: vim-sft
//! version: 1
//! objectives: [sft]
//! admission:
//!   verified: true                  # the verifier must have passed it
//!   evidence: [original, verified-derived]
//!   exclude_intervened: false       # a trajectory a person took part in may be admitted
//! grading: { policy: careful, minimum: { tool-use: 0 } }
//! rules: |
//!   A failed tool call the agent recovered from is context only.
//! model: curator
//! review: { always: false }
//! calibration:
//!   min_labelled: 20
//!   max_false_acceptance: 0.2       # the upper end of its Wilson interval
//!   max_false_rejection: 0.3
//!   min_admission_agreement: 0.7    # the lower end of its Wilson interval
//!   min_disposition_agreement: 0.5
//! examples: 20
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::{digest_of, Digest};
use splinter_data::Objective;

use super::grading::PolicyRef;
use crate::refine::EvidenceClass;

/// The schema of a curation policy.
pub const CURATION_POLICY_SCHEMA: &str = "splinter.curation-policy/v1";

/// The curation examples a decision model is shown unless the policy says.
pub const DEFAULT_EXAMPLES: usize = 20;

fn default_examples() -> usize {
    DEFAULT_EXAMPLES
}

fn default_evidence() -> Vec<EvidenceClass> {
    EvidenceClass::DEFAULT_ADMITTED.to_vec()
}

/// What a trajectory must be to be admitted; a proposal to approve one
/// that is not is refused.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Admission {
    /// Whether the verifier must have passed it.
    #[serde(default)]
    pub verified: bool,
    /// The evidence classes admitted.
    #[serde(default = "default_evidence")]
    pub evidence: Vec<EvidenceClass>,
    /// Whether a trajectory a person took part in is excluded.
    #[serde(default)]
    pub exclude_intervened: bool,
}

impl Default for Admission {
    fn default() -> Self {
        Self {
            verified: false,
            evidence: default_evidence(),
            exclude_intervened: false,
        }
    }
}

/// The grades a trajectory needs to be admitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradingRequirement {
    /// The grading policy, by name (`policies/NAME.yaml`).
    pub policy: String,
    /// The least score of each criterion named.
    #[serde(default)]
    pub minimum: BTreeMap<String, f64>,
    /// The most of each criterion named whose value is a count where fewer
    /// is better (failed calls, repeated actions, tokens).
    #[serde(default)]
    pub at_most: BTreeMap<String, f64>,
}

/// When a person must review a proposal, beside the model's own request
/// and a calibration below the criteria.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewRule {
    /// Every proposal.
    #[serde(default)]
    pub always: bool,
}

/// The decision quality a model must be measured at, on a labelled
/// collection apart from its examples, before a proposal stands without a
/// person. Each bound is held against the conservative end of the
/// measure's Wilson interval ([`splinter_eval::pilot::Share::wilson`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationCriteria {
    /// The fewest labelled trajectories a calibration rests on.
    pub min_labelled: usize,
    /// The most false acceptance: approvals of what a person rejected.
    pub max_false_acceptance: f64,
    /// The most false rejection: rejections of what a person approved.
    pub max_false_rejection: f64,
    /// The least agreement on admission.
    pub min_admission_agreement: f64,
    /// The least agreement on message dispositions; none when the policy
    /// holds the model to none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_disposition_agreement: Option<f64>,
}

/// A curation policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurationPolicy {
    /// Always [`CURATION_POLICY_SCHEMA`].
    pub schema: String,
    /// Its name.
    pub name: String,
    /// Its version, raised by whoever changes it.
    pub version: u32,
    /// The objectives a trajectory may be admitted for.
    pub objectives: Vec<Objective>,
    /// What a trajectory must be to be admitted.
    #[serde(default)]
    pub admission: Admission,
    /// The grades it needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grading: Option<GradingRequirement>,
    /// The rules for messages and admission, in words, given to the model.
    #[serde(default)]
    pub rules: String,
    /// The decision model's role.
    pub model: String,
    /// What the model is told before the rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    /// When a person must review.
    #[serde(default)]
    pub review: ReviewRule,
    /// The decision quality the model must be measured at.
    pub calibration: CalibrationCriteria,
    /// How many curation examples the model is shown, the latest first.
    #[serde(default = "default_examples")]
    pub examples: usize,
}

impl CurationPolicy {
    /// The policy `text` (YAML) holds.
    ///
    /// # Errors
    /// It does not parse, or every problem [`CurationPolicy::problems`]
    /// finds.
    pub fn parse(text: &str) -> Result<Self, Vec<String>> {
        let policy: Self = serde_yaml::from_str(text).map_err(|e| vec![e.to_string()])?;
        let problems = policy.problems();
        if problems.is_empty() {
            Ok(policy)
        } else {
            Err(problems)
        }
    }

    /// What is wrong with it, every problem named.
    #[must_use]
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != CURATION_POLICY_SCHEMA {
            out.push(format!(
                "schema {} is not {CURATION_POLICY_SCHEMA}",
                self.schema
            ));
        }
        if self.name.trim().is_empty() {
            out.push("a curation policy has a name".into());
        }
        if self.version == 0 {
            out.push("versions count from 1".into());
        }
        if self.objectives.is_empty() {
            out.push("a curation policy admits for at least one objective".into());
        }
        if self.model.trim().is_empty() {
            out.push("a curation policy names its decision model's role".into());
        }
        if self.admission.evidence.is_empty() {
            out.push("admission names at least one evidence class".into());
        }
        let c = &self.calibration;
        let shares = [
            ("max_false_acceptance", Some(c.max_false_acceptance)),
            ("max_false_rejection", Some(c.max_false_rejection)),
            ("min_admission_agreement", Some(c.min_admission_agreement)),
            ("min_disposition_agreement", c.min_disposition_agreement),
        ];
        for (name, value) in shares {
            if let Some(v) = value.filter(|v| !(0.0..=1.0).contains(v)) {
                out.push(format!("calibration.{name} {v} is not a share in [0, 1]"));
            }
        }
        if c.min_labelled == 0 {
            out.push("calibration.min_labelled is at least 1".into());
        }
        if let Some(grading) = &self.grading {
            if grading.policy.trim().is_empty() {
                out.push("grading names its grading policy".into());
            }
        }
        out
    }

    /// Its digest, as read.
    #[must_use]
    pub fn digest(&self) -> Digest {
        digest_of(self)
    }

    /// How a proposal names it.
    #[must_use]
    pub fn reference(&self) -> PolicyRef {
        PolicyRef {
            name: self.name.clone(),
            version: self.version,
            digest: self.digest(),
        }
    }

    /// Whether every objective it admits for supervises messages, so a
    /// proposal may set a message to be supervised.
    #[must_use]
    pub fn supervises_messages(objectives: &[Objective]) -> bool {
        !objectives.is_empty()
            && objectives
                .iter()
                .all(|o| matches!(o, Objective::Sft | Objective::PolicyGradient))
    }

    /// What the decision model is told: the instruction, the objectives and
    /// the rules.
    #[must_use]
    pub fn brief(&self) -> String {
        let mut out = self.instruction.clone().unwrap_or_else(|| {
            "Decide whether this recorded agent trajectory is admitted as training material, \
             for which objectives, and what each message that should not be trained on as \
             recorded becomes. Decide only what the policy asks; state a reason for each \
             decision, and ask for a person whenever you are unsure."
                .to_owned()
        });
        let objectives: Vec<String> = self
            .objectives
            .iter()
            .map(|o| {
                serde_json::to_value(o).map_or_else(
                    |_| String::new(),
                    |v| v.as_str().unwrap_or_default().to_owned(),
                )
            })
            .collect();
        out.push_str(&format!("\n\nObjectives: {}.", objectives.join(", ")));
        if self.admission.verified {
            out.push_str("\nOnly a trajectory the verifier passed may be approved.");
        }
        if self.admission.exclude_intervened {
            out.push_str("\nA trajectory a person took part in is rejected.");
        }
        if !self.rules.trim().is_empty() {
            out.push_str(&format!("\n\nRules:\n{}", self.rules.trim_end()));
        }
        out
    }
}

/// The file of the policy `name` of `project`: `policies/NAME.yaml`, or
/// `name` itself when it is a path that names a file.
#[must_use]
pub fn policy_path(project: &Path, name: &str) -> PathBuf {
    let given = project.join(name);
    if name.ends_with(".yaml") || name.contains('/') {
        given
    } else {
        project
            .join(super::POLICIES_DIR)
            .join(format!("{name}.yaml"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const POLICY: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
admission: { verified: true }
model: curator
calibration: { min_labelled: 10, max_false_acceptance: 0.3, max_false_rejection: 0.3, min_admission_agreement: 0.7 }
";

    #[test]
    fn a_policy_is_read_with_its_defaults_and_every_problem_is_named() {
        let policy = CurationPolicy::parse(POLICY).unwrap();
        assert_eq!(policy.examples, DEFAULT_EXAMPLES);
        assert_eq!(
            policy.admission.evidence,
            EvidenceClass::DEFAULT_ADMITTED.to_vec()
        );
        assert!(policy.brief().contains("Objectives: sft."));
        let broken = POLICY
            .replace("objectives: [sft]", "objectives: []")
            .replace("max_false_acceptance: 0.3", "max_false_acceptance: 3")
            .replace("min_labelled: 10", "min_labelled: 0");
        assert_eq!(CurationPolicy::parse(&broken).unwrap_err().len(), 3);
        assert!(CurationPolicy::parse(
            &POLICY.replace("model: curator", "model: curator\nrun: ls")
        )
        .is_err());
        assert!(CurationPolicy::supervises_messages(&[Objective::Sft]));
        assert!(!CurationPolicy::supervises_messages(&[
            Objective::Sft,
            Objective::Reward
        ]));
    }
}
