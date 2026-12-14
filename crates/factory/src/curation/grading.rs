// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements grading of agent trajectories by criteria
// people state, measured by code where code can and by a schema-bound model
// elsewhere, for its clients. If your team needs expertise in evaluating
// agent behaviour beyond pass and fail, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Grading a trajectory: how good its actions were, apart from whether the
//! verifier passed the task.
//!
//! A grading policy (`splinter.grading-policy/v1`, versioned YAML under
//! `policies/`) lists criteria, each graded by one of: the `verifier`
//! (correctness alone: its verdict, 1 or 0), `code` (a [`Measure`] of the
//! trajectory, the measured value itself) or the `model` (a score on the
//! policy's scale with the evidence for it, from the role the policy
//! names, every answer checked against [`GradingPolicy::output_schema`]).
//!
//! A grade (`splinter.grade/v1`) is appended to `curation/grades.jsonl`
//! with the policy's name, version and digest, who graded (code, a model
//! by role and identity, or a person) and the digest of what was graded; a
//! changed policy writes new grades beside the old ones. A person's grades
//! are kept apart from the model's, and [`disagreements`] reads where the
//! two differ by more than the policy's tolerance.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::digest::{digest_of, Digest};

use super::item::CurationItem;
use crate::project_records::{self, RecordError};
use crate::refine::TrialName;

/// The schema of a grading policy.
pub const GRADING_POLICY_SCHEMA: &str = "splinter.grading-policy/v1";
/// The schema of a grade.
pub const GRADE_SCHEMA: &str = "splinter.grade/v1";

/// What a criterion judges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CriterionKind {
    /// Whether the task was done.
    Correctness,
    /// Whether tools were used well.
    ToolUse,
    /// How much it took.
    Efficiency,
    /// Whether it recovered from its mistakes.
    Recovery,
    /// Whether it followed its instructions.
    InstructionCompliance,
    /// Whether it worked without a person's help.
    Independence,
    /// How good what it produced is.
    OutputQuality,
    /// Whether it is fit to train on.
    TrainingSuitability,
}

impl CriterionKind {
    /// The criterion as a policy and a grade name it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Correctness => "correctness",
            Self::ToolUse => "tool-use",
            Self::Efficiency => "efficiency",
            Self::Recovery => "recovery",
            Self::InstructionCompliance => "instruction-compliance",
            Self::Independence => "independence",
            Self::OutputQuality => "output-quality",
            Self::TrainingSuitability => "training-suitability",
        }
    }
}

/// Who grades a criterion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum By {
    /// The task's verifier (correctness only).
    Verifier,
    /// Code, by a [`Measure`].
    Code,
    /// The policy's model role.
    Model,
    /// A person.
    Person,
}

/// What code measures of a trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Measure {
    /// Tool calls made.
    ToolCalls,
    /// Tool calls that failed.
    FailedCalls,
    /// Tool calls repeating an earlier one.
    RepeatedActions,
    /// Tokens spent.
    Tokens,
    /// Seconds taken.
    DurationSeconds,
    /// Whether a person took part (1) or not (0).
    Intervened,
}

/// One criterion of a policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    /// What it judges.
    pub criterion: CriterionKind,
    /// Who grades it (`person` is not a policy's to state).
    pub by: By,
    /// What code measures, for `by: code`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure: Option<Measure>,
    /// What the model is told to look for, for `by: model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<String>,
}

/// The range of a model's (and a person's) score, inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scale {
    /// The worst score.
    pub min: i64,
    /// The best score.
    pub max: i64,
}

impl Default for Scale {
    fn default() -> Self {
        Self { min: 1, max: 5 }
    }
}

/// A grading policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradingPolicy {
    /// Always [`GRADING_POLICY_SCHEMA`].
    pub schema: String,
    /// Its name.
    pub name: String,
    /// Its version, raised by whoever changes it.
    pub version: u32,
    /// The model role that grades the `model` criteria.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// What the model is told before the criteria.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    /// The range of a model's and a person's scores.
    #[serde(default)]
    pub scale: Scale,
    /// How far a person's and a model's score of one criterion may lie
    /// apart before they disagree.
    #[serde(default)]
    pub tolerance: f64,
    /// The criteria, each at most once.
    pub criteria: Vec<Criterion>,
}

/// A policy as a grade or a proposal names it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PolicyRef {
    /// Its name.
    pub name: String,
    /// Its version.
    pub version: u32,
    /// The digest of the policy as read.
    pub digest: Digest,
}

/// One criterion's score.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Score {
    /// The score; absent when it could not be measured.
    pub value: Option<f64>,
    /// What it rests on.
    pub evidence: String,
    /// Who gave it.
    pub by: By,
}

impl GradingPolicy {
    /// The policy `text` (YAML) holds.
    ///
    /// # Errors
    /// It does not parse, or every problem [`GradingPolicy::problems`] finds.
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
        if self.schema != GRADING_POLICY_SCHEMA {
            out.push(format!(
                "schema {} is not {GRADING_POLICY_SCHEMA}",
                self.schema
            ));
        }
        if self.name.trim().is_empty() {
            out.push("a grading policy has a name".into());
        }
        if self.version == 0 {
            out.push("versions count from 1".into());
        }
        if self.criteria.is_empty() {
            out.push("a grading policy has at least one criterion".into());
        }
        if self.scale.min >= self.scale.max {
            out.push(format!(
                "the scale's min {} is not below its max {}",
                self.scale.min, self.scale.max
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            out.push("the tolerance is a number of at least 0".into());
        }
        let mut seen = BTreeSet::new();
        for c in &self.criteria {
            let name = c.criterion.as_str();
            if !seen.insert(c.criterion) {
                out.push(format!("{name} is listed twice"));
            }
            match c.by {
                By::Verifier if c.criterion != CriterionKind::Correctness => out.push(format!(
                    "{name}: the verifier grades correctness only; grade it by code or the model"
                )),
                By::Code if c.measure.is_none() => {
                    out.push(format!("{name}: by code names the measure it takes"));
                }
                By::Model if self.model.is_none() => {
                    out.push(format!("{name}: by model needs the policy's model role"));
                }
                By::Person => out.push(format!(
                    "{name}: a person grades any criterion beside the policy; `by` names verifier, code or model"
                )),
                _ => {}
            }
            if c.measure.is_some() && c.by != By::Code {
                out.push(format!("{name}: only a code criterion takes a measure"));
            }
        }
        out
    }

    /// Its digest, as read.
    #[must_use]
    pub fn digest(&self) -> Digest {
        digest_of(self)
    }

    /// How a grade names it.
    #[must_use]
    pub fn reference(&self) -> PolicyRef {
        PolicyRef {
            name: self.name.clone(),
            version: self.version,
            digest: self.digest(),
        }
    }

    /// The criteria the model grades.
    pub fn model_criteria(&self) -> impl Iterator<Item = &Criterion> {
        self.criteria.iter().filter(|c| c.by == By::Model)
    }

    /// The JSON Schema every model answer must satisfy: one object with,
    /// for each model criterion, a score on the scale and the evidence, and
    /// nothing else.
    #[must_use]
    pub fn output_schema(&self) -> Value {
        let mut properties = serde_json::Map::new();
        let mut required = Vec::new();
        for c in self.model_criteria() {
            let name = c.criterion.as_str();
            required.push(Value::from(name));
            properties.insert(
                name.to_owned(),
                json!({
                    "type": "object", "additionalProperties": false,
                    "required": ["score", "evidence"],
                    "properties": {
                        "score": {"type": "integer", "minimum": self.scale.min, "maximum": self.scale.max},
                        "evidence": {"type": "string", "minLength": 1},
                    },
                }),
            );
        }
        json!({
            "type": "object", "additionalProperties": false,
            "required": required, "properties": properties,
        })
    }

    /// What the model is told: the policy's instruction and each model
    /// criterion with its guidance.
    #[must_use]
    pub fn brief(&self) -> String {
        let mut out = self.instruction.clone().unwrap_or_else(|| {
            "Grade how well the agent acted in this recorded trajectory, criterion by criterion. \
             Quote the messages your evidence rests on."
                .to_owned()
        });
        out.push_str(&format!(
            "\n\nScores run from {} (worst) to {} (best).\n",
            self.scale.min, self.scale.max
        ));
        for c in self.model_criteria() {
            out.push_str(&format!("\n- {}", c.criterion.as_str()));
            if let Some(guidance) = &c.guidance {
                out.push_str(&format!(": {guidance}"));
            }
        }
        out
    }

    /// The scores of the verifier and code criteria of `item`.
    #[must_use]
    pub fn code_scores(&self, item: &CurationItem) -> BTreeMap<String, Score> {
        let m = &item.measures;
        self.criteria
            .iter()
            .filter_map(|c| {
                let (value, evidence) = match (c.by, c.measure) {
                    (By::Verifier, _) => (
                        item.verified.map(|p| if p { 1.0 } else { 0.0 }),
                        match item.verified {
                            Some(true) => "the verifier passed the task".to_owned(),
                            Some(false) => "the verifier failed the task".to_owned(),
                            None => "the trial was not graded by the verifier".to_owned(),
                        },
                    ),
                    (By::Code, Some(measure)) => measured(measure, m),
                    _ => return None,
                };
                Some((
                    c.criterion.as_str().to_owned(),
                    Score {
                        value,
                        evidence,
                        by: c.by,
                    },
                ))
            })
            .collect()
    }

    /// The scores of the model criteria in the model's answer `answer`.
    ///
    /// # Errors
    /// The answer breaks [`GradingPolicy::output_schema`]; every breach.
    pub fn model_scores(&self, answer: &Value) -> Result<BTreeMap<String, Score>, Vec<String>> {
        let schema = self.output_schema();
        let validator = jsonschema::validator_for(&schema).map_err(|e| vec![e.to_string()])?;
        let problems: Vec<String> = validator
            .iter_errors(answer)
            .map(|e| format!("{}: {e}", e.instance_path()))
            .collect();
        if !problems.is_empty() {
            return Err(problems);
        }
        Ok(self
            .model_criteria()
            .map(|c| {
                let name = c.criterion.as_str();
                let given = &answer[name];
                (
                    name.to_owned(),
                    Score {
                        value: given["score"].as_f64(),
                        evidence: given["evidence"].as_str().unwrap_or_default().to_owned(),
                        by: By::Model,
                    },
                )
            })
            .collect())
    }

    /// What is wrong with a person's `scores`: a criterion the policy does
    /// not list, a value off the scale (for a criterion the model grades)
    /// or not a number, no evidence.
    #[must_use]
    pub fn person_problems(&self, scores: &BTreeMap<String, Score>) -> Vec<String> {
        let mut out = Vec::new();
        if scores.is_empty() {
            out.push("a grade scores at least one criterion".into());
        }
        for (name, score) in scores {
            let Some(c) = self.criteria.iter().find(|c| c.criterion.as_str() == name) else {
                out.push(format!("{name} is not a criterion of {}", self.name));
                continue;
            };
            match score.value {
                None => out.push(format!("{name}: a person's grade states its score")),
                Some(v) if !v.is_finite() => out.push(format!("{name}: {v} is not a score")),
                Some(v)
                    if c.by == By::Model
                        && (v < self.scale.min as f64 || v > self.scale.max as f64) =>
                {
                    out.push(format!(
                        "{name}: {v} is off the scale {}..{}",
                        self.scale.min, self.scale.max
                    ));
                }
                Some(_) => {}
            }
        }
        out
    }
}

fn measured(measure: Measure, m: &super::item::Measures) -> (Option<f64>, String) {
    match measure {
        Measure::ToolCalls => (
            Some(m.tool_calls as f64),
            format!("{} tool calls", m.tool_calls),
        ),
        Measure::FailedCalls => (
            Some(m.failed_calls as f64),
            format!("{} of {} tool calls failed", m.failed_calls, m.tool_calls),
        ),
        Measure::RepeatedActions => (
            Some(m.repeated_actions as f64),
            format!("{} tool calls repeated an earlier one", m.repeated_actions),
        ),
        Measure::Tokens => match m.tokens {
            Some(t) => (Some(t as f64), format!("{t} tokens")),
            None => (None, "the trajectory recorded no token counts".into()),
        },
        Measure::DurationSeconds => match m.duration_seconds {
            Some(s) => (Some(s), format!("{s} seconds")),
            None => (None, "the trial recorded no start and end".into()),
        },
        Measure::Intervened => (
            Some(if m.intervened { 1.0 } else { 0.0 }),
            if m.intervened {
                "a person took part".into()
            } else {
                "no person took part".into()
            },
        ),
    }
}

/// Who graded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Grader {
    /// Code and the verifier alone.
    Code,
    /// A model, by its role and the identity that answered (with code and
    /// the verifier for the other criteria).
    Model {
        /// The role.
        role: String,
        /// The model that answered.
        model: String,
    },
    /// A person.
    Person {
        /// Who.
        author: String,
    },
}

/// One grade of a trajectory under a policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grade {
    /// Always [`GRADE_SCHEMA`].
    pub schema: String,
    /// The trace graded.
    pub trace: Digest,
    /// Its trial.
    pub trial: TrialName,
    /// The policy.
    pub policy: PolicyRef,
    /// Who graded.
    pub grader: Grader,
    /// The digest of what was graded (the item; for a person, the trace).
    pub input: Digest,
    /// Each criterion's score, by name.
    pub scores: BTreeMap<String, Score>,
    /// When, in Unix seconds.
    pub at: u64,
}

impl Grade {
    /// Whether a person gave it.
    #[must_use]
    pub fn by_person(&self) -> bool {
        matches!(self.grader, Grader::Person { .. })
    }
}

/// Appends `grade` to the grade file `file`.
///
/// # Errors
/// The file cannot be written.
pub fn append(file: &Path, grade: &Grade) -> Result<(), RecordError> {
    project_records::append_to(file, grade)
}

/// Every grade of the grade file `file`, in the order written.
///
/// # Errors
/// The file cannot be read, or a line is not a grade.
pub fn read(file: &Path) -> Result<Vec<Grade>, RecordError> {
    project_records::read_from(file)
}

/// The latest grade of `trace` under the policy named `policy`, by a
/// person when `person`, else by code or a model.
#[must_use]
pub fn latest<'a>(
    grades: &'a [Grade],
    trace: &Digest,
    policy: &str,
    person: bool,
) -> Option<&'a Grade> {
    grades
        .iter()
        .rev()
        .find(|g| &g.trace == trace && g.policy.name == policy && g.by_person() == person)
}

/// Where a person's and a model's score of a criterion differ.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Disagreement {
    /// The trace.
    pub trace: Digest,
    /// Its trial.
    pub trial: TrialName,
    /// The criterion.
    pub criterion: String,
    /// The person's score and who gave it.
    pub person: f64,
    /// Who.
    pub author: String,
    /// The model's (or code's) score.
    pub graded: f64,
    /// Who graded it, as the grade names it.
    pub grader: Grader,
    /// The policy version of the person's grade, and of the other.
    pub versions: (u32, u32),
}

/// Every criterion where the latest person's grade and the latest model or
/// code grade of a trace, under the policy named `policy`, differ by more
/// than `tolerance`; a criterion one of them left unmeasured is no
/// disagreement.
#[must_use]
pub fn disagreements(grades: &[Grade], policy: &str, tolerance: f64) -> Vec<Disagreement> {
    let traces: BTreeSet<&Digest> = grades
        .iter()
        .filter(|g| g.policy.name == policy && g.by_person())
        .map(|g| &g.trace)
        .collect();
    let mut out = Vec::new();
    for trace in traces {
        let (Some(person), Some(other)) = (
            latest(grades, trace, policy, true),
            latest(grades, trace, policy, false),
        ) else {
            continue;
        };
        let author = match &person.grader {
            Grader::Person { author } => author.clone(),
            _ => String::new(),
        };
        for (criterion, score) in &person.scores {
            let (Some(p), Some(g)) = (
                score.value,
                other.scores.get(criterion).and_then(|s| s.value),
            ) else {
                continue;
            };
            if (p - g).abs() > tolerance {
                out.push(Disagreement {
                    trace: trace.clone(),
                    trial: person.trial.clone(),
                    criterion: criterion.clone(),
                    person: p,
                    author: author.clone(),
                    graded: g,
                    grader: other.grader.clone(),
                    versions: (person.policy.version, other.policy.version),
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const POLICY: &str = "schema: splinter.grading-policy/v1
name: careful
version: 2
model: grader
criteria:
  - { criterion: correctness, by: verifier }
  - { criterion: tool-use, by: code, measure: failed-calls }
  - { criterion: output-quality, by: model, guidance: is the answer right and complete }
";

    #[test]
    fn a_policy_names_who_grades_each_criterion_and_every_problem_is_named() {
        let policy = GradingPolicy::parse(POLICY).unwrap();
        assert_eq!(policy.model_criteria().count(), 1);
        assert_eq!(policy.reference().version, 2);
        let broken = POLICY
            .replace("version: 2", "version: 0")
            .replace("model: grader\n", "")
            .replace("by: verifier", "by: code");
        let problems = GradingPolicy::parse(&broken).unwrap_err();
        assert_eq!(problems.len(), 3, "{problems:?}");
        let wrong = POLICY.replace(
            "criterion: tool-use, by: code, measure: failed-calls",
            "criterion: tool-use, by: verifier",
        );
        assert!(GradingPolicy::parse(&wrong).unwrap_err()[0].contains("correctness only"));
    }

    #[test]
    fn a_model_answer_outside_the_schema_is_refused_and_one_inside_is_scored() {
        let policy = GradingPolicy::parse(POLICY).unwrap();
        let good = json!({"output-quality": {"score": 4, "evidence": "step 6 reports the change"}});
        let scores = policy.model_scores(&good).unwrap();
        assert_eq!(scores["output-quality"].value, Some(4.0));
        for bad in [
            json!({"output-quality": {"score": 9, "evidence": "x"}}),
            json!({"output-quality": {"score": 3}}),
            json!({"output-quality": {"score": 3, "evidence": "x"}, "run": "rm -rf /"}),
            json!({}),
        ] {
            assert!(policy.model_scores(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_person_and_a_model_disagree_beyond_the_tolerance_and_unmeasured_is_no_disagreement() {
        let policy = GradingPolicy::parse(POLICY).unwrap();
        let trace = Digest::of(b"t");
        let trial = TrialName {
            run: "runs/a".into(),
            stage: "local".into(),
            slot: "local/t/0".into(),
        };
        let grade = |grader: Grader, scores: &[(&str, Option<f64>)]| Grade {
            schema: GRADE_SCHEMA.into(),
            trace: trace.clone(),
            trial: trial.clone(),
            policy: policy.reference(),
            grader,
            input: trace.clone(),
            scores: scores
                .iter()
                .map(|(k, v)| {
                    (
                        (*k).to_owned(),
                        Score {
                            value: *v,
                            evidence: "e".into(),
                            by: By::Model,
                        },
                    )
                })
                .collect(),
            at: 0,
        };
        let model = Grader::Model {
            role: "grader".into(),
            model: "m".into(),
        };
        let person = Grader::Person {
            author: "ann".into(),
        };
        let grades = vec![
            grade(
                model.clone(),
                &[("output-quality", Some(5.0)), ("tool-use", None)],
            ),
            grade(
                person.clone(),
                &[("output-quality", Some(2.0)), ("tool-use", Some(1.0))],
            ),
        ];
        let found = disagreements(&grades, "careful", 1.0);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].person, found[0].graded), (2.0, 5.0));
        assert!(disagreements(&grades, "careful", 3.0).is_empty());
        assert!(policy.person_problems(&grades[1].scores).is_empty());
        let off = grade(
            person,
            &[("output-quality", Some(7.0)), ("speed", Some(1.0))],
        );
        assert_eq!(policy.person_problems(&off.scores).len(), 2);
    }
}
