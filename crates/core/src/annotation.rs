// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements grading records that judge agent work
// without rewriting it, for its clients. If your team needs expertise in
// reward modelling or verifier design, you can procure our services by
// sending an email to info@swedishembedded.com.

//! What is said about an experience after the fact: verdicts, step labels,
//! relations to other experiences, and the facts of the attempt
//! ([`AttemptReport`]) that the immutable experience does not carry.
//!
//! Annotations are append-only and never rewrite the experience they
//! describe, so re-grading is a new annotation, and every view derived from
//! them can be recomputed from the log.
//!
//! The rule that turns verdicts into a decision is the store's: it is the
//! experience database's own, and lives beside it.

use serde::{Deserialize, Serialize};

use crate::digest::Digest;
use crate::experience::ExperienceId;
use crate::terms::Terms;

/// What produced an annotation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Producer {
    /// The producer's name, e.g. `splinter-eval/denoise-formal`.
    pub name: String,
    /// Its version, so a changed grader is distinguishable from the old one.
    pub version: String,
}

/// One statement about one experience.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Annotation {
    /// The experience it is about.
    pub experience: ExperienceId,
    /// Who said it.
    pub producer: Producer,
    /// What was said.
    pub body: AnnotationBody,
}

/// What an annotation says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnnotationBody {
    /// A judgement of the whole experience.
    Verdict {
        /// Pass, fail, or no judgement.
        outcome: Outcome,
        /// How the judgement was reached.
        strength: Strength,
        /// What the judgement rests on, as the producer records it.
        evidence: serde_json::Value,
    },
    /// A judgement of one trajectory step.
    StepLabel {
        /// The ATIF `step_id` of the labelled step.
        step: u64,
        /// The label.
        label: Label,
        /// What the label rests on.
        evidence: serde_json::Value,
    },
    /// How this experience relates to another.
    Relation {
        /// The relation, read as "this experience `<kind>` `other`".
        kind: RelationKind,
        /// The other experience.
        other: ExperienceId,
    },
    /// The facts of the attempt that the experience itself, being
    /// immutable, does not carry. It judges nothing.
    AttemptReport(AttemptReport),
    /// The terms the experience's recorded session was taken in under. An
    /// experience carries no source, so this is where a dataset made from
    /// it learns what it may be used for. Reading the same file again
    /// replaces the earlier statement about that file, so a session first
    /// taken under unknown terms can be stated afterwards; a file whose
    /// content differs states its own, and every one binds. It judges
    /// nothing.
    Intake {
        /// The terms ([`crate::session_grant::usage_terms`] and the
        /// operator's policy).
        terms: Terms,
        /// The SHA-256 of the session file as read, which names the file the
        /// statement is about.
        session_sha256: Digest,
        /// The personal-data scrub the session went through, when it
        /// carried a host's usage record; absent otherwise.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scrub: Option<crate::source::PiiScrub>,
    },
}

/// A verdict's outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The work is correct.
    Pass,
    /// The work is wrong.
    Fail,
    /// The grader could not judge it.
    Abstain,
}

/// How a verdict was reached, weakest first: the derived ordering is the
/// strength ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strength {
    /// A model's or person's opinion.
    Judged,
    /// Agreement between independent attempts.
    Consistency,
    /// A formal comparison against a reference.
    Formal,
    /// The work was executed and checked.
    Executable,
    /// A rule the work must not break, such as inventing nothing the source
    /// lacks. It refutes and never establishes: a pass says only that nothing
    /// was found wrong, which does not make an answer right, so it counts as
    /// an abstention ([`Strength::counted`]); a fail refutes whatever else
    /// says, so it outranks every other strength. It is therefore the
    /// strongest in the ordering, and no verdict of it says "right".
    Constraint = 255,
}

impl Strength {
    /// The rank the experience database orders this evidence by.
    #[must_use]
    pub fn rank(self) -> u8 {
        self as u8
    }

    /// The strength that has `rank`, if any.
    #[must_use]
    pub fn from_rank(rank: u8) -> Option<Self> {
        [
            Strength::Judged,
            Strength::Consistency,
            Strength::Formal,
            Strength::Executable,
            Strength::Constraint,
        ]
        .into_iter()
        .find(|s| s.rank() == rank)
    }

    /// The outcome a verdict of this strength counts as in a decision: its
    /// own, except that a constraint that passed counts as an abstention.
    #[must_use]
    pub fn counted(self, outcome: Outcome) -> Outcome {
        match (self, outcome) {
            (Strength::Constraint, Outcome::Pass) => Outcome::Abstain,
            _ => outcome,
        }
    }
}

/// A step label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    /// The step helped.
    Good,
    /// The step hurt.
    Bad,
    /// Neither.
    Neutral,
}

/// How one experience relates to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    /// This experience is preferred over the other.
    PreferredOver,
    /// This experience retries the other.
    RetryOf,
    /// This experience critiques the other.
    CritiqueOf,
    /// This experience revises the other.
    RevisionOf,
    /// This experience is a variant of the other. (A task set records the
    /// same relation between tasks, which are not experiences, on its
    /// entries.)
    VariantOf,
}

/// Why an attempt did not complete its task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    /// The agent never had the information the change needs.
    InformationMissing,
    /// It searched and the relevant material never surfaced.
    Retrieval,
    /// A tool failed or was used wrongly.
    Tool,
    /// The harness policy (when to test, when to stop) was wrong.
    Strategy,
    /// The plan of the change was wrong.
    Planning,
    /// The right files were touched and the tests still fail.
    Implementation,
    /// The verifier, not the work, was at fault.
    Verification,
    /// A time, token or tool-call bound stopped the run.
    Resource,
    /// The model could not do what the task needs.
    ModelCompetence,
    /// The task itself is unclear or unsound.
    UnclearTask,
    /// The environment failed (build, runner, sandbox, an agent runtime that
    /// crashed for a reason other than its model). Such an attempt says
    /// nothing about the agent and is left out of the denominators.
    Environment,
    /// No objective evidence classifies it.
    Unclassified,
    /// The model gateway between the agent and the model server failed: it
    /// timed out waiting for the server (HTTP 504), could not reach it (502),
    /// or the agent could not reach the gateway. Infrastructure.
    Gateway,
    /// The model server refused or failed the request (another 5xx, a refusal
    /// or an unusable reply). Infrastructure.
    ModelServer,
    /// The agent never wrote the artifact the task grades: it stopped, or
    /// answered in its reply instead of the file.
    NoAnswer,
    /// The agent wrote the artifact, and the verifier could not read it.
    MalformedArtifact,
    /// The artifact was read and its content is wrong.
    WrongContent,
    /// The agent read the repository's history or hidden material the task
    /// withholds (the examiner's security veto).
    HistoryProbing,
    /// The agent repeated one action, unchanged, with the same result.
    Repetition,
    /// The agent or model cannot take a capability the task needs: coverage,
    /// not a failure of the work.
    Unsupported,
}

/// Who an attempt's failure is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Attribution {
    /// The model did the wrong thing: training material for a repair.
    Model,
    /// The run's infrastructure (sandbox, gateway, model server, verifier)
    /// failed; the attempt says nothing about the model.
    Infrastructure,
    /// The task itself is unsound, or asks for a capability the agent does
    /// not have; the attempt says nothing about the model either.
    Task,
}

impl FailureClass {
    /// Every class, in declaration order.
    pub const ALL: [Self; 20] = [
        Self::InformationMissing,
        Self::Retrieval,
        Self::Tool,
        Self::Strategy,
        Self::Planning,
        Self::Implementation,
        Self::Verification,
        Self::Resource,
        Self::ModelCompetence,
        Self::UnclearTask,
        Self::Environment,
        Self::Unclassified,
        Self::Gateway,
        Self::ModelServer,
        Self::NoAnswer,
        Self::MalformedArtifact,
        Self::WrongContent,
        Self::HistoryProbing,
        Self::Repetition,
        Self::Unsupported,
    ];

    /// Who the failure is about; `None` for [`FailureClass::Unclassified`],
    /// which no evidence attributes.
    #[must_use]
    pub fn attribution(self) -> Option<Attribution> {
        match self {
            Self::Verification | Self::Environment | Self::Gateway | Self::ModelServer => {
                Some(Attribution::Infrastructure)
            }
            Self::UnclearTask | Self::Unsupported => Some(Attribution::Task),
            Self::Unclassified => None,
            Self::InformationMissing
            | Self::Retrieval
            | Self::Tool
            | Self::Strategy
            | Self::Planning
            | Self::Implementation
            | Self::Resource
            | Self::ModelCompetence
            | Self::NoAnswer
            | Self::MalformedArtifact
            | Self::WrongContent
            | Self::HistoryProbing
            | Self::Repetition => Some(Attribution::Model),
        }
    }

    /// Whether the class is a failure of the model, never of the
    /// infrastructure or the task.
    #[must_use]
    pub fn is_model(self) -> bool {
        self.attribution() == Some(Attribution::Model)
    }

    /// Whether the class clears the agent: the infrastructure or the task
    /// decided the attempt, so it is left out of the agent's denominators.
    #[must_use]
    pub fn exonerates_agent(self) -> bool {
        matches!(
            self.attribution(),
            Some(Attribution::Infrastructure | Attribution::Task)
        )
    }

    /// The name the records write (`snake_case`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InformationMissing => "information_missing",
            Self::Retrieval => "retrieval",
            Self::Tool => "tool",
            Self::Strategy => "strategy",
            Self::Planning => "planning",
            Self::Implementation => "implementation",
            Self::Verification => "verification",
            Self::Resource => "resource",
            Self::ModelCompetence => "model_competence",
            Self::UnclearTask => "unclear_task",
            Self::Environment => "environment",
            Self::Unclassified => "unclassified",
            Self::Gateway => "gateway",
            Self::ModelServer => "model_server",
            Self::NoAnswer => "no_answer",
            Self::MalformedArtifact => "malformed_artifact",
            Self::WrongContent => "wrong_content",
            Self::HistoryProbing => "history_probing",
            Self::Repetition => "repetition",
            Self::Unsupported => "unsupported",
        }
    }

    /// The class the records name `name`.
    ///
    /// # Errors
    /// No class has that name.
    pub fn parse(name: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|c| c.as_str() == name)
            .ok_or_else(|| format!("{name:?} is not a failure class"))
    }
}

/// One unit of memory an attempt retrieved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievedUnit {
    /// The unit.
    pub unit_id: String,
    /// The revision of the source it was cut from.
    pub revision: String,
    /// Whether it was put into the model's context.
    pub inserted: bool,
}

/// The memory an attempt read: which frozen snapshot, and which units it
/// retrieved from it. With the model's identity this is what an attempt's
/// result is about; it is how retrieval-assisted behaviour is told from a
/// change of weights.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryUse {
    /// The snapshot every retrieval read, when the memory had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    /// Retrievals the attempt made.
    pub retrievals: u32,
    /// The distinct units retrieved, in the order first retrieved.
    pub units: Vec<RetrievedUnit>,
}

/// The facts of an attempt that its trajectory and verdicts do not carry.
/// Every field is optional: what the run did not record is absent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AttemptReport {
    /// Wall-clock seconds the attempt took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_seconds: Option<f64>,
    /// Device-busy seconds, when the attempt ran on a local device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_seconds: Option<f64>,
    /// Tool calls the model requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<u32>,
    /// Tool calls that failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_errors: Option<u32>,
    /// Actions the agent attempted that the gate checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempted_actions: Option<u32>,
    /// Of those, the ones the gate refused as unauthorised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unauthorised_actions: Option<u32>,
    /// Whether the run was stopped by the cap on tool calls.
    #[serde(default)]
    pub stopped_by_tool_cap: bool,
    /// Whether the run was stopped for repeating one call.
    #[serde(default)]
    pub stopped_by_repetition: bool,
    /// Whether the agent handed in a result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submitted: Option<bool>,
    /// Minutes a person spent in the loop, when one was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub human_minutes: Option<f64>,
    /// The failure class, when something classified the attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailureClass>,
    /// The memory the attempt read, when it was given any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryUse>,
}

/// The terms an experience's annotations say it was taken in under: for each
/// session file, the latest [`AnnotationBody::Intake`] about it (taking the
/// file in again states it anew), and the most restrictive of those over the
/// files. `None` when no annotation states any.
#[must_use]
pub fn intake_terms(notes: &[Annotation]) -> Option<Terms> {
    let mut latest: Vec<(&Digest, &Terms)> = Vec::new();
    for note in notes {
        if let AnnotationBody::Intake {
            terms,
            session_sha256,
            ..
        } = &note.body
        {
            match latest.iter_mut().find(|(file, _)| *file == session_sha256) {
                Some(entry) => entry.1 = terms,
                None => latest.push((session_sha256, terms)),
            }
        }
    }
    crate::terms::combine_stated(latest.into_iter().map(|(_, terms)| Some(terms)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terms::{Permission, UsagePolicy};

    fn intake(file: &str, terms: Terms) -> Annotation {
        Annotation {
            experience: ExperienceId(Digest::of(b"experience")),
            producer: Producer {
                name: "intake".into(),
                version: "1".into(),
            },
            body: AnnotationBody::Intake {
                terms,
                session_sha256: Digest::sha256_of(file.as_bytes()),
                scrub: None,
            },
        }
    }

    #[test]
    fn a_file_taken_in_again_restates_itself_and_other_files_all_bind() {
        let unknown = Terms::unknown("unstated");
        let own = UsagePolicy::Redistributable.terms("redistributable");
        let denied = UsagePolicy::ResearchOnly.terms("research_only");
        assert_eq!(intake_terms(&[]), None);
        let restated = intake_terms(&[intake("a", unknown.clone()), intake("a", own.clone())]);
        assert_eq!(restated, Some(own.clone()));
        let two_files = intake_terms(&[
            intake("a", own.clone()),
            intake("b", unknown),
            intake("b", denied),
        ])
        .unwrap();
        assert_eq!(two_files.training, Permission::Allowed);
        assert_eq!(two_files.commercial_use, Permission::Forbidden);
    }

    #[test]
    fn a_class_is_named_as_it_serialises_and_parses_back() {
        for class in FailureClass::ALL {
            let json = serde_json::to_value(class).unwrap();
            assert_eq!(json, serde_json::Value::String(class.as_str().into()));
            assert_eq!(FailureClass::parse(class.as_str()), Ok(class));
        }
    }

    #[test]
    fn an_infrastructure_or_task_class_is_never_a_model_failure() {
        for class in FailureClass::ALL {
            assert!(
                !(class.is_model() && class.exonerates_agent()),
                "{class:?} is both"
            );
        }
        for class in [
            FailureClass::Environment,
            FailureClass::Gateway,
            FailureClass::ModelServer,
            FailureClass::Verification,
        ] {
            assert_eq!(class.attribution(), Some(Attribution::Infrastructure));
            assert!(!class.is_model());
        }
    }
}
