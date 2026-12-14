// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that show what a
// project teaches beside what its runs did with it, for its clients. If your
// team needs expertise in authoring agent tasks and their evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The project's inventory, independent of any one run: its task
//! collections and their tasks, each task's attempts across every run, the
//! trajectories still awaiting a person's decision, and its capabilities
//! with where each stands and the evidence for it. Every value is as
//! the SDK reported it; what nothing measured is absent.

use std::collections::BTreeMap;

use super::{Decision, RunId, TrialKey};
use crate::value::Reading;

/// The most attempts of one task kept for its attempts pane; the counts
/// cover every attempt.
pub const MAX_TASK_ATTEMPTS: usize = 500;

/// A task of one of the project's collections.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskRow {
    /// The collection it is in, by name.
    pub collection: String,
    /// The collection's file, relative to the project.
    pub collection_file: String,
    /// Its manifest, relative to the project, when it is written as one
    /// file (`splinter.task/v1`) and not as a Harbor task folder.
    pub manifest: Option<String>,
    /// Its identifier in the collection (its directory below the root).
    pub id: String,
    /// Its own name.
    pub name: String,
    /// Its family, when it names one.
    pub family: Option<String>,
    /// Its split (the first segment of its identifier), when it has one.
    pub split: Option<String>,
    /// Its revision: the digest of its content, shortened.
    pub revision: String,
    /// Its last validation (`splinter tasks validate`), when it has one.
    pub validation: Option<ValidationMark>,
    /// Its attempts across every run read; unmeasured until they are.
    pub attempts: Reading<u64>,
    /// Those that passed.
    pub passes: Reading<u64>,
}

/// What a task's last validation found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationMark {
    /// Whether every check it could make passed.
    pub valid: bool,
    /// Whether it validated the task's revision now (else an earlier one).
    pub current: bool,
    /// When (UTC).
    pub at: String,
    /// Each check that did not pass, with what was seen.
    pub failed: Vec<String>,
}

/// One collection file of the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectionRow {
    /// The file, relative to the project.
    pub file: String,
    /// Its name, once it loads.
    pub name: Option<String>,
    /// How many tasks it holds.
    pub tasks: usize,
    /// Why it does not load.
    pub error: Option<String>,
}

/// One attempt at a task, in a run's attempt stage.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskAttempt {
    /// The trial.
    pub trial: TrialKey,
    /// How it ended.
    pub status: String,
    /// Passed, failed, or not counted.
    pub passed: Option<bool>,
    /// Whether it recorded a trajectory.
    pub has_trace: bool,
    /// The decision that stands on it.
    pub review: Option<Decision>,
    /// Whether its stage is one a person plays.
    pub interactive: bool,
}

/// Where a proposed task stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProposalStanding {
    /// Waiting for a decision.
    Proposed,
    /// A task of a collection, as `COLLECTION:ID`.
    Admitted(String),
    /// Turned down, and why.
    Rejected(String),
}

/// A task proposed to the project (imported or generated), before or after
/// it was decided on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProposalRow {
    /// Its digest, the hex of the digest a collection would pin.
    pub proposal: String,
    /// Its id where it was found, the id it is admitted under unless
    /// another is given.
    pub id: String,
    /// Its family, when it states one.
    pub family: Option<String>,
    /// Where it came from, in words.
    pub origin: String,
    /// Where it stands.
    pub standing: ProposalStanding,
    /// Its copy, relative to the project.
    pub path: String,
}

/// The project's inventory.
#[derive(Clone, Debug, PartialEq)]
pub struct Inventory {
    /// The collection files, by path.
    pub collections: Vec<CollectionRow>,
    /// Every task of every collection that loads, by collection and id.
    pub tasks: Vec<TaskRow>,
    /// Each task's attempts by its identifier, the most recent
    /// [`MAX_TASK_ATTEMPTS`] kept.
    pub attempts: BTreeMap<String, Vec<TaskAttempt>>,
    /// Trajectories of finished attempts no decision stands on yet;
    /// unmeasured when a run could not be read.
    pub awaiting_review: Reading<usize>,
    /// Runs whose attempts could not be read, and why.
    pub unread: Vec<(RunId, String)>,
    /// The tasks proposed to the project, those waiting for a decision
    /// first.
    pub proposals: Vec<ProposalRow>,
    /// Why the proposed tasks could not be read, when they could not.
    pub proposals_unread: Option<String>,
}

impl Default for Inventory {
    fn default() -> Self {
        Self {
            collections: Vec::new(),
            tasks: Vec::new(),
            attempts: BTreeMap::new(),
            awaiting_review: Reading::Unmeasured,
            unread: Vec::new(),
            proposals: Vec::new(),
            proposals_unread: None,
        }
    }
}

impl Inventory {
    /// The attempts at the task `id`, as kept.
    #[must_use]
    pub fn attempts_of(&self, id: &str) -> &[TaskAttempt] {
        self.attempts.get(id).map_or(&[], Vec::as_slice)
    }
}

/// One capability of the project (`capabilities/NAME.yaml`) and where it
/// stands, judged by the project's evaluations.
#[derive(Clone, Debug, PartialEq)]
pub struct CapabilityRow {
    /// Its name.
    pub name: String,
    /// What a model should be able to do; absent when the file is refused.
    pub description: Option<String>,
    /// The collection files it is measured on.
    pub evaluations: Vec<String>,
    /// Where it stands (`not-measured`, `baseline-measured`,
    /// `in-development`, `improvement-measured`, `acceptance-criteria-met`,
    /// `regression-found`); absent when it could not be judged.
    pub status: Option<String>,
    /// Why, in words: the status's reason, or why the file is refused or
    /// could not be judged.
    pub why: String,
    /// The evidence its status rests on.
    pub evidence: Vec<CapabilityEvidence>,
}

/// What a piece of a capability's evidence is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceKind {
    /// A candidate evaluated on it, and its verdict.
    Candidate,
    /// One evaluation of a candidate on it (or on a retention collection).
    Evaluation,
    /// A model measured on its evaluation collections by an attempt stage.
    Baseline,
    /// A candidate trained for it and not evaluated yet.
    Training,
    /// A release, and what its candidate's evaluations on it show: the
    /// capability compared across releases.
    Release,
    /// A dataset it refers to.
    Dataset,
    /// One of its requirements, judged on a candidate's evaluations; one
    /// not met names the learning operation that answers it.
    Requirement {
        /// Whether the requirement holds.
        met: bool,
    },
    /// A run that could not be read.
    Unread,
}

impl EvidenceKind {
    /// Its name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            EvidenceKind::Candidate => "candidate",
            EvidenceKind::Evaluation => "evaluation",
            EvidenceKind::Baseline => "baseline",
            EvidenceKind::Training => "training",
            EvidenceKind::Release => "release",
            EvidenceKind::Dataset => "dataset",
            EvidenceKind::Requirement { .. } => "requirement",
            EvidenceKind::Unread => "unread",
        }
    }
}

/// One piece of a capability's evidence, with the run and stage it is in.
#[derive(Clone, Debug, PartialEq)]
pub struct CapabilityEvidence {
    /// What it is.
    pub kind: EvidenceKind,
    /// Its run, as the project names it; absent for a run that could not be
    /// read.
    pub run: Option<RunId>,
    /// Its stage in the run.
    pub stage: String,
    /// What it shows, in words.
    pub text: String,
}
