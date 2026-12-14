// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Curation view's read model: the project's policies with their
//! problems, calibrations and released decision models, and each curation
//! policy's review queue with every proposal, its dispositions and the
//! grades of its trajectory. Every string has been sanitised by the reader.

use std::collections::BTreeMap;

use super::{RunId, TrialKey};

/// What a policy file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyKind {
    /// A curation policy: admission, rules, a decision model, calibration.
    Curation,
    /// A grading policy: criteria graded by the verifier, code or a model.
    Grading,
    /// Neither: its schema names no policy, or it does not parse.
    Unknown,
}

impl PolicyKind {
    /// Its name, as a cell shows it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Curation => "curation",
            Self::Grading => "grading",
            Self::Unknown => "unknown",
        }
    }
}

/// A share measured with its interval.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredShare {
    /// The share.
    pub value: f64,
    /// The lower end of its interval.
    pub low: f64,
    /// The upper end.
    pub high: f64,
    /// What it counts, of how many.
    pub successes: u64,
    /// How many.
    pub total: u64,
}

/// One calibration of a curation policy's decision model.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationRow {
    /// The model reference its role was bound to.
    pub binding: String,
    /// How many labelled trajectories it was measured on.
    pub labelled: usize,
    /// Of what the person rejected and the model decided, the share it
    /// approved; absent when unmeasured.
    pub false_acceptance: Option<MeasuredShare>,
    /// Of what the person approved and the model decided, the share it
    /// rejected.
    pub false_rejection: Option<MeasuredShare>,
    /// The share decided as the person did.
    pub admission_agreement: Option<MeasuredShare>,
    /// The share of messages given the same disposition.
    pub disposition_agreement: Option<MeasuredShare>,
    /// The criteria it fell short of; none when it met them all.
    pub shortfalls: Vec<String>,
    /// When, in Unix seconds.
    pub at: u64,
}

/// A policy file of the project.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyRow {
    /// Its name: the file's stem, how a batch names it.
    pub name: String,
    /// The file, relative to the project.
    pub file: String,
    /// What it is.
    pub kind: PolicyKind,
    /// Its version, when it states one.
    pub version: Option<u64>,
    /// Every problem; none when it is valid.
    pub problems: Vec<String>,
    /// A curation policy's queue: how many trajectories are in each group,
    /// by group name.
    pub counts: BTreeMap<String, usize>,
    /// Proposals no person must review and nobody decided: what accepting
    /// the routine ones accepts.
    pub routine: usize,
    /// A curation policy's calibrations, latest last.
    pub calibrations: Vec<CalibrationRow>,
    /// The decision model it was last released with.
    pub released: Option<String>,
    /// A grading policy's disagreements between a person and a model, in
    /// lines.
    pub disagreements: Vec<String>,
}

/// One message's proposed disposition.
#[derive(Clone, Debug, PartialEq)]
pub struct ProposedMessage {
    /// The message's step in its trajectory.
    pub step: u64,
    /// What it becomes: `supervise`, `context-only` or `omit`.
    pub disposition: String,
    /// Why.
    pub reason: String,
}

/// A proposal as the queue shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct ProposalView {
    /// Its identity (`blake3:HEX`).
    pub id: String,
    /// The admission, when the answer passed every check.
    pub admission: Option<String>,
    /// The objectives it suits.
    pub objectives: Vec<String>,
    /// Why, for the trajectory as a whole.
    pub reason: String,
    /// Whether the model asked for a person.
    pub needs_person: bool,
    /// The model reference its role was bound to.
    pub binding: String,
    /// Why there is no decision: the checks the answer failed.
    pub problems: Vec<String>,
    /// Each message it decides.
    pub messages: Vec<ProposedMessage>,
    /// Its decision as a person's decision document starts from, YAML.
    pub decision: String,
}

/// One criterion's latest score.
#[derive(Clone, Debug, PartialEq)]
pub struct GradeLine {
    /// The grading policy and version.
    pub policy: String,
    /// Who graded: `code`, `model NAME` or `person NAME`.
    pub grader: String,
    /// The criterion.
    pub criterion: String,
    /// The score; absent when it could not be measured.
    pub score: Option<f64>,
    /// What it rests on.
    pub evidence: String,
}

/// A trajectory in a curation policy's queue.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueRow {
    /// The curation policy.
    pub policy: String,
    /// The trace's hex.
    pub trace: String,
    /// Its trial, as the conversation view opens it.
    pub trial: TrialKey,
    /// Its slot (`pass/task/index`), as the curation verbs name it.
    pub slot: String,
    /// Where it stands: the group's name (`needs-person`, `unreviewed`, ...).
    pub group: String,
    /// A person's admission, when there is one.
    pub person: Option<String>,
    /// Its latest proposal under the policy.
    pub proposal: Option<ProposalView>,
    /// Why its proposal must be reviewed by a person; none when it may be
    /// accepted as it stands.
    pub routing: Vec<String>,
    /// The latest grades of its trace, each criterion.
    pub grades: Vec<GradeLine>,
}

/// A batch run's progress, as its run state records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRow {
    /// The batch's identity (its run's directory name).
    pub id: String,
    /// `propose` or `grade`.
    pub kind: &'static str,
    /// Its run, as the Runs view names it.
    pub run: RunId,
    /// Where it stands.
    pub state: splinter_sdk::curation::BatchState,
    /// How many trajectories it asks about; absent when its inputs are not
    /// in the project.
    pub total: Option<u64>,
    /// Items committed.
    pub done: u64,
    /// Items being asked now.
    pub running: u64,
    /// Items that failed.
    pub failed: u64,
    /// The first failed items, each `id: why`.
    pub failures: Vec<String>,
}

/// The project's curation, as the Curation view shows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curation {
    /// The policy files, by name.
    pub policies: Vec<PolicyRow>,
    /// Each curation policy's queue, in group order, by the policy's name.
    pub queues: BTreeMap<String, Vec<QueueRow>>,
    /// The batch runs, newest first.
    pub batches: Vec<BatchRow>,
    /// Records a detached batch had committed that this read stored.
    pub imported: usize,
    /// Why a part could not be read (a policy whose queue is refused).
    pub problems: Vec<String>,
}
