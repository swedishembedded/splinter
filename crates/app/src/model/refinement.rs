// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The conversation viewer's refinement read model: a trial's annotations
//! as the project's annotation file holds them, and its record as the
//! dataset build projects it, every string sanitised for drawing. Nothing
//! here is computed by the workbench: the dispositions, the projection, the
//! token counts, the loss mask and the validation are the SDK's
//! (`splinter trajectories annotations|preview`).

use std::collections::BTreeMap;

pub use splinter_sdk::trajectories::{Disposition, Marking, MessageId};

/// One event of a trajectory's annotation history, in words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryLine {
    /// When, in Unix seconds.
    pub at: u64,
    /// Who wrote it.
    pub author: String,
    /// What it says.
    pub what: String,
}

/// A replay recorded of a derived trajectory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayLine {
    /// The derived trajectory replayed (its digest).
    pub derived: String,
    /// The replay's run, as the event names it.
    pub run: String,
    /// Whether the task's verifier passed it, as the event says.
    pub passed: bool,
    /// How it ended.
    pub detail: String,
}

/// A counterfactual of the trajectory, as its runs leave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CounterfactualLine {
    /// Its digest.
    pub id: String,
    /// The transformation's kind.
    pub transformation: String,
    /// The last recorded step it keeps, when it cuts the rest.
    pub branch_point: Option<u64>,
    /// Its run (the one that passed, else the latest) and whether its run
    /// backs a pass of the task's verifier; none before it ran.
    pub run: Option<(String, bool)>,
    /// Its evidence class.
    pub evidence: String,
    /// Which side trains, when chosen.
    pub trains: Option<String>,
}

/// A model's proposal about the trajectory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProposalLine {
    /// Its identity.
    pub id: String,
    /// The model that answered.
    pub model: String,
    /// Each transformation it proposes, by its place, in words, with the
    /// counterfactual made when it was accepted.
    pub transformations: Vec<String>,
    /// Why its answer was refused, when it was.
    pub problems: Vec<String>,
}

/// A run of tokens of one loss-mask value in a record brain rendered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedRun {
    /// The run's tokens decoded, on one line.
    pub text: String,
    /// How many tokens it holds.
    pub tokens: usize,
    /// Whether they are supervised.
    pub trained: bool,
}

/// A record's length in the target's tokens, as brain counted it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tokens {
    /// The record before the refinement.
    pub original: u64,
    /// The projected record.
    pub projected: u64,
    /// Its supervised tokens; absent when not counted.
    pub supervised: Option<u64>,
    /// Its context tokens; absent when not counted.
    pub context: Option<u64>,
}

/// One message of the projected record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedMessage {
    /// Its index in the record.
    pub index: usize,
    /// Its role (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// The recorded step it renders, when it renders one.
    pub step: Option<u64>,
    /// Where it came from, in words: `step N`, `edit N`, `the projection`.
    pub origin: String,
    /// Whether it is in the loss.
    pub supervised: bool,
    /// The disposition a person gave it, when one did.
    pub disposition: Option<Disposition>,
    /// What it says.
    pub content: String,
    /// Its tool calls, each `NAME ARGUMENTS`.
    pub calls: Vec<String>,
}

/// A trial's record as the dataset build writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedRecord {
    /// What was projected: `draft` (the dispositions not committed yet),
    /// or the derived trajectory's digest.
    pub subject: String,
    /// The derived trajectory projected, when it is one.
    pub derived: Option<String>,
    /// Which dataset's settings it was projected under, in words.
    pub dataset: String,
    /// The model the record is for.
    pub target: String,
    /// Its messages, in order.
    pub messages: Vec<ProjectedMessage>,
    /// The recorded steps the refinement omitted.
    pub omitted: Vec<u64>,
    /// Messages of the record before the refinement.
    pub original_messages: usize,
    /// Messages the refinement omitted.
    pub omitted_messages: usize,
    /// Messages of the record in the loss.
    pub supervised_messages: usize,
    /// Messages of the record that are context.
    pub context_messages: usize,
    /// Its length in the target's tokens; absent when not counted.
    pub tokens: Option<Tokens>,
    /// Why the tokens were not counted, when they were not.
    pub tokens_unavailable: Option<String>,
    /// The training record, as the dataset writes it.
    pub line: String,
    /// For each message, whether it is in the loss.
    pub loss_mask: Vec<bool>,
    /// The record as brain renders it with the target's chat template: per
    /// example, its runs of one loss-mask value; empty when not rendered.
    pub rendered: Vec<Vec<RenderedRun>>,
    /// Why the record was not rendered, when it was not.
    pub template_unavailable: Option<String>,
    /// Its structural problems, in words.
    pub structural: Vec<String>,
    /// Its causal findings, in words: which changed step a later kept one
    /// depends on.
    pub causal: Vec<String>,
    /// Whether it needs a replay before it is evidence of a real execution.
    pub replay_required: bool,
    /// Its evidence class (`original`, `verified-derived`,
    /// `unverified-synthetic`, `invalid`).
    pub evidence: String,
    /// Whether a verified replay of the derived trajectory stands; absent
    /// for what is not a derived trajectory.
    pub replayed: Option<bool>,
    /// What the dataset would leave it out for, in words; empty when it
    /// would be admitted.
    pub exclusions: Vec<String>,
}

/// A trial's refinement as it stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refinement {
    /// The digest of its trace: what its messages are named by.
    pub trace: String,
    /// Each step's effective disposition; a step not listed keeps the
    /// projection's own decision.
    pub effective: BTreeMap<u64, Disposition>,
    /// Every event about the trace, in the order written.
    pub history: Vec<HistoryLine>,
    /// The annotation revision; none before the first disposition or note.
    pub revision: Option<String>,
    /// Every derived trajectory committed from it, oldest first.
    pub revisions: Vec<String>,
    /// The derived trajectory it was last committed as.
    pub committed: Option<String>,
    /// Whether that commit holds every disposition and note since.
    pub committed_current: bool,
    /// Every replay recorded of its derived trajectories, in order.
    pub replays: Vec<ReplayLine>,
    /// Its current record (the latest commit when it is current, the draft
    /// otherwise), or why it cannot be projected.
    pub record: Result<Box<ProjectedRecord>, String>,
    /// Its counterfactuals, in the order made.
    pub counterfactuals: Vec<CounterfactualLine>,
    /// The proposals a model made about it, in the order made.
    pub proposals: Vec<ProposalLine>,
}

impl Refinement {
    /// The message of step `step` of its trace.
    ///
    /// # Errors
    /// The trace's digest does not parse.
    pub fn message(&self, step: u64) -> Result<MessageId, String> {
        format!("{}#{step}", self.trace).parse()
    }
}

/// The word a disposition is shown by.
#[must_use]
pub fn disposition_word(disposition: Disposition) -> &'static str {
    match disposition {
        Disposition::Supervise => "supervise",
        Disposition::ContextOnly => "context only",
        Disposition::Omit => "omit",
    }
}

/// The word a marking is shown by.
#[must_use]
pub fn marking_word(marking: Marking) -> &'static str {
    match marking.disposition() {
        Some(d) => disposition_word(d),
        None => "restore",
    }
}
