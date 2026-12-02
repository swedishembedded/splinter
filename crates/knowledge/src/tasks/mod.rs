// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that turns
// any source into verifiable training tasks, for its clients. If your team
// needs expertise in synthetic task generation or verifier design, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Model-driven task generation: a generator model proposes tasks of a
//! [`TaskKind`] from a source's sections, and code decides which are
//! admitted.
//!
//! [`ModelTaskGenerator::generate`] asks the model once per kind,
//! closed-book through the same solve every task runs through, for tasks
//! in one strict JSON shape, which the prompt spells out. Nothing the model says about a
//! task is trusted; each candidate is admitted only when:
//!
//! 1. its reply parses, and it is within the requested count;
//! 2. its evidence cites sections it was shown, each quote is found
//!    verbatim in its section (for a kind whose reference is the source
//!    author's own words, a section cited without a quote is narrowed to
//!    where the reference lies in it), and the evidence spans the kind's
//!    `min_sections` distinct sections; every span names the source part
//!    ([`Span::in_part`](splinter_core::experience::Span::in_part)) and
//!    resolves through the source store;
//! 3. it carries the material its kind requires, and an open-book kind's
//!    material is in the instruction verbatim;
//! 4. its instruction stands on its own
//!    ([`splinter_core::selfcontained::check_self_contained`]): for a closed-book kind the
//!    evidence counts as material the student does not see;
//! 5. it names its subject, when its kind must
//!    ([`TaskKind::names_subject`]): `subject` is the product, document,
//!    tool, component or version the question is about, it is in the
//!    instruction (case, whitespace and code markup aside), and the source's identity
//!    ([`SourceIdentity`]) or a cited section names it. A question that
//!    does not say what it is about has a different answer for every
//!    product, and a model trained on one of them answers it wrongly for
//!    the rest;
//! 6. it is new to the batch: not the same instruction once lower-cased
//!    with whitespace collapsed, and not overlapping an admitted one's word
//!    shingles at [`GenerationPolicy::max_overlap`] or more ([`dedup`], the
//!    one near-duplicate rule, which training-set selection reuses). A
//!    repeat of an admitted question of the same subject whose grounded
//!    reference disagrees with it is a contradiction: both are refused
//!    ([`dedup::contradicts`], for kinds with one exact answer,
//!    [`TaskKind::exact_answer`]);
//! 7. it is grounded: a text answer by the evidence's words
//!    ([`grounding`]); a computed answer by running it - a program
//!    reference must pass the task's executable checks in the sandbox and
//!    every generated test must be admitted by mutation validation, and
//!    shown code must print the reference output.
//!
//! What was admitted and what was rejected, by [`Rejection`] and by kind,
//! is the [`GenerationReport`].

pub mod arithmetic;
mod builtin_kinds;
pub mod catalogue_file;
mod cited;
mod corrections;
mod fit;
pub mod generator;
pub mod grounding;
pub mod kind;
pub mod workspace;

pub mod dedup;
pub mod variants;
pub mod verifiers;
pub mod windows;

mod admit;
mod generate_error;
pub mod propose;
pub mod reply;
mod shown;
mod units;

use std::collections::BTreeMap;
use std::time::Duration;

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::experience::Task;

pub use admit::relabelled_from_execution;
pub use corrections::MAX_CORRECTIONS;
pub use generate_error::GenerateError;
pub use generator::{
    ModelTaskGenerator, SourceIdentity, SourceText, GENERATION_METHOD, MAX_LISTED_CHARS,
    MAX_LISTED_INSTRUCTIONS,
};
pub use kind::{
    AnswerForm, Catalogue, Focus, KindError, Material, SolverEnvironment, TaskKind, VerifierKind,
    TAUGHT,
};
pub use variants::{can_vary, DEFAULT_VARIANTS_PER_TASK};
pub use windows::{windows, windows_within, SECTIONS_PER_REQUEST};

/// The generator's name in a task's provenance, before the model identity.
pub const GENERATOR: &str = "splinter-knowledge/model-tasks@1";

/// The most tasks one request asks for, by default.
pub const DEFAULT_TASKS_PER_REQUEST: usize = 8;

/// The share of a text reference's content words its evidence must carry,
/// by default.
pub const DEFAULT_MIN_SUPPORT: f64 = 0.8;

/// Words in a shingle, by default.
pub const DEFAULT_SHINGLE_WORDS: usize = 3;

/// The shingle overlap at which an instruction is a near duplicate, by
/// default.
pub const DEFAULT_MAX_OVERLAP: f64 = 0.8;

/// How many times a malformed reply is sent back for correction, by
/// default.
pub const DEFAULT_REPAIRS: u32 = 1;

/// How long one request to the generator model may take, by default.
pub const DEFAULT_REQUEST_DEADLINE: Duration = Duration::from_secs(600);

/// The output tokens one request for a batch of text may generate: room for
/// a whole batch. A request that names no budget gets its model's own
/// default, which for a local model is a few hundred tokens and cuts a batch
/// off mid-reply.
pub const DEFAULT_REQUEST_MAX_OUTPUT_TOKENS: u64 = 6144;

/// The output tokens one task of a reply takes at the most: its instruction,
/// reference, subject, evidence and the JSON around them, with a check or a
/// test of code beside them for the kinds that carry one. A request for
/// `tasks_per_request` tasks may generate that many times this, and no more
/// than the context leaves: a model asked for the whole room of its context
/// writes until the context is full.
pub const REPLY_TOKENS_PER_TASK: u64 = 512;

/// The output tokens one request may spend on reasoning, beside its answer,
/// when the model is asked to think and the stage states no allowance.
pub const DEFAULT_REASONING_TOKENS: u64 = 4096;

/// The most bytes of sections one request shows by default: a short document
/// is one window, a longer one a few, each small enough that a small model
/// keeps its answers tied to what it was shown.
pub const DEFAULT_WINDOW_BYTES: usize = 4096;

/// The least a window may be: each section is framed by about a hundred bytes
/// of position and JSON, so a smaller window leaves a section next to no text
/// and a longer one is cut into pieces of a few bytes.
pub const LEAST_WINDOW_BYTES: usize = 256;

/// How many requests for different kinds of task are put to the model at
/// once, by default: one, since a model on a single device answers one thing
/// at a time. A model that batches, or is reached over an API, takes more.
pub const DEFAULT_REQUESTS_IN_FLIGHT: usize = 1;

/// The parameters of generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationPolicy {
    /// The most tasks one request asks for, fewer where the window holds
    /// fewer sentences ([`SourceText::sentences`]); further tasks in a reply
    /// are rejected.
    pub tasks_per_request: usize,
    /// The share of a text reference's content words its evidence must
    /// carry, in `[0, 1]`.
    pub min_support: f64,
    /// Words in a shingle; at least one.
    pub shingle_words: usize,
    /// The shingle overlap at which an instruction is a near duplicate, in
    /// `(0, 1]`.
    pub max_overlap: f64,
    /// How long one request may take.
    pub deadline: Duration,
    /// Output tokens one request may generate for its answer; `None` is what
    /// the tasks it asks for need ([`GenerationPolicy::reply_cap`]).
    pub max_output_tokens: Option<u64>,
    /// Output tokens one request may spend on reasoning before the answer,
    /// beside [`Self::max_output_tokens`]: nonzero for a model asked to think,
    /// whose reasoning block would otherwise use up the answer's room and cut
    /// the reply off. Zero for a model that does not.
    pub reasoning_tokens: u64,
    /// How many times a reply that is not the shape is sent back to the
    /// model for correction, within the request's deadline and budget.
    pub repairs: u32,
    /// How many requests, one per kind, may be with the model at once; at
    /// least one. The proposals are admitted in the order of the kinds
    /// however the answers arrive.
    pub requests_in_flight: usize,
    /// The most bytes of sections one request shows (a section over it is cut
    /// to it); at least [`LEAST_WINDOW_BYTES`].
    pub window_bytes: usize,
}

impl Default for GenerationPolicy {
    /// The `DEFAULT_*` constants.
    fn default() -> Self {
        Self {
            tasks_per_request: DEFAULT_TASKS_PER_REQUEST,
            min_support: DEFAULT_MIN_SUPPORT,
            shingle_words: DEFAULT_SHINGLE_WORDS,
            max_overlap: DEFAULT_MAX_OVERLAP,
            deadline: DEFAULT_REQUEST_DEADLINE,
            max_output_tokens: None,
            reasoning_tokens: 0,
            repairs: DEFAULT_REPAIRS,
            requests_in_flight: DEFAULT_REQUESTS_IN_FLIGHT,
            window_bytes: DEFAULT_WINDOW_BYTES,
        }
    }
}

impl GenerationPolicy {
    /// The output tokens one request may generate: the limit the policy
    /// states, else [`REPLY_TOKENS_PER_TASK`] for each task a request asks
    /// for, and the reasoning allowance beside either.
    #[must_use]
    pub fn reply_cap(&self) -> u64 {
        self.max_output_tokens
            .unwrap_or(REPLY_TOKENS_PER_TASK.saturating_mul(self.tasks_per_request as u64))
            .saturating_add(self.reasoning_tokens)
    }

    /// Refuses a parameter out of its range.
    pub fn validate(&self) -> Result<(), GenerateError> {
        let refuse =
            |name: &'static str, reason: String| Err(GenerateError::Parameter { name, reason });
        if self.tasks_per_request == 0 {
            return refuse("tasks_per_request", "at least one task per request".into());
        }
        if !(0.0..=1.0).contains(&self.min_support) {
            return refuse(
                "min_support",
                format!("{} is not in [0, 1]", self.min_support),
            );
        }
        if self.requests_in_flight == 0 {
            return refuse(
                "requests_in_flight",
                "at least one request at a time".into(),
            );
        }
        if self.window_bytes < LEAST_WINDOW_BYTES {
            return refuse(
                "window_bytes",
                format!(
                    "{} bytes leave a section next to no text beside its framing; a window \
                     holds at least {LEAST_WINDOW_BYTES}",
                    self.window_bytes
                ),
            );
        }
        if self.shingle_words == 0 {
            return refuse("shingle_words", "a shingle has at least one word".into());
        }
        if !(self.max_overlap > 0.0 && self.max_overlap <= 1.0) {
            return refuse(
                "max_overlap",
                format!("{} is not in (0, 1]", self.max_overlap),
            );
        }
        Ok(())
    }
}

/// Why a proposed task was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rejection {
    /// The reply is not the required shape (the whole reply counts once).
    Malformed,
    /// The model run ended without a reply (a deadline, a budget).
    NoReply,
    /// More tasks than were asked for.
    OverCount,
    /// Evidence cites a section the model was not shown, or none at all.
    UnknownSection,
    /// A quote is not found verbatim in the section it cites.
    QuoteNotFound,
    /// The evidence spans fewer distinct sections than the kind needs.
    TooFewSections,
    /// An evidence span does not resolve through the source store.
    Unresolved,
    /// Material the kind requires is missing, or a check expects nothing.
    MissingMaterial,
    /// An open-book kind's material is not in the instruction, or a
    /// closed-book kind's candidate carries material to show.
    MaterialNotShown,
    /// The instruction does not stand on its own.
    NotSelfContained,
    /// The instruction is not in the form the kind asks for: the opening of
    /// a conversation speaks as a person to the writer, and does not ask
    /// about them.
    WrongForm,
    /// A text reference is not supported by its evidence.
    Ungrounded,
    /// A kind whose reference is the source author's own words has a
    /// reference that is not a passage of its evidence word for word.
    NotQuoted,
    /// A computed number's reference is not the result of combining numbers
    /// its evidence states: it is stated outright (a lookup) or invented.
    NotDerived,
    /// The reference is one its kind's code verifier cannot grade: every
    /// answer to the task would be abstained on, in every arm.
    Ungradable,
    /// A computed reference does not pass its own checks.
    ChecksFailed,
    /// A generated test fails the reference or survives its mutants.
    TestNotAdmitted,
    /// The instruction repeats an admitted one.
    Duplicate,
    /// The instruction nearly repeats an admitted one.
    NearDuplicate,
    /// A variant's reference is not the original's: it asks about another
    /// fact.
    ReferenceChanged,
    /// The instruction does not name what it is about: no subject, a
    /// subject the instruction does not contain, or one neither the source
    /// nor the cited sections name. A variant must keep the original's.
    NoSubject,
    /// It asks an admitted question of the same subject and gives another
    /// answer; both are refused, since at least one of them is wrong.
    Contradiction,
    /// The task fails the store's validation (an empty instruction).
    Invalid,
}

impl Rejection {
    /// What to tell a generator whose proposals were refused for this
    /// reason, so that the next ones are not; `None` for a refusal that is
    /// no fault of the proposal (a deadline, an empty reply) or that nothing
    /// said could correct.
    #[must_use]
    pub fn advice(self) -> Option<&'static str> {
        match self {
            Self::NotSelfContained => Some(
                "An instruction must stand on its own: name the person, place or thing it is \
                 about, and never say \"the letter\", \"the writer\", \"the author\", \"the \
                 passage\" or \"the document\" - someone who has never seen the source must \
                 understand it.",
            ),
            Self::WrongForm => Some(
                "Write each opening as a person speaking to the writer, in the first or \
                 second person: their own situation, a decision, a question put to the writer \
                 (\"I ... how do you ...\"). Never ask about the writer (\"What does he say \
                 about ...\", \"What did Jefferson think of ...\").",
            ),
            Self::NoSubject => Some(
                "Name the subject in the instruction in the words the source uses for it, \
                 letter for letter as it is written in `subject`: a specific person, place, \
                 event, product or matter, never a generic word like \"letter\" or \"the \
                 writer's view\".",
            ),
            Self::QuoteNotFound => Some(
                "Copy each quote word for word from the section it cites: do not paraphrase, \
                 correct or shorten it.",
            ),
            Self::NotQuoted => Some(
                "The reference must be a passage of the cited sections copied word for word, \
                 not a summary of one.",
            ),
            Self::Ungrounded => Some(
                "The reference must be stated by the cited evidence itself, not inferred from \
                 it or added to it.",
            ),
            Self::NotDerived => Some(
                "The reference of an arithmetic task is a number the sections do not state: \
                 ask for the sum, difference, product, quotient or percentage of quantities they \
                 (or your question) state, name that operation in the question, give the \
                 result alone, and state in `working` the expression that gives it: each quote copied \
                 word for word and holding one number, the last operation the one the question \
                 names.",
            ),
            Self::Ungradable => Some(
                "Where a kind's reference is a number, write the number alone (\"12\", never \
                 \"12 galleries\", a name or a time); where it is a count of lines, write the \
                 count alone as digits.",
            ),
            Self::Duplicate | Self::NearDuplicate => Some(
                "Ask about something the tasks already written do not: another matter, \
                 another passage.",
            ),
            _ => None,
        }
    }
}

/// A task a generator admitted.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedTask {
    /// The task.
    pub task: Task,
    /// What it is about, as its instruction names it; `None` for a kind
    /// that names no subject ([`TaskKind::names_subject`]).
    pub subject: Option<String>,
    /// Who generated it: [`GENERATOR`] and the model identity, as an
    /// experience's provenance records a generator.
    pub generator: String,
    /// The digest of the prompt the model was sent.
    pub prompt: Digest,
}

/// A proposed task that was not admitted.
#[derive(Clone, Debug, PartialEq)]
pub struct RejectedTask {
    /// The kind it was proposed as.
    pub kind: String,
    /// Its position in the reply (0 for a whole reply).
    pub index: usize,
    /// Why.
    pub reason: Rejection,
    /// What exactly failed.
    pub detail: String,
}

/// Admitted and rejected tasks of one kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KindCounts {
    /// Tasks admitted.
    pub admitted: usize,
    /// Proposals rejected (a malformed reply counts once).
    pub rejected: usize,
}

/// What one batch of generation produced.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenerationReport {
    /// The admitted tasks, in the order they were proposed.
    pub admitted: Vec<GeneratedTask>,
    /// Rejections counted by reason, in reason order.
    pub rejected: Vec<(Rejection, usize)>,
    /// Counts per kind name.
    pub per_kind: BTreeMap<String, KindCounts>,
    /// Every rejection, with what failed.
    pub rejections: Vec<RejectedTask>,
    /// Every request put to the model, in the order of the kinds.
    pub calls: Vec<CallRecord>,
}

/// One request put to the generator model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallRecord {
    /// The kind of task asked for.
    pub kind: String,
    /// The digest of what the model was shown (the brief and its input).
    pub prompt: Digest,
    /// The size of what the model was shown, in bytes.
    pub prompt_bytes: usize,
    /// How long the request waited for the model's endpoint to take it.
    pub queued: Duration,
    /// How long the request took from the moment the endpoint took it,
    /// repairs included.
    pub elapsed: Duration,
    /// What came of it.
    pub outcome: CallOutcome,
}

/// What a request to the generator model came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallOutcome {
    /// The model replied in the shape asked for, proposing `candidates`
    /// tasks.
    Replied {
        /// Tasks in the reply, before admission.
        candidates: usize,
    },
    /// There was no usable reply.
    Declined {
        /// What the declined request is counted under.
        rejection: Rejection,
    },
}

impl GenerationReport {
    /// How many proposals were rejected for `reason`.
    #[must_use]
    pub fn count(&self, reason: Rejection) -> usize {
        self.rejected
            .iter()
            .find(|(r, _)| *r == reason)
            .map_or(0, |(_, n)| *n)
    }

    fn admit(&mut self, kind: &str, task: GeneratedTask) {
        self.per_kind.entry(kind.to_string()).or_default().admitted += 1;
        self.admitted.push(task);
    }

    /// Takes back the admitted task `id`, proposed at `index` of a reply
    /// for `kind`, now refused for `reason`.
    fn withdraw(
        &mut self,
        kind: &str,
        index: usize,
        id: &Digest,
        reason: Rejection,
        detail: String,
    ) {
        let Some(at) = self.admitted.iter().position(|g| &g.task.task.id == id) else {
            return;
        };
        self.admitted.remove(at);
        self.per_kind.entry(kind.to_string()).or_default().admitted -= 1;
        self.reject(kind, index, reason, detail);
    }

    fn reject(&mut self, kind: &str, index: usize, reason: Rejection, detail: String) {
        self.per_kind.entry(kind.to_string()).or_default().rejected += 1;
        match self.rejected.binary_search_by_key(&reason, |(r, _)| *r) {
            Ok(at) => self.rejected[at].1 += 1,
            Err(at) => self.rejected.insert(at, (reason, 1)),
        }
        self.rejections.push(RejectedTask {
            kind: kind.to_string(),
            index,
            reason,
            detail,
        });
    }
}
