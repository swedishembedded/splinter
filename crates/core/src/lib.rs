// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose every record is
// content-addressed and traceable to its source, for its clients. If your
// team needs expertise in training-data provenance or reproducible
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Splinter's vocabulary: what the rest of the system talks about.
//!
//! * [`digest`] - content addresses, and the canonical form they are
//!   computed over.
//! * [`build`] - the commits, tree state and binary a run was made by.
//! * [`clock`] - the UTC clock records are stamped by, injected so a test
//!   fixes it.
//! * [`concurrency`] - bounded fan-out of independent work, results in item
//!   order.
//! * [`source`] - what Splinter learns from: documents, repositories and
//!   command runs, their parts addressed by content.
//! * [`factory`] - the learning factory's contracts: trials, executions,
//!   products and the identities that make a stage reusable.
//! * [`experience`] - the task a solver is given, and the immutable,
//!   content-addressed record of an attempt at it.
//! * [`extra`] - the namespaced records a trajectory's producer filed in
//!   `extra`, kept verbatim and addressed by digest.
//! * [`harness`] - which conversation of a multi-role harness trial an
//!   experience is, and which model role answered it.
//! * [`claim`] - what a person taught an agent in conversation, as a
//!   proposal, a gated claim tied to the words that taught it, and the
//!   ledger entry that rules on it.
//! * [`annotation`] - what is said about an experience after the fact:
//!   verdicts, step labels and relations. Never a rewrite of the experience.
//!
//! * [`checkpoint`] - the manifest a trainer publishes when it commits a
//!   checkpoint, and the plan its run was launched under.
//! * [`chat`] and [`prompt`] - the shapes a conversation is written in, and the
//!   one system turn every model run on a task is sent.
//! * [`evidence`] - how an executable verdict's evidence reads back.
//! * [`repository_history`] - whether a tool call reads the repository's
//!   history, the rule demonstration curation and failure diagnosis share.
//! * [`outcome`] and [`diagnosis`] - what an attempt came to, and why a failed
//!   one failed: its class, who it is about, and the evidence that decided it.
//! * [`numbers`] - the one reader of the numbers a source, a reference and an
//!   answer state, so admission and grading read a figure the same way.
//! * [`model_ref`] and [`role`] - how a command names a model, and which
//!   model plays which role in a run.
//! * [`dataset`], [`release`] and [`training`] - what names a dataset and a
//!   release, and the record of how a candidate was trained.
//! * [`family`] - what a task family is, how a task of several is named, and
//!   how a split ranks families.
//! * [`kinds`] and [`selfcontained`] - the names tasks travel under, and the
//!   rule that an instruction must stand on its own.
//! * [`longitudinal`] - a participant's irregular history as a file states it
//!   and as it is kept: opaque keys in place of identifiers, provenance on
//!   every item.
//! * [`speech`] - how a speaking persona is described, and the label a
//!   synthetic voice always carries.
//! * [`teaching`] - what a user teaches an agent about what it knows and does:
//!   facts, rules and procedures, kept so they can be taken back.
//! * [`speech_lesson`] - what a user teaches a speaking persona about how to
//!   speak, read from what they said and kept as lessons with a stated
//!   objective.
//! * [`spoken`] - recordings of text, each attached to the record it renders, and
//!   a split that tests on voices and questions never trained on.
//! * [`consent`] - the consent a grant recorded for data: owner, scope, expiry
//!   and grant reference.
//! * [`session_grant`] - the usage record a session's producer files in
//!   `extra`, read as terms.
//! * [`host_review`] - what a host recorded about how an execution turned
//!   out (its gates, the customer's review), read as annotations.
//! * [`terms`] - the terms data came under, combined most-restrictively
//!   over sources and carried to datasets and releases.
//! * [`tool_calls`] - the calls of a trajectory, each with the output it
//!   returned.
//! * [`usage`] - the tokens an attempt's requests processed, and what they
//!   cost: completion plus uncached prompt tokens.
//! * [`verifiability`] - how a reward is established (objective check,
//!   proxy, calibrated judge, human evidence), the provenance every reward
//!   carries, the label a verdict resting on it must bear, and the splits
//!   Splinter produces (never a sealed exam).
//!
//! This crate performs no I/O (the fan-out runs the work it is handed and does none). It knows no store, no model and no agent
//! runtime: it is the language they share, and the invariants every record
//! in it keeps no matter who builds one.

#![warn(missing_docs)]

pub mod annotation;
pub mod baseline;
pub mod build;
pub mod chat;
pub mod checkpoint;
pub mod claim;
pub mod clock;
pub mod concurrency;
pub mod consent;
pub mod correction;
pub mod dataset;
pub mod diagnosis;
pub mod digest;
pub mod evidence;
pub mod experience;
pub mod extra;
pub mod factory;
pub mod family;
pub mod harness;
pub mod host_review;
pub mod improvement;
pub mod job;
pub mod kinds;
pub mod longitudinal;
pub mod model_ref;
pub mod numbers;
pub mod outcome;
pub mod prompt;
pub mod quantile;
pub mod release;
pub mod repository_history;
pub mod revision;
pub mod rewards;
pub mod rng;
pub mod role;
pub mod selfcontained;
pub mod session_grant;
pub mod source;
pub mod speech;
pub mod speech_lesson;
pub mod spoken;
pub mod teaching;
pub mod terms;
pub mod text;
pub mod tool_calls;
pub mod training;
mod training_parallel;
pub mod usage;
pub mod verifiability;
pub mod withdrawal;
