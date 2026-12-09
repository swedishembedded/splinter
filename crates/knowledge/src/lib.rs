// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Knowledge intake: what Splinter learns from is captured as a source, and
//! a source becomes tasks and training records, one stage per module.
//!
//! * [`capture`] - a document, a repository tree or a command run captured
//!   as an immutable source for the source store.
//! * [`session`] - a captured session read as text addressable by step.
//! * [`sections`] - a text split into addressable byte ranges: at headings
//!   for Markdown, at paragraphs otherwise.
//! * [`source_text`] - a stored source part read as text, split into its
//!   sections, with the identity it is shown under: the one reader of a
//!   part's text.
//! * [`claims`] - what a person taught an agent in conversation: proposals
//!   by a model, rulings by code, and the ledger that keeps them.
//! * [`corpus`] - the one document reader: a plain tree or a prepared corpus
//!   read alike, families of editions, and secrets scrubbed.
//! * [`concepts`] - the concepts a task exercises: those it declares, else
//!   the (source, section) pairs its evidence falls in, else its kind.
//! * [`material`] - what a teacher is shown of a task: the source
//!   sections its evidence falls in, its passages and hints - never its
//!   reference.
//! * [`redact`] - secrets removed from text before it is stored or shown
//!   to a model.
//! * [`retrieve`] - the passages of the sources that bear on a query:
//!   lexical and semantic ranking, fused.
//! * [`factory`] - a learning objective compiled into validated, versioned
//!   training environments: verifiability classes, task-folder artifacts,
//!   generator plugins, admission gates and a verifier red team.
//! * [`gates`] - the text rules a generated task is held to: instruction
//!   normalisation for duplicate detection, and numbers traceable to the
//!   evidence.
//! * [`terms`] - the numbers, names and quoted terms of a statement that the
//!   words it rests on must carry: the rule that admits a claim, and the
//!   verifier that holds an answer to it.
//! * [`denoise`] - a passage of a source part, corrupted, as a task to
//!   restore it: the first task generator feeding the experience store.
//! * [`goal`] - which sections of a raw corpus to learn from for a goal,
//!   chosen under a budget with the reason for each decision.
//! * [`objects`] - typed knowledge objects (rules, thresholds, deadlines,
//!   exceptions, procedure steps, behaviour traits) proposed by a model with the
//!   quote each rests on, and admitted by code: every number traceable to the
//!   quote, conflicts flagged, never merged.
//! * [`codebook`] - what a record file's variables mean, as published.
//! * [`harmonize`] - a variable mapped onto a shared concept, proposed by a
//!   model with the codebook words it relied on and admitted by code.
//! * [`tabular`] - record files as columns: the SAS transport format
//!   public survey and cohort data are distributed in.
//! * [`tasks`] - tasks of many kinds proposed by a generator model and
//!   admitted by code: grounded in the source, self-contained, checked by
//!   running them where the answer is computed, and new to their batch.
//! * [`rehearsal`] - general tasks for a base model to answer so its own
//!   answers can be replayed beside new training: sums and format requests
//!   built by code with fresh numbers, the brief a model writes general
//!   requests from, and the admission that keeps every anchor task and its
//!   near copies out.
//! * [`skills`] - the skill graph of a body of documentation: skills
//!   grounded in sections, with the constraints and requirements the text
//!   states and the skills each uses, read by rule or proposed by a model and
//!   admitted by code, versioned by content address.
//! * [`stance`] - the code checks a stance pair rests on: a fact's keys, a
//!   falsehood made by replacing one, whether a reply holds the true value or
//!   adopts the false one, and whether it invents a term or declines.

#![warn(missing_docs)]

pub mod advice;
pub mod capture;
pub mod claims;
pub mod codebook;
pub mod concepts;
pub mod corpus;
pub mod denoise;
pub mod factory;
pub mod gates;
pub mod goal;
pub mod harmonize;
pub mod material;
pub mod objects;
pub mod redact;
pub mod rehearsal;
pub mod retrieve;
pub mod sections;
pub mod session;
pub mod skills;
pub mod source_text;
pub mod stance;
pub mod survey;
pub mod tabular;
pub mod tasks;
pub mod terms;
