// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that turn agent experience
// into better local models, for its clients. If your team needs expertise in
// continual learning, agent evaluation or embedding such a system in a
// product, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The one way to embed Splinter.
//!
//! A [`Splinter`] owns what a process shares - the runtime with its loaded
//! models, the trainer, where progress is reported - and hands out a context
//! per command, so an alias that moves between two commands is seen by the
//! second. Every command that writes state runs as a recorded run:
//! [`Splinter::run`] is the one place that wrapping lives.
//!
//! ```no_run
//! use splinter_sdk::ask::ask;
//! use splinter_sdk::vocabulary::model_ref::ModelRef;
//! use splinter_sdk::Splinter;
//!
//! # fn main() -> Result<(), splinter_sdk::Error> {
//! let splinter = Splinter::from_env()?;
//! let answer = ask(
//!     &splinter.context(),
//!     "What does the console print on boot?",
//!     None,
//!     &ModelRef::policy_default(),
//! )?;
//! # let _ = answer;
//! # Ok(())
//! # }
//! ```
//!
//! # What a caller works with
//!
//! * The jobs a process submits to run outside it ([`jobs`]), the
//!   project a researcher works in ([`project`]), its own tasks written,
//!   validated and run without a recipe ([`authoring`]), what a model
//!   should learn and where that stands ([`capabilities`]), the attempts
//!   running now, followed and corrected live through sven ([`attempts`]),
//!   the decisions a person records about what its runs hold ([`review`]),
//!   its recorded trajectories refined message by message
//!   ([`trajectories`]) and transformed into counterfactuals run and
//!   verified ([`counterfactuals`]), and datasets defined once and built across its runs
//!   into immutable, checked snapshots ([`dataset_specs`]).
//! * The commands, one module each - [`ask`],
//!   [`sources`], [`sessions`], [`claims`], [`absorb`], [`tasks`], [`timeline`],
//!   [`solving`], [`verify`], [`critique`], [`datasets`],
//!   [`train`], [`release`], [`lineage`], [`status`], [`doctor`], [`state`],
//!   [`router`], [`goal`] and the rest - with their requests and reports.
//! * `absorb::consolidate` takes a generation of a policy's claims into the
//!   weights, and [`generation`] is what a release records of the generation
//!   it belongs to.
//! * What a command works with: [`Config`], [`Context`], [`Runtime`], the
//!   roles ([`roles`]) and the recorded run ([`runs`]), and the pipeline
//!   engine ([`pipeline`]) a new pipeline is defined on.
//! * The layers a caller reaches into, each under one name: [`vocabulary`]
//!   (what Splinter talks about), [`store`] (durable state), [`measure`]
//!   (verifiers, the release gate), [`data`] (training data from
//!   experience), [`knowledge`] (intake and task generation), [`agent`]
//!   (the sven adapter), [`model`] (the brain adapter) and [`sandbox`].
//!
//! The command line, and every sample, depend on this crate and on nothing
//! else of Splinter's: if they need more, this crate is missing something.

#![warn(missing_docs)]

pub mod attempts;
pub mod authoring;
pub mod capabilities;
pub mod compute;
pub mod counterfactuals;
pub mod curation;
pub mod dataset_specs;
pub mod device;
pub mod endpoint;
pub mod factory;
pub mod jobs;
pub mod project;
pub mod report;
pub mod review;
pub mod seed;
pub mod served_host;
mod splinter;
pub mod training_form;
pub mod trajectories;

pub use crate::jobs::{JobSubmission, JobView, Jobs};
pub use crate::splinter::{Progress, Splinter, SplinterBuilder};

// What a command works with.
pub use splinter_orchestrator::{
    answers, brain_service, cluster, concurrency, config, context, generation, ids, interrupt,
    model_ref, pipeline, releases, roles, runs,
};
pub use splinter_orchestrator::{
    set_brain_defaults, BrainDefaults, Config, Context, OrchestratorError as Error, Runtime,
};

// The commands.
pub use splinter_goal as goal;
pub use splinter_pipelines::{
    absorb, arm_compare, ask, bench, brain_server, budget, checkpoints, claim_quality, claims,
    compare, conversation_policy_gradient, critique, curriculum, datasets, decision_fixtures,
    describe, dialogue, doctor, episodes, erasure, eval, exam, exam_set, experiences, experiment,
    factory_index, graded, harbor, history, hub, improve, judge, lineage, objects, observed,
    policy_used, powered, preflight, raft, rehearsal, release, rerank, reserve, retrieval, router,
    sealed, served_job, serving, sessions, set_import, solving, sources, state, status, tasks,
    tenancy, timeline, train, variants, verify, withdrawals,
};

// Typed, paginated reads of factory runs: what a script, an agent runtime
// or a terminal interface reads a run's state with.
pub use splinter_factory::query;

// The layers, each under one name.
pub use splinter_agent as agent;
pub use splinter_core as vocabulary;
pub use splinter_data as data;
pub use splinter_eval as measure;
pub use splinter_knowledge as knowledge;
pub use splinter_model as model;
pub use splinter_sandbox as sandbox;
pub use splinter_served as served;
pub use splinter_store as store;
