// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that acquire a capability
// from a document or a tool and prove it with evidence. If your team needs
// expertise in agent infrastructure or small-model training loops, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a learning run is carried out with: the configuration, the services a
//! process shares, the context one command works in, the models that play
//! each role, the run record every command that writes state keeps, and the
//! stores a pipeline decides through.
//!
//! * [`brain_service`] - the brain local models are requested from: given,
//!   a server on every node of an allocation, or one on this machine.
//! * [`config`] - the settings, and the only reader of the environment.
//! * [`cluster`] - the batch allocation a process runs inside, and which of
//!   its nodes it uses.
//! * [`concurrency`] - bounded fan-out of work, results in order.
//! * [`context`] - a [`Runtime`] shared by a process and a [`Context`] for
//!   one command.
//! * [`environments`] - the runtimes and workspaces tasks are solved and
//!   checked in.
//! * [`roles`] and [`model_ref`] - who plays each role, and what a model
//!   reference resolves to under the configuration.
//! * [`runs`] - the recorded run and its cross-process cancel.
//! * [`interrupt`] - Ctrl-C and SIGTERM as a cancel of the runs in progress.
//! * [`jobs`] - the controller that submits, observes and reconciles jobs.
//! * [`launcher`] - the launcher the job settings select.
//! * [`pipeline`] - stages run in order over one state, each recorded.
//! * [`project`] - the task repository a researcher works in and the
//!   settings its `splinter.yaml` pins.
//! * [`generation`] - the generation a release belongs to, and a consolidated
//!   checkpoint laid out as a base directory.
//! * [`releases`] and [`answers`] - the release store with its aliases, and
//!   the answers `ask` gave.
//! * [`ids`] - an id, or a unique prefix of one, resolved against what a
//!   store holds.
//! * [`error`] - the error every command reports.
//!
//! The stages and pipelines that compose these belong to
//! `splinter-pipelines`.

#![warn(missing_docs)]

pub mod answers;
pub mod brain_service;
pub mod cluster;
pub mod concurrency;
pub mod config;
pub mod context;
pub mod embedding;
pub mod environments;
pub mod error;
pub mod generation;
pub mod ids;
pub mod interrupt;
pub mod jobs;
pub mod launcher;
mod local_sampling;
pub mod model_ref;
pub mod pipeline;
pub mod project;
mod release_manifest;
pub mod releases;
pub mod roles;
pub mod runs;

pub use config::{set_brain_defaults, BrainDefaults, Config};
pub use context::{Context, Runtime};
pub use error::OrchestratorError;
