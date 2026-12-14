// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that keep a training
// pipeline's runs, trials and traces one keystroke away, for its clients. If
// your team needs expertise in interfaces for machine-learning operations,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! The workbench without a terminal: everything the terminal interface shows
//! and does, as plain data and pure functions over it.
//!
//! This crate owns:
//!
//! - the **read model** ([`model`]): runs, their stages with state and reuse
//!   origin, trials, one trial's conversation as steps, a run's events; every
//!   value that was not measured, is still loading, went stale or is unknown
//!   says so ([`value`]), never `0`;
//! - the **readers** ([`read`]) that fill it through the SDK, behind one trait
//!   so a paged query interface can replace them, and the **demo project**
//!   ([`demo`]) made by running real recipes on a scripted worker and trainer;
//! - the **interaction state** ([`state`]), the commands and their key
//!   bindings ([`bindings`]: one table generates the help screen and the
//!   status hints), input ([`input`]), navigation history ([`nav`]), the
//!   filter language ([`filter`]) and the command line ([`command`]);
//! - the **reducer** ([`reduce`]): an event and the model in, the state
//!   changed and the effects to perform out, with no I/O and no clock; and
//!   the **projections** ([`project`]) a renderer draws: rows by view after
//!   filter and sort, the conversation as wrapped lines, the pane geometry
//!   ([`geometry`]) shared by drawing and by the mouse.
//!
//! - the **control** ([`control`]): every action the workbench takes on the
//!   project, as a request performed by the SDK operation its CLI verb
//!   calls, and the form a run is started from ([`form`]), its bindings
//!   document typed in a small editor ([`editor`]), and the documents a
//!   person edits as a form beside their YAML ([`document`]): the project's
//!   configuration first.
//!
//! It depends on the SDK and on plain libraries only: no terminal crate.
//! Every string read from a run passes [`sanitize`] before it is projected.

#![warn(missing_docs)]

pub mod bindings;
pub mod command;
pub mod control;
pub mod demo;
pub mod document;
pub mod editor;
pub mod event;
pub mod filter;
pub mod form;
pub mod geometry;
pub mod history;
pub mod ids;
pub mod input;
pub mod menu;
pub mod model;
pub mod nav;
pub mod project;
pub mod read;
pub mod reducer;
pub mod sanitize;
pub mod slots;
pub mod state;
pub mod value;

pub use event::{Effect, Event, Subscription, Update};
pub use model::Model;
pub use reducer::reduce;
pub use state::State;
