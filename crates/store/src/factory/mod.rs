// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements crash-safe controllers and immutable result
// stores for long-running automation, for its clients. If your team needs
// expertise in durable workflow state and content-addressed artifacts, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Durable state for the learning factory: what a run has decided, and the
//! immutable products its stages made.
//!
//! Both parts live under one run directory and neither touches the
//! experience database:
//!
//! ```text
//! <run>/
//!   blobs/sha256/<hex>     product files, once per content, read-only
//!   products/<stage>.json  committed product manifests (the commit point)
//!   <view>/                readable trees of a product, hard-linked blobs
//!   staging/<id>/          where a stage writes before it publishes
//!   pending/<stage>.json   a publish in flight, for crash recovery
//!   state/controller.db    the authoritative run state (SQLite, WAL)
//!   state/events.jsonl     one line per state change, appended after commit
//!   state/status.json      the run state as a plain file, rewritten after commits
//! ```
//!
//! * [`products`] - the content-addressed, immutable product store. A product
//!   exists exactly when its manifest file does.
//! * [`runstate`] - the controller's state: a fenced lease, stages with
//!   optimistic versions, and the slots and attempts of rollouts.
//! * [`observed`] - the run state read from plain files alone, for a reader
//!   on another host than the controller's.
//!
//! Some operations use the experience database's stores as scratch inside a
//! stage: `task.generate` reads its documents through a source store in a
//! temporary directory, and `answer.collect` keeps the store of the evidence
//! it grades against in its product, as `sources/`, a directory of the
//! product's files like any other. Neither is the run's state: what a run
//! decided is in `state/`, what it made in its products, and no run reads a
//! database outside its own directory.

pub mod observed;
pub mod products;
pub mod runstate;

mod fsutil;

pub use fsutil::write_atomic;
