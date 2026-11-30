// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that turn documents into tasks a
// model is examined and trained on, each grounded and checked by code, for
// its clients. If your team needs expertise in task synthesis you can trust,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Closed-book tasks from documents, and their answers, run in process.
//!
//! * `task.generate` ([`generate`]) asks a generator model for tasks of the
//!   kinds of a catalogue file from each document, a window of sections at
//!   a time; code admits a task only when its evidence quotes the document
//!   verbatim, it stands on its own, names its subject and is new
//!   ([`splinter_knowledge::tasks`]). Each admitted task is an item
//!   (`task.json`, its kind in `kind.json`, the terms of its document in
//!   `terms.json`), holding the document its evidence is in as a source
//!   store of its own (`sources/`), so the item is graded against it
//!   wherever it goes; `rejected.jsonl` keeps every refusal with its reason.
//!   A kind that runs code is offered the runtime it names, found on the
//!   default search path, in the process sandbox.
//! * `answer.collect` ([`answer`]), run once per task, has the stage's model
//!   answer it closed-book through the one solve every task runs through
//!   ([`splinter_agent::solve::solve`]) and grades the answer with the
//!   verifiers the task's own kind names
//!   ([`splinter_knowledge::tasks::verifiers`]): the same verdicts, under
//!   the same producer names, as everywhere else. A quotation or grounding
//!   check reads the item's own `sources/`; a code check, and the answer
//!   of a kind solved in its runtime, runs in the process sandbox. A judge
//!   grades only where one is given, and none is here; a kind solved in a
//!   workspace, or graded by a check whose evidence or runtime is not
//!   there, is rejected by name. The item holds each attempt's
//!   `experience-N.json` and `verdicts-N.json`, and the task's `sources/`,
//!   so the answers carry the evidence they were graded against.

mod answer;
mod generate;

use std::path::Path;
use std::sync::Arc;

use serde::Serialize;
use splinter_core::factory::operation::{ArtifactKind, Port};
use splinter_sandbox::runtime::RuntimeRegistry;
use splinter_sandbox::{Limits, ProcessSandbox, RuntimeEnvironment, Sandbox};
use splinter_store::sources::SourceStore;
use splinter_store::workspace::Workspace;
use splinter_store::StateRoot;

pub use answer::{Answer, AnswerParams, ANSWER};
pub use generate::{Generate, GenerateParams, GENERATE};

/// An admitted task in its item.
const TASK_FILE: &str = "task.json";

/// The kind of an admitted task, in its item: what its answers are graded
/// by, so no stage reads a catalogue of its own.
const KIND_FILE: &str = "kind.json";

/// The source store, in a task's item, its evidence is in.
const SOURCES_DIR: &str = "sources";

/// The source store at `dir`.
fn source_store(dir: &Path) -> SourceStore {
    SourceStore::new(&Workspace::at(&StateRoot::new(dir.to_path_buf())))
}

/// Those of the runtimes `names` installed here, resolved in a process
/// sandbox under `scratch` that finds interpreters on the default search
/// path.
fn runtimes<'a>(
    scratch: &Path,
    names: impl IntoIterator<Item = &'a str>,
) -> Vec<RuntimeEnvironment> {
    let sandbox: Arc<dyn Sandbox> = Arc::new(ProcessSandbox::new(
        scratch.join("calls"),
        Vec::new(),
        &[],
        Limits::default(),
    ));
    let registry = RuntimeRegistry::builtin();
    let mut found: Vec<RuntimeEnvironment> = Vec::new();
    for name in names {
        if found.iter().all(|env| env.runtime().spec.name != name) {
            found.extend(RuntimeEnvironment::new(&registry, name, Arc::clone(&sandbox)).ok());
        }
    }
    found
}

fn port(name: &str, kind: ArtifactKind, many: bool) -> Port {
    Port {
        name: name.into(),
        kind,
        many,
        optional: false,
    }
}

fn write(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
}
