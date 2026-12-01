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
//!   grades only where one is given (`judge`, a model role of another
//!   identity than the answering model, held to the precision its
//!   `calibration` measured: [`crate::judge_ops`]); a kind solved in a
//!   workspace, or graded by a check whose evidence or runtime is not
//!   there, or by a judge alone where none is given, is rejected by name.
//!   As a teacher (`role: teacher`) the model is shown the task's evidence
//!   beside the instruction and its solves are recorded as a teacher's; bound
//!   to a `candidate`, the stage's model is served with that candidate's
//!   adapter. The item holds each attempt's `experience-N.json`,
//!   `verdicts-N.json` and `usage-N.json` (the tokens the provider
//!   reported), the task's `sources/` and its `terms.json`, so the answers
//!   carry the evidence they were graded against and the terms of the
//!   document it came from.

mod answer;
mod generate;
mod grading;

use std::path::Path;
use std::sync::Arc;

use serde::Serialize;
use splinter_core::annotation::Annotation;
use splinter_core::experience::Experience;
use splinter_core::factory::operation::{ArtifactKind, Port};
use splinter_sandbox::runtime::RuntimeRegistry;
use splinter_sandbox::{Limits, ProcessSandbox, RuntimeEnvironment, Sandbox};
use splinter_store::sources::SourceStore;
use splinter_store::workspace::Workspace;
use splinter_store::StateRoot;

pub use answer::{Answer, AnswerParams, Role, ANSWER};
pub use generate::{Generate, GenerateParams, GENERATE};

/// An admitted task in its item.
pub(crate) const TASK_FILE: &str = "task.json";

/// The kind of an admitted task, in its item: what its answers are graded
/// by, so no stage reads a catalogue of its own.
pub(crate) const KIND_FILE: &str = "kind.json";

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

/// An attempt an answer item holds, with the verdicts it was graded by.
pub(crate) struct Attempt {
    /// Which attempt of the task, from zero.
    pub number: usize,
    /// The answer.
    pub experience: Experience,
    /// Every verdict on it.
    pub notes: Vec<Annotation>,
}

fn attempt_file(kind: &str, number: impl std::fmt::Display) -> String {
    format!("{kind}-{number}.json")
}

/// The attempts of the answer item at `dir`, in order.
///
/// # Errors
/// A file of an attempt cannot be read.
pub(crate) fn read_attempts(dir: &Path) -> Result<Vec<Attempt>, String> {
    fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
    let mut attempts = Vec::new();
    for number in 0.. {
        let experience = dir.join(attempt_file("experience", number));
        if !experience.is_file() {
            break;
        }
        attempts.push(Attempt {
            number,
            experience: read(&experience)?,
            notes: read(&dir.join(attempt_file("verdicts", number)))?,
        });
    }
    Ok(attempts)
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
