// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in turning
// repositories, documentation and recorded work into agent tasks, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The recipe that makes tasks from a repository, documents or recorded
//! sessions, so that importing from them takes one step: the run's
//! [`TASKS_STAGE`] stage holds the tasks, which are proposed to the project
//! when the run commits ([`crate::task_proposals::propose_on_completion`]).
//!
//! - **A repository**: `task.mutate` seeds faults into the files its own
//!   tests cover at one commit and keeps each fault the tests catch as a
//!   repair task.
//! - **Documents**: `source.ingest` splits them into sections; an `agent`
//!   stage shows the author model each section and asks for whole tasks
//!   (`std:prompts/propose-tasks@1.md`, replies held to
//!   `std:schemas/tasks@1.json`); `practice.propose` keeps each one that
//!   passes its shape checks and does not quote its answer, as a manifest
//!   graded by its expected files.
//! - **Sessions**: `source.sessions` reads each recorded sven session as one
//!   section (its secrets handled, its terms held), and the author is asked
//!   the same way (`std:prompts/propose-tasks-from-session@1.md`).

use std::path::Path;

use crate::task_run::{map, value, yaml};

/// The stage whose product holds the tasks.
pub const TASKS_STAGE: &str = "tasks";

/// The model role that writes the tasks from documents or sessions.
pub const AUTHOR_ROLE: &str = "author";

/// The instruction the author is given for a section of documents.
pub const DOCUMENTS_PROMPT: &str = "std:prompts/propose-tasks@1.md";

/// The instruction the author is given for a recorded session.
pub const SESSIONS_PROMPT: &str = "std:prompts/propose-tasks-from-session@1.md";

/// The schema the author's reply is held to.
pub const SCHEMA: &str = "std:schemas/tasks@1.json";

/// Output tokens the author may spend on one reply.
pub const MAX_OUTPUT_TOKENS: u64 = 16_000;

/// How long the author's call on one section may take, every correction
/// included.
pub const DEADLINE_SECONDS: u64 = 900;

/// Where tasks are made from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Generator {
    /// A git repository whose tests catch the faults seeded into it.
    Repository {
        /// The repository, relative to the project or absolute.
        path: String,
        /// The commit, by its full hash ([`resolve_revision`]).
        revision: String,
        /// The most tasks to keep; the generator's bound when unset.
        max_tasks: Option<usize>,
        /// The seed the held-out families are drawn by.
        seed: u64,
    },
    /// Documents, relative to the project: a file or a directory.
    Documents {
        /// Where they are.
        path: String,
    },
    /// Recorded sven sessions, relative to the project: a session store or
    /// a copy of it.
    Sessions {
        /// Where they are.
        path: String,
        /// Remove the secrets the filter recognises from every session.
        redact: bool,
        /// The usage policy of a session without a usage record of its own.
        usage_policy: Option<String>,
    },
}

/// Tasks made from one source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskImport {
    /// Where they are made from.
    pub from: Generator,
    /// The author model's reference, for documents and sessions.
    pub author: Option<String>,
    /// The environment file the tasks of documents and sessions run in.
    pub environment: String,
}

impl TaskImport {
    /// The family the tasks are of: the kind of source they came from.
    #[must_use]
    pub fn family(&self) -> &'static str {
        match self.from {
            Generator::Repository { .. } => "repository",
            Generator::Documents { .. } => "documents",
            Generator::Sessions { .. } => "sessions",
        }
    }

    /// The recipe; its [`TASKS_STAGE`] stage holds the tasks.
    ///
    /// # Errors
    /// Documents or sessions without an author.
    pub fn recipe(&self) -> Result<String, String> {
        let mut document = vec![
            ("schema", value("splinter.recipe/v2")),
            ("name", value(format!("tasks-import-{}", self.family()))),
        ];
        let (path, sections, prompt) = match &self.from {
            Generator::Repository {
                path,
                revision,
                max_tasks,
                seed,
            } => {
                let mut with = vec![("repository", value(path)), ("revision", value(revision))];
                if let Some(max) = max_tasks {
                    with.push(("max_tasks", value(max)));
                }
                with.push(("seed", value(seed)));
                let stage = map(vec![
                    ("id", value(TASKS_STAGE)),
                    ("uses", value("task.mutate")),
                    ("with", map(with)),
                ]);
                document.push(("stages", serde_yaml::Value::Sequence(vec![stage])));
                document.push(("outputs", outputs()));
                return Ok(yaml(&map(document)));
            }
            Generator::Documents { path } => (
                path,
                map(vec![
                    ("id", value("sections")),
                    ("uses", value("source.ingest")),
                    ("inputs", map(vec![("documents", value("$inputs.source"))])),
                ]),
                DOCUMENTS_PROMPT,
            ),
            Generator::Sessions {
                path,
                redact,
                usage_policy,
            } => {
                let mut with = vec![("redact", value(redact))];
                if let Some(policy) = usage_policy {
                    with.push(("usage_policy", value(policy)));
                }
                (
                    path,
                    map(vec![
                        ("id", value("sections")),
                        ("uses", value("source.sessions")),
                        ("inputs", map(vec![("sessions", value("$inputs.source"))])),
                        ("with", map(with)),
                    ]),
                    SESSIONS_PROMPT,
                )
            }
        };
        let author = self
            .author
            .as_deref()
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                format!(
                    "author is missing: the model that writes tasks from the {}",
                    self.family()
                )
            })?;
        let proposed = map(vec![
            ("id", value("proposed")),
            ("uses", value("agent")),
            ("foreach", value("$stages.sections.sections")),
            ("inputs", map(vec![("input", value("$item"))])),
            (
                "with",
                map(vec![
                    ("instruction", value(prompt)),
                    ("output_schema", value(SCHEMA)),
                    ("model", value(AUTHOR_ROLE)),
                    ("max_output_tokens", value(MAX_OUTPUT_TOKENS)),
                    ("deadline_seconds", value(DEADLINE_SECONDS)),
                ]),
            ),
        ]);
        let made = map(vec![
            ("id", value(TASKS_STAGE)),
            ("uses", value("practice.propose")),
            (
                "inputs",
                map(vec![("proposals", value(vec!["$stages.proposed.output"]))]),
            ),
            (
                "with",
                map(vec![
                    ("environment", value(&self.environment)),
                    ("family", value(self.family())),
                ]),
            ),
        ]);
        document.push((
            "inputs",
            map(vec![(
                "source",
                map(vec![("kind", value("files")), ("path", value(path))]),
            )]),
        ));
        document.push(("models", map(vec![(AUTHOR_ROLE, value(author))])));
        document.push((
            "stages",
            serde_yaml::Value::Sequence(vec![sections, proposed, made]),
        ));
        document.push(("outputs", outputs()));
        Ok(yaml(&map(document)))
    }
}

fn outputs() -> serde_yaml::Value {
    map(vec![(
        "tasks",
        value(format!("$stages.{TASKS_STAGE}.tasks")),
    )])
}

/// The full hash of the commit `revision` (a branch, a tag, an abbreviated
/// hash, `HEAD`) names in the git repository `repository`.
///
/// # Errors
/// The repository cannot be read or names no such commit.
pub fn resolve_revision(repository: &Path, revision: &str) -> Result<String, String> {
    let output = splinter_knowledge::capture::git::read_only(repository)
        .args(["rev-parse", "--verify", "--end-of-options"])
        .arg(format!("{revision}^{{commit}}"))
        .output()
        .map_err(|e| format!("git in {}: {e}", repository.display()))?;
    let hash = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.status.success() || hash.len() != 40 {
        return Err(format!(
            "{} names no commit {revision}: {}",
            repository.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(hash)
}
