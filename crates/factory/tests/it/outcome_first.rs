// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Outcome-first practice with no domain code (`std:practice.outcome-first@1`):
//! the outcomes an author proposes become reproduce tasks, those an attempt
//! reached are shown to the author again, and each request it writes becomes
//! a practice task graded against the target, whose reference writes it.

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, Outcome as Trial};
use crate::repo::{connections, Repo};

/// An author: proposes two outcomes (one that changes nothing), then writes
/// a request for each outcome it is shown, quoting the target of the one
/// titled `Leaky`.
struct Author;

#[async_trait::async_trait]
impl ModelProvider for Author {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "author-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let text = serde_json::to_string(&request.messages).unwrap_or_default();
        let reply = if text.contains("Propose up to four outcomes") {
            serde_json::json!({ "outcomes": [
                { "title": "Sort the names", "goal": "The team wants its roster in alphabetical order.",
                  "files": { "names.txt": "pear\napple\n" }, "target": { "names.txt": "apple\npear\n" },
                  "notes": ["sort the lines"] },
                { "title": "Leaky", "goal": "The team wants the release notes to name the new version.",
                  "files": { "notes.txt": "old\n" }, "target": { "notes.txt": "version 2.0 brings the new parser to everyone\n" },
                  "notes": ["replace the line"] },
                { "title": "Nothing", "goal": "The team wants nothing to change at all here.",
                  "files": { "a.txt": "a\n" }, "target": { "a.txt": "a\n" }, "notes": [] }
            ]})
            .to_string()
        } else if text.contains("Leaky") {
            serde_json::json!({ "title": "Leaky", "instruction":
                "Replace the text of notes.txt with: version 2.0 brings the new parser to everyone" })
            .to_string()
        } else {
            serde_json::json!({ "title": "Sort", "instruction":
                "Put the lines of names.txt in alphabetical order, keeping every line exactly once." })
            .to_string()
        };
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Fake;

impl Models for Fake {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(Arc::new(Author), "scripted/author-1"))
    }
}

// seed: a recipe states every pass's seed; the fake backend draws nothing from it.
const RECIPE: &str = "schema: splinter.recipe/v2
name: practice
inputs: { docs: { kind: files, path: manual } }
models: { author: \"hosted:org/author\" }
agents: { teacher: { agent: sven } }
stages:
  - { id: sections, uses: source.ingest, inputs: { documents: $inputs.docs } }
  - id: practice
    uses: recipe
    inputs: { sections: $stages.sections.sections }
    with:
      recipe: std:practice.outcome-first@1
      models: { teacher: author }
      params: { environment: environments/edit/environment.yaml, reproduce_seed: 1 }
  - { id: tasks, uses: tasks.pin, inputs: { collection: $stages.practice.tasks }, with: { split: train } }
";

fn reward(task: &Path) -> String {
    let workspace = tempfile::tempdir().unwrap();
    let logs = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(task.join("environment/workspace")).unwrap() {
        let entry = entry.unwrap();
        std::fs::write(
            workspace.path().join(entry.file_name()),
            std::fs::read(entry.path()).unwrap(),
        )
        .unwrap();
    }
    let solved = Command::new("sh")
        .arg(task.join("solution/solve.sh"))
        .current_dir(workspace.path())
        .status()
        .unwrap();
    assert!(solved.success());
    Command::new("sh")
        .arg(task.join("tests/test.sh"))
        .env("SPLINTER_WORKSPACE", workspace.path())
        .env("SPLINTER_LOGS", logs.path())
        .status()
        .unwrap();
    std::fs::read_to_string(logs.path().join("verifier/reward.txt"))
        .unwrap()
        .trim()
        .to_owned()
}

#[test]
fn practice_is_proposed_as_outcomes_proven_reachable_and_asked_for_last() {
    let repo = Repo::new();
    repo.write(
        "manual/sort.md",
        "# Sorting\n\nThe sort command orders lines.\n",
    );
    repo.write(
        "environments/edit/environment.yaml",
        "schema: splinter.environment/v1\nimage: { dockerfile: Dockerfile }\n",
    );
    repo.write("environments/edit/Dockerfile", "FROM debian:trixie-slim\n");
    let resolved = resolve(&repo.root, RECIPE, connections()).unwrap();
    let backend = FakeBackend::with(Trial::Pass);
    let dir = tempfile::tempdir().unwrap();
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: Some(&Fake),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();

    let read = |relative: &str| std::fs::read_to_string(dir.path().join(relative)).unwrap();
    assert!(read("practice.reproduce/refused.jsonl").contains("the target changes nothing"));
    assert!(read("practice.made/refused.jsonl").contains("quotes the target of notes.txt"));
    let tasks: Vec<_> = std::fs::read_dir(dir.path().join("tasks/train"))
        .unwrap()
        .collect();
    assert_eq!(tasks.len(), 1, "the one outcome reached and asked for well");
    let task = tasks[0].as_ref().unwrap().path();
    let instruction = std::fs::read_to_string(task.join("instruction.md")).unwrap();
    assert!(
        instruction.starts_with("Put the lines of names.txt")
            && instruction.contains("## Starting point")
    );
    assert_eq!(
        std::fs::read_to_string(task.join("tests/expected/names.txt")).unwrap(),
        "apple\npear\n"
    );
    assert_eq!(
        reward(&task),
        "1",
        "the reference writes the target the verifier accepts"
    );
    // The reproduce tasks showed the target; the teacher attempted them.
    let attempted = backend.executed();
    assert!(attempted
        .iter()
        .all(|s| s.task.id.starts_with("train/reproduce-")));
    assert_eq!(attempted.len(), 2 * 4);
}

/// An author of whole tasks: one sound, one whose request pastes its answer,
/// one that changes nothing.
struct Proposer;

#[async_trait::async_trait]
impl ModelProvider for Proposer {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "proposer-1"
    }
    async fn complete(&self, _: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let reply = serde_json::json!({ "tasks": [
            { "title": "Sort the names", "instruction": "Put the lines of names.txt in alphabetical order, each line once.",
              "files": { "names.txt": "pear\napple\n" }, "expected": { "names.txt": "apple\npear\n" } },
            { "title": "Leaky", "instruction": "Replace the text of notes.txt with: version 2.0 brings the new parser to everyone",
              "files": { "notes.txt": "old\n" }, "expected": { "notes.txt": "version 2.0 brings the new parser to everyone\n" } },
            { "title": "Nothing", "instruction": "Leave a.txt exactly as it is now, without changing anything in it.",
              "files": { "a.txt": "a\n" }, "expected": { "a.txt": "a\n" } }
        ]});
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply.to_string())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct ProposerModels;

impl Models for ProposerModels {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(Arc::new(Proposer), "scripted/proposer-1"))
    }
}

#[test]
fn whole_tasks_are_kept_when_their_request_hides_the_answer_and_an_agent_solved_them() {
    let repo = Repo::new();
    repo.write(
        "manual/sort.md",
        "# Sorting\n\nThe sort command orders lines.\n",
    );
    repo.write(
        "environments/edit/environment.yaml",
        "schema: splinter.environment/v1\nimage: { dockerfile: Dockerfile }\n",
    );
    repo.write("environments/edit/Dockerfile", "FROM debian:trixie-slim\n");
    let recipe = RECIPE
        .replace("std:practice.outcome-first@1", "std:practice.forward@1")
        .replace("reproduce_seed: 1", "attempt_seed: 1");
    let resolved = resolve(&repo.root, &recipe, connections()).unwrap();
    let backend = FakeBackend::with(Trial::Pass);
    let dir = tempfile::tempdir().unwrap();
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: Some(&ProposerModels),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();
    let refused = std::fs::read_to_string(dir.path().join("practice.made/refused.jsonl")).unwrap();
    assert!(
        refused.contains("quotes the target of notes.txt") && refused.contains("changes nothing"),
        "{refused}"
    );
    let tasks: Vec<_> = std::fs::read_dir(dir.path().join("tasks/train"))
        .unwrap()
        .collect();
    assert_eq!(tasks.len(), 1);
    let task = tasks[0].as_ref().unwrap().path();
    assert_eq!(
        reward(&task),
        "1",
        "the reference writes the expected files the verifier accepts"
    );
}
