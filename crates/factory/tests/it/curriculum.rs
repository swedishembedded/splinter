// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The curriculum step (`tasks.select`, `std:curriculum.frontier@1`): of the
//! tasks a model was probed on, those it passes sometimes are kept, the
//! strongest learning signal first; what it masters and what it never
//! reached are left out, each with its reason.

use serde_json::Value;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use splinter_factory::view::tasks_of;

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::{connections, Repo};

// seed: a recipe states every pass's seed; the fake backend draws nothing from it.
const RECIPE: &str = "schema: splinter.recipe/v2
name: frontier
inputs: { course: { kind: files, path: collections/vim.yaml } }
models: { student: \"brain:Qwen/Qwen3-4B\" }
agents: { chat: { agent: sven } }
stages:
  - id: frontier
    uses: recipe
    inputs: { collection: $inputs.course }
    with:
      recipe: std:curriculum.frontier@1
      models: { model: student }
      agents: { agent: chat }
      params: { environment: environments/vim.yaml, probe_seed: 1 }
";

#[test]
fn the_tasks_a_model_passes_sometimes_are_kept_and_the_rest_say_why_not() {
    let repo = Repo::new();
    let backend = FakeBackend::with(Outcome::Fail);
    backend.script("train/001-first", &[Outcome::Pass; 4]);
    backend.script(
        "train/002-second",
        &[Outcome::Pass, Outcome::Fail, Outcome::Fail, Outcome::Fail],
    );
    let resolved = resolve(&repo.root, RECIPE, connections()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();

    let pinned = tasks_of(&dir.path().join("frontier.tasks")).unwrap();
    let ids: Vec<&str> = pinned.tasks.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ids, ["train/002-second"], "the mastered task is left out");
    let record: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("frontier.selected/selection.json")).unwrap(),
    )
    .unwrap();
    let first = record["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["task"] == "train/001-first")
        .unwrap();
    assert_eq!(first["selected"], false);
    assert!(
        first["reason"]
            .as_str()
            .unwrap()
            .contains("pass rate 1.00 outside"),
        "{first}"
    );
}
