// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Sampling stated as what it means: a profile's `sampling` reaches sven as
//! the flags a recipe once spelled, after the stage's own arguments.

use splinter_factory::resolve::resolve;

use crate::factory_run::run;
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

// seed: a recipe states every pass's seed; the fake backend draws nothing from it.
const RECIPE: &str = "schema: splinter.recipe/v2
name: sampled
inputs: { course: { kind: files, path: collections/vim.yaml } }
models: { student: \"brain:Qwen/Qwen3-4B\" }
agents:
  chat: { agent: sven, args: [--config, presets/sven.yaml], files: [presets/sven.yaml],
          sampling: { temperature: 0.7, top_p: 0.8, top_k: 20 } }
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - { id: local, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks },
      with: { profile: chat, model: student, environment: environments/vim.yaml, attempts: 1, seed: 1 } }
";

#[test]
fn a_profiles_sampling_reaches_the_agent_as_its_flags() {
    let repo = Repo::new();
    let backend = FakeBackend::with(Outcome::Pass);
    let dir = tempfile::tempdir().unwrap();
    let resolved = resolve(&repo.root, RECIPE, connections()).unwrap();
    run(&resolved, dir.path(), &backend, &FakeTrainer::default()).unwrap();
    let executed = backend.executed();
    assert!(!executed.is_empty());
    for spec in executed {
        assert_eq!(
            spec.agent.args,
            [
                "--config",
                "presets/sven.yaml",
                "--temperature",
                "0.7",
                "--top-p",
                "0.8",
                "--top-k",
                "20"
            ]
        );
    }
    // An agent whose flags are not known is refused before anything runs.
    let other = RECIPE.replace("chat: { agent: sven,", "chat: { agent: claude-code,");
    let refused = resolve(&repo.root, &other, connections())
        .unwrap_err()
        .0
        .join("\n");
    assert!(refused.contains("takes no `sampling`"), "{refused}");
}
