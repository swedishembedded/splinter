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

/// The configuration published to the worker at `published`, read back from
/// the run's copy of the files it gave the attempts.
fn published(run: &std::path::Path, published: &str) -> serde_yaml::Value {
    let found = walk(run)
        .into_iter()
        .find(|p| p.to_string_lossy().ends_with(published))
        .unwrap_or_else(|| panic!("{published} was not published"));
    serde_yaml::from_str(&std::fs::read_to_string(found).unwrap()).unwrap()
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

#[test]
fn reasoning_and_the_turn_budget_reach_sven_as_one_configuration_over_the_profiles_own() {
    let repo = Repo::new();
    let backend = FakeBackend::with(Outcome::Pass);
    let typed = RECIPE.replace(
        "sampling: { temperature: 0.7, top_p: 0.8, top_k: 20 } }",
        "thinking: false, budget: { completion_tokens: 4096, turns: 8 } }",
    );
    let dir = tempfile::tempdir().unwrap();
    let resolved = resolve(&repo.root, &typed, connections()).unwrap();
    run(&resolved, dir.path(), &backend, &FakeTrainer::default()).unwrap();
    let spec = backend.executed().remove(0);
    let [flag, config] = spec.agent.args.as_slice() else {
        panic!("{:?}", spec.agent.args);
    };
    assert_eq!(flag, "--config");
    assert!(config.starts_with("agent/sven-"), "{config}");
    let files: Vec<&str> = spec.agent.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        files,
        [config.as_str()],
        "the profile's own file is layered into it"
    );
    let layered = published(dir.path(), config);
    assert_eq!(
        layered["model"]["enable_thinking"],
        serde_yaml::Value::Bool(false)
    );
    assert_eq!(
        layered["agent"]["max_tool_rounds"],
        serde_yaml::Value::from(8)
    );
    assert_eq!(
        layered["agent"]["max_turns"],
        serde_yaml::Value::from(20),
        "what the profile's file says is kept"
    );

    // Stated twice, once typed and once in the file, it is refused.
    repo.write("presets/sven.yaml", "agent: { max_tool_rounds: 60 }\n");
    let twice = resolve(&repo.root, &typed, connections())
        .unwrap_err()
        .0
        .join("\n");
    assert!(twice.contains("agent.max_tool_rounds"), "{twice}");
    // An agent whose configuration is not known takes no `thinking`.
    let other = typed.replace("chat: { agent: sven,", "chat: { agent: claude-code,");
    let refused = resolve(&repo.root, &other, connections())
        .unwrap_err()
        .0
        .join("\n");
    assert!(refused.contains("takes no `thinking`"), "{refused}");
}

/// A profile that states no `thinking` is run with what the connection of the
/// model it is pointed at is asked with (its own setting, else the run's):
/// left to the agent's own default, a reasoning model reached through a
/// connection that closes reasoning would be asked to think by the agent
/// alone, and its replies would be spent on the reasoning.
#[test]
fn a_profile_that_states_no_thinking_takes_its_models_connection_setting() {
    for thinking in [false, true] {
        let repo = Repo::new();
        let backend = FakeBackend::with(Outcome::Pass);
        let dir = tempfile::tempdir().unwrap();
        let resolved = resolve(
            &repo.root,
            RECIPE,
            connections().with_default_thinking(thinking.then_some(true)),
        )
        .unwrap();
        run(&resolved, dir.path(), &backend, &FakeTrainer::default()).unwrap();
        let spec = backend.executed().remove(0);
        let config = spec
            .agent
            .args
            .iter()
            .find(|arg| arg.starts_with("agent/sven-"))
            .unwrap_or_else(|| panic!("no made configuration: {:?}", spec.agent.args));
        assert_eq!(
            published(dir.path(), config)["model"]["enable_thinking"],
            serde_yaml::Value::Bool(thinking)
        );
    }

    // A profile whose own file states it keeps it: the file is the profile's word.
    let repo = Repo::new();
    repo.write(
        "presets/sven.yaml",
        "model: { enable_thinking: true }\nagent: { max_turns: 20 }\n",
    );
    let backend = FakeBackend::with(Outcome::Pass);
    let dir = tempfile::tempdir().unwrap();
    let resolved = resolve(
        &repo.root,
        RECIPE,
        connections().with_default_thinking(None),
    )
    .unwrap();
    run(&resolved, dir.path(), &backend, &FakeTrainer::default()).unwrap();
    assert!(
        backend
            .executed()
            .remove(0)
            .agent
            .args
            .contains(&"presets/sven.yaml".to_owned()),
        "the profile's own configuration is the one the agent reads"
    );
}
