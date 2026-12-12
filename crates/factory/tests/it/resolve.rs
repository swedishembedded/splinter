// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! A recipe is read with every file it names, every problem is reported at
//! once, and its graph orders each stage after all it consumes.

use splinter_factory::resolve::resolve;

use crate::repo::{connections, Repo, DATASET, RECIPE};

#[test]
fn a_recipe_resolves_into_an_ordered_graph_of_its_stages() {
    let repo = Repo::new();
    let resolved = resolve(&repo.root, RECIPE, connections()).expect("the recipe resolves");
    let pinned = &resolved.collections["tasks"].collection;
    let ids: Vec<&str> = pinned.tasks.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(
        ids,
        ["train/001-first", "train/002-second"],
        "only the train split"
    );
    assert_eq!(pinned.tasks[0].family.as_deref(), Some("course"));
    let keys: Vec<&str> = resolved
        .plan
        .stages
        .iter()
        .map(|s| s.key.as_str())
        .collect();
    assert_eq!(
        keys,
        [
            "tasks",
            "local",
            "remote",
            "sft",
            "lora-r8",
            "lora-r16",
            "eval-lora-r8",
            "eval-lora-r16",
            "release"
        ]
    );
    assert!(resolved.plan.is_ordered());
    assert_eq!(
        resolved.plan.stage("remote").unwrap().depends_on,
        ["local", "tasks"]
    );
    assert_eq!(
        resolved.plan.stage("eval-lora-r8").unwrap().operation,
        "evaluation"
    );
    // Changing a variant's training touches only its own downstream.
    let downstream = resolved.plan.downstream("lora-r8");
    assert_eq!(
        downstream.into_iter().collect::<Vec<_>>(),
        ["eval-lora-r8", "release"]
    );
    let (plan, tasks) = &resolved.eval_plans["eval/dev.yaml"];
    assert!(!plan.protected());
    assert_eq!(tasks.as_ref().unwrap().split(Some("eval")).len(), 1);
}

#[test]
fn every_problem_of_a_recipe_is_reported_at_once() {
    let repo = Repo::new();
    let broken = RECIPE
        .replace(
            "unsolved_by: [$stages.local.attempts]",
            "unsolved_by: [$stages.later.attempts]",
        )
        .replace(
            "with: { target: student, seed: 13 }",
            "with: { target: nobody, seed: 13 }",
        )
        .replace(
            "candidate: $stages.lora-r16.model",
            "candidate: $stages.lora-r99.model",
        )
        .replace("\"hosted:deepseek", "\"nowhere:deepseek")
        .replace("files: [presets/sven.yaml]", "files: [presets/gone.yaml]")
        .replace("SVEN_KEY: \"env:SVEN_KEY\"", "SVEN_KEY: sk-literal");
    let problems = resolve(&repo.root, &broken, connections())
        .expect_err("refused")
        .0;
    let text = problems.join("\n");
    for expected in [
        "stage later is not above this one",
        "model role nobody is not in `models:`",
        "stage lora-r99 is not above this one",
        "names connection nowhere",
        "presets/gone.yaml",
        "SVEN_KEY looks like a credential",
    ] {
        assert!(
            text.contains(expected),
            "{expected:?} missing from:\n{text}"
        );
    }
}

#[test]
fn an_unknown_key_is_refused_rather_than_ignored() {
    let repo = Repo::new();
    let typo = RECIPE.replace(
        "      attempts: 2\n      seed: 11",
        "      attempts: 2\n      seed: 11\n      attempt: 3",
    );
    let problems = resolve(&repo.root, &typo, connections())
        .expect_err("refused")
        .0;
    assert!(
        problems
            .iter()
            .any(|p| p.contains("stage local: unknown field `attempt`")),
        "{problems:?}"
    );
}

#[test]
fn an_environment_that_demands_strong_isolation_refuses_proot() {
    let repo = Repo::new();
    repo.write(
        "environments/vim.yaml",
        "schema: splinter.environment/v1\nisolation: strong\nsandbox: { provider: proot }\n",
    );
    let problems = resolve(&repo.root, RECIPE, connections())
        .expect_err("refused")
        .0;
    assert!(
        problems
            .iter()
            .any(|p| p.contains("proot is weaker than the strong isolation")),
        "{problems:?}"
    );
}

#[test]
fn the_lock_names_exactly_what_changed_since_a_run_started() {
    let repo = Repo::new();
    let before = resolve(&repo.root, RECIPE, connections()).unwrap().lock;
    assert!(before.changes(&before).is_empty());
    repo.write("presets/sven.yaml", "agent: { max_turns: 40 }\n");
    repo.write(
        "tasks/vim/train/002-second/instruction.md",
        "Do it differently.\n",
    );
    let after = resolve(&repo.root, RECIPE, connections()).unwrap().lock;
    assert_eq!(
        after.changes(&before),
        ["the task collection changed", "presets/sven.yaml changed"]
    );
}

/// A run resumed without the `--thinking` it was started with is refused as a
/// change of its connections; the lock says which setting, so the person
/// who forgot the flag is told to give it.
#[test]
fn the_lock_names_a_change_of_the_thinking_setting_a_run_was_started_with() {
    let repo = Repo::new();
    let lock = |thinking: bool| {
        resolve(
            &repo.root,
            RECIPE,
            connections().with_default_thinking(thinking.then_some(true)),
        )
        .unwrap()
        .lock
    };
    // A lock is read against the connections of the run as it is resumed.
    let (on, off) = (lock(true), lock(false));
    assert_eq!(
        on.changes(&off),
        ["the connections changed: thinking was on for brain, hosted when the run began and is off now \
          (pass --thinking as the run began, or state `thinking` in the connection)"]
    );
    assert_eq!(
        off.changes(&on),
        ["the connections changed: thinking was off for brain, hosted when the run began and is on now \
          (drop --thinking as the run began, or state `thinking` in the connection)"]
    );
}

#[test]
fn a_literal_credential_in_connections_is_refused() {
    let error = splinter_factory::connections::Connections::parse(
        "connections:\n  hosted: { protocol: openai, token: sk-123 }\n",
    )
    .expect_err("refused");
    assert!(error.to_string().contains("file:/PATH"), "{error}");
}

#[test]
fn a_credential_in_the_environment_is_not_a_connections_token() {
    // The credential is a file; the environment is not a place Splinter reads one from.
    let error = splinter_factory::connections::Connections::parse(
        "connections:\n  hosted: { protocol: openai, token: \"env:KEY\" }\n",
    )
    .expect_err("refused");
    assert!(error.to_string().contains("file:/PATH"), "{error}");
}

#[test]
fn a_connections_token_is_the_file_that_holds_the_credential() {
    use splinter_factory::connections::Connections;
    let connections = Connections::parse(
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\", \
         token: \"file:/run/keys/key\" }\n  brain: { protocol: openai, url: \"http://127.0.0.1:1/v1\" }\n",
    )
    .unwrap();
    let hosted = connections.bind(&"hosted:m".parse().unwrap()).unwrap();
    assert_eq!(hosted.token_file.as_deref(), Some("/run/keys/key"));
    let brain = connections.bind(&"brain:m".parse().unwrap()).unwrap();
    assert_eq!(brain.token_file, None, "the brain key is Splinter's own");
}

#[test]
fn an_agent_reaches_the_brain_connection_with_brains_own_driver() {
    use splinter_factory::connections::Connections;
    // An agent runtime carries a profile's `thinking` (and a request's seed) to a brain server only through
    // brain's driver: the protocol's generic one drops them, and the model then reasons whatever the profile says.
    let connections = Connections::parse(
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\", \
         token: \"file:/run/keys/key\" }\n  brain: { protocol: openai, url: \"http://127.0.0.1:1/v1\" }\n",
    )
    .unwrap();
    let brain = connections.bind(&"brain:m".parse().unwrap()).unwrap();
    assert_eq!(brain.driver.as_deref(), Some("brain"));
    let hosted = connections.bind(&"hosted:m".parse().unwrap()).unwrap();
    assert_eq!(
        hosted.driver, None,
        "any other endpoint is asked as its protocol says"
    );
}

#[test]
fn a_collection_names_the_command_that_generates_its_tasks_and_a_missing_root_says_so() {
    let repo = Repo::new();
    repo.write(
        "collections/vim.yaml",
        "schema: splinter.collection/v1\nname: vim\nroot: build/vim\n\
         generate: [cp, -r, tasks/vim, build/vim]\n",
    );
    let problems = resolve(&repo.root, RECIPE, connections())
        .expect_err("no tasks yet")
        .0;
    assert!(
        problems
            .iter()
            .any(|p| p.contains("splinter generate collections/vim.yaml")),
        "{problems:?}"
    );
    std::fs::create_dir_all(repo.root.join("build")).unwrap();
    splinter_factory::collection::generate(&repo.root, "collections/vim.yaml").unwrap();
    assert!(resolve(&repo.root, RECIPE, connections()).is_ok());
}

#[test]
fn examination_tasks_never_reach_a_dataset_under_any_name() {
    let repo = Repo::new();
    // No split: the collection's held-out task would be attempted for training.
    let unsplit = RECIPE.replace("    with: { split: train }\n", "");
    let problems = resolve(&repo.root, &unsplit, connections())
        .expect_err("refused")
        .0;
    assert!(
        problems
            .iter()
            .any(|p| p.contains("eval/001-held") && p.contains("examination")),
        "{problems:?}"
    );
    // The held-out task copied under a training name is the same task.
    for file in ["task.toml", "instruction.md", "tests/test.sh"] {
        let text =
            std::fs::read_to_string(repo.root.join("tasks/vim/eval/001-held").join(file)).unwrap();
        repo.write(&format!("tasks/vim/train/003-copy/{file}"), &text);
    }
    let problems = resolve(&repo.root, RECIPE, connections())
        .expect_err("refused")
        .0;
    assert!(
        problems
            .iter()
            .any(|p| p.contains("train/003-copy") && p.contains("eval/001-held")),
        "{problems:?}"
    );
    // A recipe with no dataset trains on nothing, so it may attempt them.
    let no_dataset = unsplit.split(DATASET).next().unwrap().to_owned();
    std::fs::remove_dir_all(repo.root.join("tasks/vim/train/003-copy")).unwrap();
    resolve(&repo.root, &no_dataset, connections()).expect("a recipe that trains on nothing");
}

#[test]
fn a_near_copy_of_an_examined_task_never_reaches_a_dataset() {
    // A held-out task of some substance, and a copy of it under a training
    // name with one byte changed: another digest, the same task.
    let repo = Repo::new();
    let instruction = "Fix the date parser in src/caldate.py.\n\nIt must accept ISO dates such as 2026-11-24,\nrefuse a month above 12 with ValueError,\nrefuse a day the month does not have,\nand keep leap years: 2024-02-29 is a date, 2023-02-29 is not.\nDo not change the tests.\n";
    let tests = "#!/bin/sh\nset -e\npython3 -m pytest -q tests/test_iso.py\npython3 -m pytest -q tests/test_months.py\npython3 -m pytest -q tests/test_days.py\npython3 -m pytest -q tests/test_leap.py\necho done > /logs/verifier/reward.txt\n";
    repo.write("tasks/vim/eval/001-held/instruction.md", instruction);
    repo.write("tasks/vim/eval/001-held/tests/test.sh", tests);
    resolve(&repo.root, RECIPE, connections()).expect("unrelated training tasks are no copies");
    let toml =
        std::fs::read_to_string(repo.root.join("tasks/vim/eval/001-held/task.toml")).unwrap();
    repo.write("tasks/vim/train/003-copy/task.toml", &toml);
    repo.write(
        "tasks/vim/train/003-copy/instruction.md",
        &instruction.replace("2026-11-24", "2026-11-25"),
    );
    repo.write("tasks/vim/train/003-copy/tests/test.sh", tests);
    let problems = resolve(&repo.root, RECIPE, connections())
        .expect_err("refused")
        .0;
    assert!(
        problems
            .iter()
            .any(|p| p.contains("train/003-copy") && p.contains("eval/001-held")),
        "{problems:?}"
    );
}

#[test]
fn a_connection_drops_only_headers_the_gateway_forwards() {
    use splinter_factory::connections::Connections;
    let connections = Connections::parse(
        "connections:\n  hosted: { protocol: anthropic, url: \"https://example.invalid/v1\", \
         token: \"file:/run/keys/key\", drop_headers: [anthropic-beta] }\n",
    )
    .unwrap();
    let binding = connections.bind(&"hosted:m".parse().unwrap()).unwrap();
    assert_eq!(binding.drop_headers, ["anthropic-beta"]);
    let refused = Connections::parse(
        "connections:\n  hosted: { protocol: anthropic, drop_headers: [authorization] }\n",
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("authorization") && refused.contains("anthropic-beta"),
        "{refused}"
    );
}

#[test]
fn an_environment_states_requirements_and_the_worker_picks_the_sandbox() {
    use splinter_core::factory::execution::Isolation;
    use splinter_factory::environment::Environment;
    // No provider: the strongest the machine has that honours the rest.
    let auto = Environment::parse(
        "schema: splinter.environment/v1\nisolation: confined\nnetwork: { mode: model-gateway-only }\n\
         mounts: [{ source: kb, target: /kb, read_only: true }]\n",
    )
    .unwrap();
    assert_eq!(
        (auto.sandbox.provider.as_str(), auto.isolation),
        ("auto", Isolation::Confined)
    );
    let refused = |text: &str| Environment::parse(text).unwrap_err().0.join("\n");
    assert!(refused(
        "schema: splinter.environment/v1\nisolation: strong\nsandbox: { provider: confined }\n"
    )
    .contains("confined is weaker than the strong isolation"));
    assert!(refused(
        "schema: splinter.environment/v1\nisolation: confined\nsandbox: { provider: proot }\nnetwork: { mode: open }\n"
    )
    .contains("proot is weaker than the confined isolation"));
    assert!(refused(
        "schema: splinter.environment/v1\nsandbox: { provider: proot }\nnetwork: { mode: open }\n\
         mounts: [{ source: kb, target: /kb, read_only: true }]\n"
    )
    .contains("read-only"));
}

#[test]
fn a_task_repository_ships_its_connections_and_this_machine_overrides_them() {
    use splinter_factory::machine_config::MachineConfig;
    let dir = tempfile::tempdir().unwrap();
    let (repository, machine) = (dir.path().join("repo"), dir.path().join("config.yaml"));
    std::fs::create_dir_all(&repository).unwrap();
    // Neither file: an unknown connection says where it was looked for.
    let none = MachineConfig::layered_connections(&repository, &machine).unwrap();
    let unknown = none
        .bind(&"hosted:m".parse().unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        unknown.contains("connections.yaml") && unknown.contains(&machine.display().to_string()),
        "{unknown}"
    );
    std::fs::write(
        repository.join("connections.yaml"),
        "connections:\n  brain: { protocol: openai, url: \"http://127.0.0.1:8990/v1\" }\n  \
         hosted: { protocol: openai, url: \"https://shared.invalid/v1\", token: \"file:/run/keys/key\" }\n",
    )
    .unwrap();
    std::fs::write(
        &machine,
        "connections:\n  hosted: { protocol: openai, url: \"https://mine.invalid/v1\", token: \"file:/run/keys/mine\" }\n",
    )
    .unwrap();
    let layered = MachineConfig::layered_connections(&repository, &machine).unwrap();
    let hosted = layered.bind(&"hosted:m".parse().unwrap()).unwrap();
    assert_eq!(
        (hosted.url.as_deref(), hosted.token_file.as_deref()),
        (Some("https://mine.invalid/v1"), Some("/run/keys/mine"))
    );
    assert!(
        layered.bind(&"brain:m".parse().unwrap()).is_ok(),
        "the repository's own"
    );
    // A literal credential is refused in either file.
    std::fs::write(
        &machine,
        "connections:\n  hosted: { protocol: openai, token: sk-123 }\n",
    )
    .unwrap();
    assert!(MachineConfig::layered_connections(&repository, &machine).is_err());
    // A credential is the machine's to give: a connection whose token only
    // the task repository names (any file, sent to any URL it chose) is
    // refused when a model is bound to it, naming the machine's file.
    std::fs::write(&machine, "connections: {}\n").unwrap();
    let repository_only = MachineConfig::layered_connections(&repository, &machine).unwrap();
    let refused = repository_only
        .bind(&"hosted:m".parse().unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("/run/keys/key") && refused.contains(&machine.display().to_string()),
        "{refused}"
    );
    assert!(repository_only.bind(&"brain:m".parse().unwrap()).is_ok());
}

#[test]
fn a_file_that_is_not_a_recipe_is_named_as_what_it_is() {
    let repo = Repo::new();
    let plan = std::fs::read_to_string(repo.root.join("eval/dev.yaml")).unwrap();
    let refused = resolve(&repo.root, &plan, connections())
        .unwrap_err()
        .0
        .join("\n");
    assert!(
        refused.contains("splinter.evalplan/v1 file, not a recipe"),
        "{refused}"
    );
    let bare = resolve(&repo.root, "name: x\n", connections())
        .unwrap_err()
        .0
        .join("\n");
    assert!(bare.contains("no `schema:`"), "{bare}");
}

#[test]
fn a_connection_no_model_uses_changes_no_lock() {
    use splinter_factory::connections::Connections;
    let repo = Repo::new();
    let lock = |connections: Connections| resolve(&repo.root, RECIPE, connections).unwrap().lock;
    let before = lock(connections());
    let mut more = connections();
    more.connections.insert(
        "elsewhere".into(),
        Connections::parse("connections:\n  x: { protocol: anthropic }\n")
            .unwrap()
            .connections["x"]
            .clone(),
    );
    assert!(
        before.changes(&lock(more)).is_empty(),
        "an unrelated connection"
    );
    let mut moved = connections();
    moved.connections.get_mut("hosted").unwrap().url = Some("https://moved.invalid/v1".into());
    assert!(before
        .changes(&lock(moved))
        .iter()
        .any(|c| c.contains("connections")));
}
