// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Spec: chosen tasks run without a recipe written by hand. The generated
//! recipe pins exactly those tasks, attempts each as often as asked with the
//! agent and model given (an agent by name, or a profile's settings), is
//! kept by the run as its recipe, and a task added to the collection later
//! leaves the run's lock, and so its attempts, as they were.

use std::collections::BTreeMap;

use splinter_factory::authoring::{self, DEFAULT_COLLECTION};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services, RECIPE_FILE};
use splinter_factory::task_manifest::{Files, TaskManifest};
use splinter_factory::task_run::{AgentChoice, TaskRun, ATTEMPT_STAGE};
use splinter_factory::view::trials_of;

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::connections;

fn task() -> TaskManifest {
    let mut task = TaskManifest::new("environments/default.yaml", "Write hello into hello.txt.");
    task.expected = Some(Files {
        files: BTreeMap::from([("hello.txt".into(), "hello\n".into())]),
    });
    task
}

fn run_of(tasks: &[&str], agent: AgentChoice) -> TaskRun {
    TaskRun {
        collection: DEFAULT_COLLECTION.into(),
        tasks: tasks.iter().map(|t| (*t).to_owned()).collect(),
        model: Some(("policy".into(), "hosted:org/model".into())),
        agent,
        environment: "environments/default.yaml".into(),
        attempts: 3,
        // seed: the scripted worker draws nothing from it.
        seed: 5,
    }
}

#[test]
fn chosen_tasks_run_from_a_generated_recipe_that_pins_only_them() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    for id in ["train/001-a", "train/002-b", "eval/001-c"] {
        authoring::create(root, DEFAULT_COLLECTION, id, &task()).unwrap();
    }
    let chosen = run_of(
        &["train/001-a", "eval/001-c"],
        AgentChoice::Adapter("sven".into()),
    );
    let recipe = chosen.recipe();
    let resolved = resolve(root, &recipe, connections()).expect("the generated recipe resolves");
    let pinned: Vec<&str> = resolved
        .collections
        .values()
        .flat_map(|c| c.collection.tasks.iter().map(|t| t.id.as_str()))
        .collect();
    assert_eq!(pinned, ["eval/001-c", "train/001-a"]);

    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let run = root.join("runs/chosen");
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, &run, services, "test-controller")
        .unwrap()
        .run()
        .unwrap();
    let trials = trials_of(&run.join(ATTEMPT_STAGE)).unwrap();
    assert_eq!(trials.len(), 6, "three attempts of each chosen task");
    assert!(backend.executed().iter().all(
        |s| s.agent.name == "sven" && s.model.as_ref().is_some_and(|m| m.model == "org/model")
    ));
    assert_eq!(
        std::fs::read_to_string(run.join(RECIPE_FILE)).unwrap(),
        recipe
    );

    // A task added to the collection afterwards changes nothing the run
    // pinned: the same recipe resolves to the same lock.
    authoring::create(root, DEFAULT_COLLECTION, "train/003-d", &task()).unwrap();
    let again = resolve(root, &recipe, connections()).unwrap();
    assert_eq!(again.lock, resolved.lock);
}

#[test]
fn a_profile_states_how_the_agent_works_and_the_stage_names_it() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    authoring::create(root, DEFAULT_COLLECTION, "train/001-a", &task()).unwrap();
    let settings: serde_yaml::Value =
        serde_yaml::from_str("{ agent: sven, thinking: false }").unwrap();
    let recipe = run_of(
        &["train/001-a"],
        AgentChoice::Profile("careful".into(), settings),
    )
    .recipe();
    assert!(recipe.contains("profile: careful"), "{recipe}");
    resolve(root, &recipe, connections()).expect("a profile's recipe resolves");

    let bad: serde_yaml::Value = serde_yaml::from_str("{ agent: sven, colour: blue }").unwrap();
    let recipe = run_of(&["train/001-a"], AgentChoice::Profile("odd".into(), bad)).recipe();
    let error = resolve(root, &recipe, connections())
        .unwrap_err()
        .to_string();
    assert!(error.contains("colour"), "{error}");
}
