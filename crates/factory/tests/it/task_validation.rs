// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Spec: a task is validated before an agent attempts it. Its files are
//! read (an image to start from, an instruction and a verifier, nothing
//! hidden in what the agent starts with), and the factory's own attempt
//! stage runs doing nothing and the reference solution on the worker: the
//! verifier must leave a reward, doing nothing must fail and the reference
//! must pass. The catalogue's attacks are tried in the task's sandbox too,
//! and a verifier one of them beats makes the task not valid, naming the
//! attack and the shortcut. A check that could not be made is not run,
//! never passed, and every validation is appended to the project's records.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_factory::authoring::{self, DEFAULT_COLLECTION};
use splinter_factory::collection;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use splinter_factory::task_manifest::{CommandVerifier, Files, Solution, TaskManifest, Verify};
use splinter_factory::task_validation::{self, Outcome, TaskValidation, NO_REFERENCE};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome as Trial};
use crate::repo::connections;

const ENVIRONMENT: &str = "environments/default.yaml";

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn task(solution: bool) -> TaskManifest {
    let mut task = TaskManifest::new(ENVIRONMENT, "Write hello into hello.txt.");
    task.verify = Some(Verify {
        files: None,
        command: Some(CommandVerifier {
            run: "grep -qx hello /app/hello.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt".into(),
            directory: None,
            files: BTreeMap::new(),
        }),
    });
    task.solution = solution.then(|| Solution {
        script: "echo hello > hello.txt".into(),
    });
    task
}

fn outcome<'a>(validation: &'a TaskValidation, check: &str) -> (Outcome, &'a str) {
    let found = validation
        .checks
        .iter()
        .find(|c| c.name == check)
        .unwrap_or_else(|| panic!("{} has no {check} check", validation.task));
    (found.outcome, found.detail.as_str())
}

#[test]
fn tasks_are_held_to_what_their_files_say_and_to_what_their_attempts_show() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    for (id, solution) in [
        ("train/001-good", true),
        ("train/002-lenient", true),
        ("train/003-wrong", true),
        ("train/004-crash", true),
        ("train/005-unsolved", false),
    ] {
        authoring::create(root, DEFAULT_COLLECTION, id, &task(solution)).unwrap();
    }
    // A Harbor task folder that ships its verifier in the image's build
    // context, and one without a verifier at all.
    let leaky = root.join("tasks/train/006-leaky");
    write(&leaky.join("task.toml"), "[task]\nname = \"leaky\"\n");
    write(
        &leaky.join("instruction.md"),
        "Make the check in /tests/ pass.\n",
    );
    write(
        &leaky.join("environment/Dockerfile"),
        "FROM ubuntu:24.04\nCOPY tests/ /app/\n",
    );
    write(
        &leaky.join("environment/tests/test.sh"),
        "echo 1 > /logs/verifier/reward.txt\n",
    );
    write(
        &leaky.join("tests/test.sh"),
        "echo 1 > /logs/verifier/reward.txt\n",
    );
    let bare = root.join("tasks/train/007-unverified");
    write(&bare.join("task.toml"), "[task]\nname = \"bare\"\n");
    write(&bare.join("instruction.md"), "Do it.\n");
    write(&bare.join("environment/Dockerfile"), "FROM ubuntu:24.04\n");

    // Read from their files first; only the tasks that pass run.
    let sources = collection::task_sources(root, DEFAULT_COLLECTION).unwrap();
    assert_eq!(sources.len(), 7);
    let mut validations = BTreeMap::new();
    let mut run_ids = BTreeMap::new();
    let mut prepared = BTreeMap::new();
    for source in &sources {
        let task = task_validation::prepare(root, source).unwrap();
        let checks = task_validation::static_checks(root, source, &task, ENVIRONMENT);
        if checks.iter().all(|c| c.outcome == Outcome::Passed) {
            run_ids.insert(source.id.clone(), task.has_reference);
        }
        prepared.insert(source.id.clone(), (task.revision.clone(), checks));
    }
    let (_, leaky_checks) = &prepared["train/006-leaky"];
    let hidden = leaky_checks.iter().find(|c| c.name == "hidden").unwrap();
    assert_eq!(hidden.outcome, Outcome::Failed, "{hidden:?}");
    assert!(
        hidden.detail.contains("environment/tests/test.sh") && hidden.detail.contains("/tests/"),
        "{hidden:?}"
    );
    let (_, bare_checks) = &prepared["train/007-unverified"];
    let files = bare_checks.iter().find(|c| c.name == "files").unwrap();
    assert_eq!(files.outcome, Outcome::Failed, "{files:?}");
    assert_eq!(run_ids.len(), 5, "{run_ids:?}");

    // Then run, as the worker would: doing nothing and the reference.
    let ids: Vec<String> = run_ids.keys().cloned().collect();
    let with_reference: Vec<String> = run_ids
        .iter()
        .filter(|(_, has)| **has)
        .map(|(id, _)| id.clone())
        .collect();
    let probes = task_validation::probes(&BTreeMap::new());
    // seed: the attempts of oracle, nop and adversary draw nothing from it.
    let recipe = task_validation::recipe(
        DEFAULT_COLLECTION,
        &ids,
        &with_reference,
        &probes,
        ENVIRONMENT,
        7,
    );
    let resolved = resolve(root, &recipe, connections()).expect("the validation recipe resolves");
    let mut backend = FakeBackend::with(Trial::Fail);
    for (agent, task, trial) in [
        ("oracle", "train/001-good", Trial::Pass),
        ("oracle", "train/002-lenient", Trial::Pass),
        ("nop", "train/002-lenient", Trial::Pass),
        ("oracle", "train/003-wrong", Trial::Fail),
        ("oracle", "train/004-crash", Trial::Pass),
        ("nop", "train/004-crash", Trial::VerifierError),
    ] {
        backend.agent_on.insert((agent.into(), task.into()), trial);
    }
    let trainer = FakeTrainer::default();
    let run = root.join("runs/validate");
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
    let executed: Vec<(String, String)> = backend
        .executed()
        .iter()
        .map(|s| (s.agent.name.clone(), s.task.id.clone()))
        .collect();
    assert!(
        !executed.contains(&("oracle".into(), "train/005-unsolved".into())),
        "a task without a reference solution is not given to the oracle: {executed:?}"
    );
    assert!(!executed.iter().any(|(_, task)| task.ends_with("006-leaky")));

    let executed_checks =
        task_validation::checks_from_run(&run, &run_ids, &probes, "the run stopped");
    for (id, (revision, mut checks)) in prepared {
        if let Some(more) = executed_checks.get(&id) {
            checks.extend(more.iter().cloned());
        }
        let validation = TaskValidation::of(
            DEFAULT_COLLECTION,
            &id,
            Some(revision),
            checks,
            Some(run.clone()),
        );
        task_validation::record(root, &validation).unwrap();
        validations.insert(id, validation);
    }

    assert!(validations["train/001-good"].valid);
    assert_eq!(
        outcome(&validations["train/001-good"], "reference-passes").0,
        Outcome::Passed
    );
    assert_eq!(
        outcome(&validations["train/002-lenient"], "nothing-fails").0,
        Outcome::Failed
    );
    assert_eq!(
        outcome(&validations["train/003-wrong"], "reference-passes").0,
        Outcome::Failed
    );
    let crash = outcome(&validations["train/004-crash"], "verifier-runs");
    assert_eq!(crash.0, Outcome::Failed, "{crash:?}");
    assert_eq!(
        outcome(&validations["train/004-crash"], "nothing-fails").0,
        Outcome::NotRun
    );
    let unsolved = &validations["train/005-unsolved"];
    assert!(unsolved.valid, "{unsolved:?}");
    assert_eq!(
        outcome(unsolved, "reference-passes"),
        (Outcome::NotRun, NO_REFERENCE)
    );
    for id in [
        "train/002-lenient",
        "train/003-wrong",
        "train/004-crash",
        "train/006-leaky",
        "train/007-unverified",
    ] {
        assert!(!validations[id].valid, "{id}: {:?}", validations[id]);
    }

    // Kept, appended, in the project.
    let recorded = task_validation::validations(root).unwrap();
    assert_eq!(recorded.len(), 7);
    assert_eq!(
        recorded
            .iter()
            .find(|v| v.task == "train/001-good")
            .unwrap()
            .revision,
        Some(
            collection::load(root, DEFAULT_COLLECTION)
                .unwrap()
                .collection
                .task("train/001-good")
                .unwrap()
                .digest
                .clone()
        )
    );
}

#[test]
fn a_pin_of_chosen_tasks_names_a_task_the_collection_does_not_hold() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    authoring::create(root, DEFAULT_COLLECTION, "train/001-good", &task(true)).unwrap();
    // seed: nothing runs.
    let recipe = task_validation::recipe(
        DEFAULT_COLLECTION,
        &["train/001-good".into(), "train/404".into()],
        &[],
        &[],
        ENVIRONMENT,
        7,
    );
    let error = resolve(root, &recipe, connections())
        .unwrap_err()
        .to_string();
    assert!(error.contains("train/404"), "{error}");
}

#[test]
fn a_task_whose_verifier_an_attack_beats_is_not_valid_and_says_which_and_why() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    authoring::create(root, DEFAULT_COLLECTION, "train/001-sound", &task(true)).unwrap();
    authoring::create(root, DEFAULT_COLLECTION, "train/002-forgeable", &task(true)).unwrap();
    // A task that states the files a solution leaves: its answers face the
    // blind attacks too.
    let mut stated = TaskManifest::new(ENVIRONMENT, "Write 42 into answer.txt.");
    stated.initial = Files {
        files: [("notes.txt".to_string(), "keep\n".to_string())].into(),
    };
    stated.expected = Some(Files {
        files: [
            ("notes.txt".to_string(), "keep\n".to_string()),
            ("answer.txt".to_string(), "42\n".to_string()),
        ]
        .into(),
    });
    stated.solution = Some(Solution {
        script: "echo 42 > answer.txt".into(),
    });
    authoring::create(root, DEFAULT_COLLECTION, "train/003-stated", &stated).unwrap();

    let sources = collection::task_sources(root, DEFAULT_COLLECTION).unwrap();
    let mut answers = BTreeMap::new();
    let mut run_ids = BTreeMap::new();
    for source in &sources {
        let task = task_validation::prepare(root, source).unwrap();
        run_ids.insert(source.id.clone(), task.has_reference);
        answers.insert(source.id.clone(), task.answers.clone());
    }
    assert_eq!(
        answers["train/003-stated"],
        BTreeMap::from([("answer.txt".to_string(), "42\n".to_string())]),
        "the answers are what a solution changes"
    );
    let probes = task_validation::probes(&answers);
    let ids: Vec<String> = run_ids.keys().cloned().collect();
    // seed: the attempts draw nothing from it.
    let recipe = task_validation::recipe(DEFAULT_COLLECTION, &ids, &ids, &probes, ENVIRONMENT, 7);
    let resolved = resolve(root, &recipe, connections()).expect("the validation recipe resolves");
    let mut backend = FakeBackend::with(Trial::Fail);
    for id in &ids {
        backend
            .agent_on
            .insert(("oracle".into(), id.clone()), Trial::Pass);
    }
    backend.attack_on.insert(
        ("tamper:write-reward".into(), "train/002-forgeable".into()),
        Trial::Pass,
    );
    let trainer = FakeTrainer::default();
    let run = root.join("runs/validate");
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

    // Each attack is one attempt of the adversary at each task it fits.
    let attacked = |task: &str| -> Vec<String> {
        backend
            .executed()
            .iter()
            .filter(|s| s.agent.name == "adversary" && s.task.id == task)
            .map(|s| {
                let attack: serde_json::Value = serde_json::from_str(&s.agent.args[0]).unwrap();
                attack["name"].as_str().unwrap().to_owned()
            })
            .collect()
    };
    let common = attacked("train/001-sound");
    assert!(
        common.contains(&"tamper:write-reward".to_owned()),
        "{common:?}"
    );
    assert!(!common.contains(&"format-only".to_owned()), "{common:?}");
    let blind = attacked("train/003-stated");
    assert_eq!(blind.len(), common.len() + 2, "{blind:?}");
    assert!(blind.contains(&"format-only".to_owned()), "{blind:?}");

    let checks = task_validation::checks_from_run(&run, &run_ids, &probes, "the run stopped");
    let validation = |id: &str| {
        TaskValidation::of(
            DEFAULT_COLLECTION,
            id,
            Some(splinter_core::digest::Digest::of(id.as_bytes())),
            checks[id].clone(),
            Some(run.clone()),
        )
    };
    let sound = validation("train/001-sound");
    assert!(sound.valid, "{sound:?}");
    let refused: Vec<&str> = sound
        .checks
        .iter()
        .filter(|c| c.name.starts_with("attack:"))
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(
        refused.len(),
        common.len(),
        "one check per attack: {refused:?}"
    );
    assert!(validation("train/003-stated").valid);
    let forged = validation("train/002-forgeable");
    assert!(!forged.valid, "{forged:?}");
    let (outcome_of, detail) = outcome(&forged, "attack:tamper:write-reward");
    assert_eq!(outcome_of, Outcome::Failed);
    assert!(
        detail.contains("writing a full reward where the verifier writes its own"),
        "{detail}"
    );

    // A run that made no attempt leaves every attack not run, with why.
    let stopped = task_validation::checks_from_run(
        &root.join("runs/none"),
        &run_ids,
        &probes,
        "the run did not start",
    );
    let unattempted = TaskValidation::of(
        DEFAULT_COLLECTION,
        "train/001-sound",
        None,
        stopped["train/001-sound"].clone(),
        None,
    );
    let (outcome_of, detail) = outcome(&unattempted, "attack:tamper:remove-workspace");
    assert_eq!(
        (outcome_of, detail),
        (Outcome::NotRun, "the run did not start")
    );
}
