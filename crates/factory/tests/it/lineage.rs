// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Lineages: a loop of generations written once and run until its stop rule
//! says, each generation the release before as its champion, every earlier
//! dataset as replay and every earlier held-out set as retention.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use splinter_factory::graph::compile;
use splinter_factory::lineage::{generation_device_seconds, Lineage, Spent};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{fork, Factory, Services};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo, RECIPE};

/// A later generation: the champion attempts the tasks, its verified attempts
/// are the dataset, the candidate continues the champion with every earlier
/// dataset as replay and is measured against it.
// seed: a generation's seeds are the lineage's to give; the fakes draw nothing from them.
const GENERATION: &str = "schema: splinter.recipe/v2
name: generation
params: { champion_seed: { type: integer }, train_seed: { type: integer } }
inputs: { tasks: { kind: tasks }, replay: { kind: dataset } }
models: { champion: ~, student: ~ }
stages:
  - { id: attempts, uses: attempt.collect, inputs: { tasks: $inputs.tasks },
      with: { agent: sven, model: champion, environment: environments/vim.yaml, attempts: 2, seed: $params.champion_seed } }
  - { id: sft, uses: dataset.project, inputs: { attempts: [$stages.attempts.attempts] }, with: { target: student, seed: 3 } }
  - { id: train, uses: model.train, inputs: { dataset: $stages.sft.dataset, replay: $inputs.replay },
      with: { base: student, method: lora, start: champion, params: { rank: 8 }, seed: $params.train_seed } }
  - { id: measured, uses: evaluation, inputs: { candidate: $stages.train.model },
      with: { plan: eval/dev.yaml, agent: sven, baseline: champion } }
outputs: { dataset: $stages.sft.dataset, model: $stages.train.model, held_out: $inputs.tasks,
           unseen: $stages.measured.evaluation }
";

// seed: the lineage states its seeds; the test checks how they grow, the fakes draw nothing from them.
const LINEAGE: &str = "schema: splinter.lineage/v1
name: loop
recipe: recipes/first.yaml
from: { generation: 1, release: release, replay: [$stages.sft.dataset], held_out: [$stages.tasks.tasks] }
generation:
  workflow: workflows/generation.yaml
  inputs: { tasks: $stages.tasks.tasks }
  params: { train_seed: 1 }
  seeds: { champion_seed: 41 }
  seed_step: 10
  retention: { plan: eval/retention.yaml, profile: chat }
  promotion: { requires: [target] }
stop: { generations: 3, unpromoted: 2 }
";

/// The repository's recipe as generation 1: its release promotes on its target.
fn first() -> String {
    RECIPE
        .replace(
            "with: { promote: false }",
            "with: { promote: true, requires: [target] }",
        )
        .replace("stages:\n", "agents: { chat: { agent: sven } }\nstages:\n")
}

fn stage<'v>(recipe: &'v Value, id: &str) -> &'v Value {
    recipe["stages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == id)
        .unwrap()
}

#[test]
fn each_generation_is_served_the_release_before_and_replays_every_dataset_before() {
    let lineage = Lineage::parse(LINEAGE).unwrap();
    let text = lineage.extended(&first(), 2).unwrap();
    let recipe: Value = serde_yaml::from_str(&text).unwrap();
    assert_eq!(recipe["models"]["champion-g2"], "champion:.#release");
    assert_eq!(recipe["models"]["champion-g3"], "champion:.#release-g2");
    let g3 = stage(&recipe, "g3");
    assert_eq!(
        g3["inputs"]["replay"],
        serde_json::json!(["$stages.sft.dataset", "$stages.g2.dataset"])
    );
    assert_eq!(
        g3["with"]["params"]["champion_seed"], 51,
        "the seed grows by its step"
    );
    assert_eq!(stage(&recipe, "g2")["with"]["params"]["champion_seed"], 41);
    // Generation 3 must not regress on the held-out tasks of 1 and 2.
    let release = stage(&recipe, "release-g3");
    assert_eq!(
        release["inputs"]["evaluations"].as_array().unwrap().len(),
        3
    );
    assert_eq!(
        stage(&recipe, "forget-g3-2")["inputs"]["tasks"],
        "$stages.g2.held_out"
    );
    // It is an ordinary recipe: it compiles.
    let load = |path: &str| match path {
        "workflows/generation.yaml" => Ok(GENERATION.to_owned()),
        other => Err(format!("{other}: no such file")),
    };
    compile(&text, &splinter_factory::builtins::registry(), &load)
        .unwrap_or_else(|e| panic!("{}\n{text}", e.0.join("\n")));
}

#[test]
fn a_lineage_stops_by_its_rule_and_one_that_never_would_is_refused() {
    let lineage = Lineage::parse(LINEAGE).unwrap();
    let none = Spent::default();
    assert!(!lineage.stops(1, &[true], &none));
    assert!(!lineage.stops(2, &[true, false], &none) && lineage.stops(2, &[false, false], &none));
    assert!(
        lineage.stops(3, &[true, true, true], &none),
        "at most three generations"
    );
    let never = LINEAGE.replace("stop: { generations: 3, unpromoted: 2 }", "stop: {}");
    assert!(Lineage::parse(&never)
        .unwrap_err()
        .0
        .join("")
        .contains("never stop"));
    // The champion is the lineage's to bind: the release before.
    let bound = LINEAGE.replace(
        "  inputs: { tasks: $stages.tasks.tasks }\n",
        "  inputs: { tasks: $stages.tasks.tasks }\n  models: { champion: student }\n",
    );
    assert!(Lineage::parse(&bound)
        .unwrap_err()
        .0
        .join("")
        .contains("the lineage's to bind"));
}

#[test]
fn a_lineage_runs_generation_after_generation_each_a_fork_of_the_one_before() {
    let repo = Repo::new();
    repo.write("recipes/first.yaml", &first());
    repo.write("workflows/generation.yaml", GENERATION);
    crate::factory_run::decisive(&repo);
    // seed: the plan must state its seed; the fake backend draws nothing from it.
    repo.write(
        "eval/retention.yaml",
        "schema: splinter.evalplan/v1\nenvironment: environments/vim.yaml\nattempts: 8\nseed: 6\ndecision: { alpha: 0.05 }\n",
    );
    // The base fails, every candidate (and so every champion after the
    // first promotion) passes: generation 1 promotes, and no later candidate
    // beats a champion as good as itself.
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    // brain's account of every training job: two cards for 30 s, 5 s of it waiting for them.
    let trainer = FakeTrainer {
        account: Some(
            serde_json::json!({"devices": ["cuda:0", "cuda:1"], "wall_secs": 30.0,
                                         "phases_secs": {"waiting_for_card": 5.0}}),
        ),
        ..FakeTrainer::default()
    };
    let lineage = Lineage::parse(LINEAGE).unwrap();
    let out = tempfile::tempdir().unwrap();
    let mut runs: BTreeMap<u32, std::path::PathBuf> = BTreeMap::new();
    let first_run = out.path().join("g1");
    crate::factory_run::run(
        &crate::factory_run::resolved(&repo, &first()),
        &first_run,
        &backend,
        &trainer,
    )
    .unwrap();
    runs.insert(1, first_run);
    let promoted = lineage
        .drive(&first(), |n, text| {
            let dir = out.path().join(format!("g{n}"));
            fork(&runs[&(n - 1)], &dir).map_err(|e| e.to_string())?;
            let resolved = resolve(&repo.root, text, connections()).map_err(|e| e.0.join("; "))?;
            let services = Services {
                withdrawals: None,
                backend: &backend,
                trainer: Some(&trainer),
                models: None,
                variables: None,
                online: None,
                build: splinter_core::build::BuildInfo::this_executable(),
            };
            Factory::open(&resolved, &dir, services, "test")
                .and_then(|mut f| f.run())
                .map_err(|e| e.to_string())?;
            runs.insert(n, dir.clone());
            let release = released(&dir, n);
            let spent = Spent {
                seconds: 0.0,
                device_seconds: generation_device_seconds(&dir, n).map_err(|e| e.to_string())?,
            };
            Ok((release["promoted"].is_string(), spent))
        })
        .unwrap();
    assert_eq!(
        promoted,
        [false, false],
        "stopped after two generations promoted nothing"
    );
    // Each candidate records the device time brain accounted for its training: two cards, 25 s each.
    let candidate: Value =
        serde_json::from_slice(&std::fs::read(runs[&2].join("g2.train/report.json")).unwrap())
            .unwrap();
    assert_eq!(candidate["device_seconds"], 50.0, "{candidate}");
    assert_eq!(generation_device_seconds(&runs[&2], 2).unwrap(), 50.0);
    // The champion generation 1 promoted is kept through both.
    let first_release = released_at(&runs[&1].join("release/release.json"));
    let last = released(&runs[&3], 3);
    assert_eq!(
        last["champion"]["candidate"], first_release["promoted"],
        "{last}"
    );

    // Read back for the workbench: each generation's run, release and
    // held-out measurement, by number.
    // seed: the intervals' seed; which pairs are won does not depend on it.
    let generations = splinter_factory::query::campaign::loop_generations(out.path(), 3).unwrap();
    let numbers: Vec<u32> = generations.iter().map(|g| g.number).collect();
    assert_eq!(numbers, [1, 2, 3]);
    assert!(generations.iter().all(|g| g.finished));
    assert_eq!(generations[2].run, runs[&3]);
    let release = |n: usize| generations[n].release.as_ref().unwrap();
    assert_eq!(
        release(0).promoted.as_deref(),
        first_release["promoted"].as_str()
    );
    assert_eq!(release(1).stage, "release-g2");
    assert_eq!(release(1).promoted, None);
    let own = generations[1]
        .readings
        .iter()
        .find(|r| r.purpose.as_deref() == Some("target"))
        .expect("the release read its own held-out measurement");
    assert_eq!(
        (own.candidate.as_str(), own.decision.as_deref()),
        ("g2.train", Some("not_improved"))
    );
    let retention: Vec<&str> = generations[2]
        .evaluations
        .iter()
        .filter(|e| e.purpose.as_deref() == Some("retention"))
        .map(|e| e.stage.as_str())
        .collect();
    assert_eq!(
        retention,
        ["forget-g3-1", "forget-g3-2"],
        "generation 3 is held to both earlier held-out sets"
    );

    // A generation's own held-out measurement lies inside its workflow
    // stage; it is observed under its expanded key, of the candidate the
    // workflow trained, and the loop reader reads it.
    let own = generations[1]
        .measurement
        .as_ref()
        .expect("generation 2's own evaluation is observed");
    assert_eq!(
        (
            own.stage.as_str(),
            own.candidate.as_str(),
            own.purpose.as_deref()
        ),
        ("g2.measured", "g2.train", Some("target"))
    );
    assert!(own.candidate_arm.pass_rate.is_some(), "{own:?}");
    assert!(generations[1]
        .evaluations
        .iter()
        .any(|e| e.stage == "g2.measured"));
    let listed: Vec<String> = splinter_factory::query::evaluations(&runs[&2], 3)
        .unwrap()
        .into_iter()
        .map(|e| e.stage)
        .collect();
    assert!(listed.contains(&"g2.measured".to_owned()), "{listed:?}");
    let compared =
        splinter_factory::query::compare::runs(&[runs[&2].clone(), runs[&3].clone()], 3).unwrap();
    let nested = compared
        .evaluations
        .iter()
        .find(|e| e.stage == "g2.measured")
        .expect("the nested evaluation is compared");
    assert!(nested.sides.iter().all(|s| s.evaluation.is_some()));
}

fn released(dir: &Path, n: u32) -> Value {
    released_at(&dir.join(format!("release-g{n}/release.json")))
}

fn released_at(file: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap()
}

#[test]
fn a_lineage_stops_once_its_generations_took_the_hours_it_was_given() {
    let lineage = Lineage::parse(&LINEAGE.replace(
        "stop: { generations: 3, unpromoted: 2 }",
        "stop: { hours: 2 }",
    ))
    .unwrap();
    // Every generation promotes and takes 50 minutes: the third crosses two hours.
    let fifty_minutes = Spent {
        seconds: 3000.0,
        device_seconds: 0.0,
    };
    let ran = lineage
        .drive(&first(), |_, _| Ok((true, fifty_minutes)))
        .unwrap();
    assert_eq!(ran.len(), 3);
    let none = LINEAGE.replace(
        "stop: { generations: 3, unpromoted: 2 }",
        "stop: { hours: 0 }",
    );
    assert!(Lineage::parse(&none)
        .unwrap_err()
        .0
        .join("")
        .contains("positive number of hours"));
}

#[test]
fn a_lineage_stops_once_its_training_held_the_device_hours_it_was_given() {
    let lineage = Lineage::parse(&LINEAGE.replace(
        "stop: { generations: 3, unpromoted: 2 }",
        "stop: { gpu_hours: 1 }",
    ))
    .unwrap();
    // Every generation promotes and trains on two cards for 20 minutes: the second crosses one device-hour.
    let forty_device_minutes = Spent {
        seconds: 1500.0,
        device_seconds: 2400.0,
    };
    let ran = lineage
        .drive(&first(), |_, _| Ok((true, forty_device_minutes)))
        .unwrap();
    assert_eq!(ran.len(), 2);
    let none = LINEAGE.replace(
        "stop: { generations: 3, unpromoted: 2 }",
        "stop: { gpu_hours: 0 }",
    );
    assert!(Lineage::parse(&none)
        .unwrap_err()
        .0
        .join("")
        .contains("positive number of device-hours"));
}
