// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: `splinter dataset spec` and `splinter dataset snapshot` work on
//! the project's dataset specifications and snapshots from the command
//! line: a specification is checked on its own, an incompatible objective
//! and projection named; a preview or build without a brain service to
//! check the records is refused with what to configure, and keeps nothing.
//! A snapshot trains without a recipe written by hand, checked by brain
//! over its records before the run is started.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::process::Command;

use serde_json::Value;
use splinter_app::demo;

fn json(root: &Path, home: &Path, args: &[&str]) -> (i32, Value) {
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .arg("--json")
        .args(args)
        .env_clear()
        .env("HOME", home)
        .current_dir(root)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "{args:?} printed no JSON ({e}): {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (output.status.code().unwrap_or(-1), value)
}

#[test]
fn a_dataset_spec_is_checked_and_needs_brain_to_build() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let run = |args: &[&str]| json(&root, &home, args);
    // seed: a specification states its seed; nothing is drawn here.
    let spec = format!(
        "schema: splinter.dataset-spec/v1\nname: demo\ntarget: \"brain:Qwen/Qwen3-4B\"\n\
         sources:\n  - run: {}\nseed: 7\n",
        demo::RUN
    );
    std::fs::create_dir_all(root.join("datasets")).unwrap();
    std::fs::write(root.join("datasets/demo.yaml"), &spec).unwrap();
    std::fs::write(
        root.join("datasets/mixed.yaml"),
        format!("{spec}objective: preference\nprojection: native-sft\n"),
    )
    .unwrap();

    let (code, checked) = run(&["dataset", "spec", "check", "datasets/demo.yaml"]);
    assert_eq!(code, 0, "{checked}");
    assert_eq!(checked["problems"], serde_json::json!([]));
    let (code, mixed) = run(&["dataset", "spec", "check", "datasets/mixed.yaml"]);
    assert_ne!(code, 0, "{mixed}");
    assert!(
        mixed["problems"][0]
            .as_str()
            .unwrap()
            .contains("native-sft"),
        "{mixed}"
    );

    let (code, refused) = run(&["dataset", "spec", "build", "datasets/demo.yaml"]);
    assert_ne!(code, 0, "{refused}");
    assert!(
        refused.to_string().contains("no brain service"),
        "{refused}"
    );
    let (code, listed) = run(&["dataset", "snapshot", "list"]);
    assert_eq!(code, 0, "{listed}");
    assert_eq!(listed, serde_json::json!([]));
}

#[test]
fn a_snapshot_trains_without_a_recipe_checked_by_brain_first() {
    use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
    use splinter_model::scripted::jobs::JobScript;

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let store = dir.path().join("artifacts");
    let adapters = dir.path().join("adapters");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&adapters).unwrap();
    let brain = ScriptedEndpoint::start(vec![Card::base("Qwen/Qwen3-4B")])
        .with_training(JobScript::over(store.clone()))
        .serving_adapters(adapters.clone())
        .with_capabilities(
            serde_json::json!([{ "model": "brain/train", "action": "train", "params": [
                { "name": "base", "type": "str", "required": true },
                { "name": "data", "type": "str", "required": true },
                { "name": "steps", "type": "int", "required": false, "min": 1.0, "max": 100000.0 },
                { "name": "rank", "type": "int", "required": false, "min": 1.0, "max": 256.0 },
                { "name": "seed", "type": "int", "required": false }
            ]}]),
        );
    let key = dir.path().join("brain.key");
    std::fs::write(&key, SCRIPTED_KEY).unwrap();
    let url = brain.url();
    let with_brain = |args: &[&str]| {
        let mut all = vec![
            "--brain-endpoint",
            url.as_str(),
            "--brain-key-file",
            key.to_str().unwrap(),
            "--brain-artifact-store",
            store.to_str().unwrap(),
            "--brain-adapter-dir",
            adapters.to_str().unwrap(),
        ];
        all.extend_from_slice(args);
        json(&root, &home, &all)
    };
    // seed: a specification states its seed; nothing is drawn here.
    std::fs::create_dir_all(root.join("datasets")).unwrap();
    std::fs::write(
        root.join("datasets/demo.yaml"),
        format!(
            "schema: splinter.dataset-spec/v1\nname: demo\ntarget: \"brain:Qwen/Qwen3-4B\"\n\
             sources:\n  - run: {}\n    slots: [local/train/001-first/0]\n\
             usage_policy: redistributable\nseed: 7\n",
            demo::RUN
        ),
    )
    .unwrap();
    let (code, built) = with_brain(&["dataset", "spec", "build", "datasets/demo.yaml"]);
    assert_eq!(code, 0, "{built}");
    let snapshot = built["snapshot"]["id"].as_str().unwrap().to_owned();

    // seed: the training's seed, given so none is drawn.
    let train = [
        "dataset",
        "snapshot",
        "train",
        &snapshot,
        "--base",
        "brain:Qwen/Qwen3-4B",
        "--steps",
        "2",
        "--rank",
        "4",
        "--seed",
        "3",
    ];
    let mut planning = train.to_vec();
    planning.push("--plan");
    let (code, planned) = with_brain(&planning);
    assert_eq!(code, 0, "{planned}");
    let recipe = planned["plan"]["recipe"].as_str().unwrap();
    assert!(recipe.contains("dataset.import"), "{recipe}");
    assert!(recipe.contains("model.train"), "{recipe}");
    assert!(
        recipe.contains("usage_policy: redistributable"),
        "the import states the specification's terms: {recipe}"
    );
    assert!(
        recipe.contains(planned["plan"]["records"].as_str().unwrap()),
        "the recipe imports the snapshot's own records: {recipe}"
    );
    assert!(planned["validation"]["datasets"]["train"]["records"].as_u64() > Some(0));
    assert!(planned.get("started").is_none(), "--plan starts nothing");
    let run = root.join(planned["plan"]["run"].as_str().unwrap());
    assert!(!run.exists(), "--plan writes no run");

    let (code, started) = with_brain(&train);
    assert_eq!(code, 0, "{started}");
    assert_eq!(started["started"]["launched"], true, "{started}");
    assert!(
        run.join("recipe.yaml").is_file(),
        "the run keeps its recipe"
    );
}
