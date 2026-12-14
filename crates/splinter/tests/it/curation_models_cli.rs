// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: the `splinter curation` verbs that ask a model, from the command
//! line against a live OpenAI-compatible endpoint.
//!
//! * `curation propose` asks the endpoint about each selected trajectory,
//!   stores every proposal, routes each to a person while the model is not
//!   calibrated, and run again asks nothing; a proposal accepted from the
//!   command line moves its trajectory's group.
//! * `curation propose` without a model names the missing release.
//! * `curation train-decision-model` plans the generated recipe with the
//!   settings brain's published contract takes, and starts it as a
//!   detached job over the examples' records; `curation decision-models`
//!   lists no release until one is made.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use splinter_app::demo;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;

const CURATION: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
model: curator
calibration: { min_labelled: 20, max_false_acceptance: 0.2, max_false_rejection: 0.3, min_admission_agreement: 0.7 }
";

struct Cli {
    root: PathBuf,
    home: PathBuf,
    endpoint: ScriptedEndpoint,
    key: PathBuf,
    store: PathBuf,
    _dir: tempfile::TempDir,
}

impl Cli {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let project = demo::build(&dir.path().join("demo")).unwrap();
        let root = project.root.clone();
        std::fs::create_dir_all(root.join("policies")).unwrap();
        std::fs::write(root.join("policies/vim-sft.yaml"), CURATION).unwrap();
        let key = dir.path().join("brain.key");
        std::fs::write(&key, SCRIPTED_KEY).unwrap();
        let store = dir.path().join("artifacts");
        std::fs::create_dir_all(&store).unwrap();
        let endpoint = ScriptedEndpoint::start(vec![Card::base("Qwen/Qwen3-4B")])
            .with_training(JobScript::over(store.clone()))
            .with_reply(|_| {
                json!({
                    "admission": {"decision": "reject", "objectives": []},
                    "messages": [],
                    "reason": "it never checked the file",
                    "needs_person": false,
                })
                .to_string()
            })
            .with_capabilities(json!([{ "model": "brain/train", "action": "train", "params": [
                { "name": "base", "type": "str", "required": true },
                { "name": "data", "type": "str", "required": true },
                { "name": "steps", "type": "int", "required": false, "min": 1.0, "max": 100000.0 },
                { "name": "rank", "type": "int", "required": false, "min": 1.0, "max": 256.0 },
                { "name": "seed", "type": "int", "required": false }
            ]}]));
        // The repository's own connection is the one its batches reach.
        std::fs::write(
            root.join("connections.yaml"),
            format!(
                "connections:\n  brain: {{ protocol: openai, url: \"{}\" }}\n",
                endpoint.url()
            ),
        )
        .unwrap();
        Self {
            home: root.join(".home"),
            root,
            endpoint,
            key,
            store,
            _dir: dir,
        }
    }

    fn json(&self, args: &[&str]) -> (i32, Value) {
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args([
                "--json",
                "--brain-endpoint",
                &self.endpoint.url(),
                "--brain-key-file",
                self.key.to_str().unwrap(),
                "--brain-artifact-store",
                self.store.to_str().unwrap(),
            ])
            .args(args)
            .env_clear()
            .env("HOME", &self.home)
            .current_dir(&self.root)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let value = serde_json::from_str(&stdout).unwrap_or_else(
            |_| json!({ "stdout": stdout, "stderr": String::from_utf8_lossy(&output.stderr) }),
        );
        (output.status.code().unwrap_or(-1), value)
    }

    fn root(&self) -> &Path {
        &self.root
    }
}

const SELECTION: [&str; 4] = ["--run", demo::RUN, "--stage", "local"];

#[test]
fn propose_asks_a_live_endpoint_stores_every_proposal_and_run_again_asks_nothing() {
    let cli = Cli::new();
    let propose = [
        &["curation", "propose", "--policy", "vim-sft"][..],
        &SELECTION,
        &["--model", "brain:Qwen/Qwen3-4B", "--concurrency", "2"],
    ]
    .concat();
    let (code, ran) = cli.json(&propose);
    assert_eq!(code, 0, "{ran}");
    let asked = ran["plan"]["pending"].as_array().unwrap().len();
    assert!(asked > 0, "{ran}");
    assert_eq!(ran["stored"], asked, "{ran}");
    let seen = cli.endpoint.seen();
    assert_eq!(seen.len(), asked, "one call per trajectory");
    assert!(seen.iter().all(|s| s.model == "Qwen/Qwen3-4B"));

    // Not calibrated: every proposal goes to a person.
    let (code, queue) = cli.json(&["curation", "queue", "--policy", "vim-sft"]);
    assert_eq!(code, 0, "{queue}");
    assert_eq!(queue["counts"]["needs-person"], asked, "{queue}");
    let entry = &queue["entries"][0];
    assert!(
        entry["routing"].to_string().contains("not calibrated"),
        "{entry}"
    );

    // Run again, nothing is asked.
    let (code, again) = cli.json(&propose);
    assert_eq!(code, 0, "{again}");
    assert_eq!(again["stored"], 0, "{again}");
    assert_eq!(cli.endpoint.seen().len(), asked);

    // Accepted from the command line, its trajectory is rejected by a person.
    let id = entry["proposal"]["id"].as_str().unwrap();
    let (code, decided) = cli.json(&["curation", "accept", id, "--author", "ann"]);
    assert_eq!(code, 0, "{decided}");
    let (_, queue) = cli.json(&["curation", "queue", "--policy", "vim-sft"]);
    assert_eq!(queue["counts"]["rejected"], 1, "{queue}");
    assert_eq!(queue["counts"]["needs-person"], asked - 1, "{queue}");

    // Without a model, the policy's release is asked for, and it has none.
    let (code, refused) = cli.json(
        &[
            &["curation", "propose", "--policy", "vim-sft"][..],
            &SELECTION,
        ]
        .concat(),
    );
    assert_ne!(code, 0, "{refused}");
    assert!(
        refused.to_string().contains("released no decision model"),
        "{refused}"
    );
}

#[test]
fn a_decision_model_is_planned_and_started_without_a_recipe_written_by_hand() {
    let cli = Cli::new();
    // One reviewed trajectory kept as an example.
    let (_, trials) = cli.json(&["query", "trials", demo::RUN, "--stage", "local"]);
    let key = &trials["items"][0]["trial"]["slot"];
    let slot = format!(
        "{}/{}/{}",
        key["pass"].as_str().unwrap(),
        key["task"].as_str().unwrap(),
        key["slot"]
    );
    let trial = [demo::RUN, "--stage", "local", "--slot", slot.as_str()];
    let (code, excluded) = cli.json(
        &[
            &["derive", "exclude"][..],
            &trial,
            &["--reason", "it wandered"],
        ]
        .concat(),
    );
    assert_eq!(code, 0, "{excluded}");
    let (code, example) =
        cli.json(&[&["curation", "example"][..], &trial, &["--author", "ann"]].concat());
    assert_eq!(code, 0, "{example}");

    // seed: the training and split seeds are given so none is drawn and printed.
    let train = [
        "curation",
        "train-decision-model",
        "--policy",
        "vim-sft",
        "--base",
        "brain:Qwen/Qwen3-4B",
        "--rank",
        "8",
        "--steps",
        "20",
        "--seed",
        "3",
        "--split-seed",
        "5",
        "--validation-share",
        "0",
    ];
    let (code, planned) = cli.json(&[&train[..], &["--plan"]].concat());
    assert_eq!(code, 0, "{planned}");
    let recipe = planned["plan"]["recipe"].as_str().unwrap();
    assert!(
        recipe.contains("dataset.import") && recipe.contains("model.train"),
        "{recipe}"
    );
    let dir = planned["plan"]["dir"].as_str().unwrap().to_owned();
    assert!(!cli.root().join(&dir).exists(), "a plan writes nothing");

    // A setting brain's contract does not take is refused in brain's words.
    let (code, refused) = cli.json(&[&train[..], &["--plan", "--grad-accum", "4"]].concat());
    assert_ne!(code, 0, "{refused}");
    assert!(refused.to_string().contains("grad_accum"), "{refused}");

    let (code, started) = cli.json(&train);
    assert_eq!(code, 0, "{started}");
    assert_eq!(started["started"]["dataset"]["train"], 1, "{started}");
    // brain checked the run over the records it trains on before it started.
    assert_eq!(
        started["started"]["validation"]["datasets"]["train"]["records"], 1,
        "{started}"
    );
    let checked = cli.endpoint.jobs().created();
    assert!(
        checked
            .iter()
            .any(|job| job["validate_only"] == true && job["seed"] == 3),
        "{checked:?}"
    );
    assert_eq!(started["plan"]["dir"], dir.as_str());
    let run = cli.root().join(started["plan"]["run"].as_str().unwrap());
    assert!(
        run.join("recipe.yaml").is_file(),
        "the run keeps its generated recipe"
    );
    assert!(cli.root().join(&dir).join("dataset/train.jsonl").is_file());

    let (code, releases) = cli.json(&["curation", "decision-models", "--policy", "vim-sft"]);
    assert_eq!(code, 0, "{releases}");
    assert_eq!(releases, json!([]));
}
