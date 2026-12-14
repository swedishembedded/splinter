// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent training data corrected where the
// agent went wrong, for its clients. If your team needs expertise in
// learning from failed agent trajectories, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: `derive approve` and `derive exclude` record a person's decision
//! about a trial, naming its trace. `derive corrections --detach` makes the
//! fork of the run here and returns once the fork's controller is launched
//! as a detached job, as `run --detach` does (the workbench's `:correct` does the same): the fork
//! names the trials it continues, the source run is left as it was, and
//! `project status` follows the fork by its job.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::process::Command;

use serde_json::Value;
use splinter_app::demo;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;

use crate::project_cli::write;

/// `splinter --json args...` in `root` with `home` as the home directory:
/// its exit code and stdout as JSON.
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

/// Every file of `dir` with its bytes, in order.
fn files(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                all.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    all.sort();
    all
}

#[test]
fn a_correction_with_detach_is_carried_out_by_a_controller_job() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    write(
        &root.join("prompts/locate.md"),
        "Say where the attempt went wrong.\n",
    );
    write(
        &root.join("schemas/fork.json"),
        r#"{"type":"object","properties":{"keep_through":{"type":"integer"},"guidance":{"type":"string"}},"required":["keep_through","guidance"]}"#,
    );
    // The trainer the recipe's training stage is checked against.
    let store = dir.path().join("artifacts");
    let adapters = dir.path().join("adapters");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&adapters).unwrap();
    let brain = ScriptedEndpoint::start(vec![Card::base("Qwen/Qwen3-4B")])
        .with_training(JobScript::over(store.clone()))
        .serving_adapters(adapters.clone());
    let key = dir.path().join("brain.key");
    write(&key, SCRIPTED_KEY);
    let source = root.join(demo::RUN);
    let before = files(&source);

    // seed: the continuation's seed, given so none is drawn and printed.
    let (code, made) = json(
        &root,
        &home,
        &[
            "--brain-endpoint",
            &brain.url(),
            "--brain-key-file",
            key.to_str().unwrap(),
            "--brain-artifact-store",
            store.to_str().unwrap(),
            "--brain-adapter-dir",
            adapters.to_str().unwrap(),
            "derive",
            "corrections",
            demo::RUN,
            "--stage",
            "local",
            "--slot",
            "local/train/001-first/2",
            "--teacher",
            "teacher",
            "--instruction",
            "prompts/locate.md",
            "--output-schema",
            "schemas/fork.json",
            "--seed",
            "1",
            "--out",
            "runs/vim-corrected",
            "--detach",
        ],
    );
    assert_eq!(code, 0, "{made}");
    assert_eq!(made["job"]["launched"], true, "{made}");
    assert_eq!(made["corrections"]["trials"][0]["task"], "train/001-first");
    let fork = std::fs::canonicalize(root.join("runs/vim-corrected")).unwrap();
    assert_eq!(made["job"]["run"], fork.to_str().unwrap());
    let derivation: Value =
        serde_json::from_slice(&std::fs::read(fork.join("derivation.json")).unwrap()).unwrap();
    assert_eq!(derivation["kind"], "corrections");
    assert_eq!(files(&source), before, "the source run is left as it was");

    // The project follows the fork by the job that carries it out.
    let (code, status) = json(&root, &home, &["project", "status"]);
    assert_eq!(code, 0, "{status}");
    let followed = status["runs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|run| run["run"].as_str() == Some(fork.to_str().unwrap()))
        .unwrap_or_else(|| panic!("the fork is not listed: {status}"));
    assert_eq!(
        followed["job"]["record"]["spec"], made["job"]["job"]["spec"],
        "{status}"
    );
}

#[test]
fn a_trial_is_approved_or_excluded_from_the_command_line_naming_its_trace() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let decide = |verb: &str, slot: &str| {
        json(
            &root,
            &home,
            &[
                "derive",
                verb,
                demo::RUN,
                "--stage",
                "local",
                "--slot",
                slot,
                "--reason",
                "read it through",
            ],
        )
    };
    let (code, approved) = decide("approve", "local/train/001-first/0");
    assert_eq!(code, 0, "{approved}");
    assert_eq!(approved["decision"], "approved", "{approved}");
    let (code, excluded) = decide("exclude", "local/train/001-first/1");
    assert_eq!(code, 0, "{excluded}");
    assert_eq!(excluded["decision"], "rejected", "{excluded}");

    let lines: Vec<Value> = std::fs::read_to_string(root.join("reviews/decisions.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let decided: Vec<(&str, &str)> = lines
        .iter()
        .map(|l| {
            (
                l["decision"].as_str().unwrap(),
                l["trace"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        decided,
        [
            ("approved", approved["trial"]["trace"].as_str().unwrap()),
            ("rejected", excluded["trial"]["trace"].as_str().unwrap())
        ]
    );
    let (code, refused) = decide("approve", "local/train/nope/0");
    assert_eq!(code, 2, "{refused}");
}
