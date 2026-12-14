// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: `splinter curation` from the command line: a policy is checked
//! with every problem named; a trajectory is graded by code and the
//! verifier, a person's grade is kept apart and its disagreement read
//! back; a person's review becomes a curation example; the queue of a
//! policy with no proposal is empty; the recorded run is left as it was.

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

fn digest_of_tree(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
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

const GRADING: &str = "schema: splinter.grading-policy/v1
name: careful
version: 1
criteria:
  - { criterion: correctness, by: verifier }
  - { criterion: tool-use, by: code, measure: failed-calls }
";

const CURATION: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
model: curator
calibration: { min_labelled: 20, max_false_acceptance: 0.2, max_false_rejection: 0.3, min_admission_agreement: 0.7 }
";

#[test]
fn a_trajectory_is_graded_and_its_review_kept_as_an_example_from_the_command_line() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let run = |args: &[&str]| json(&root, &home, args);
    std::fs::create_dir_all(root.join("policies")).unwrap();
    std::fs::write(root.join("policies/careful.yaml"), GRADING).unwrap();
    std::fs::write(root.join("policies/vim-sft.yaml"), CURATION).unwrap();
    std::fs::write(
        root.join("policies/broken.yaml"),
        GRADING
            .replace("version: 1", "version: 0")
            .replace("by: verifier", "by: model"),
    )
    .unwrap();
    let before = digest_of_tree(&root.join(demo::RUN));

    let (code, checked) = run(&["curation", "check", "policies/broken.yaml"]);
    assert_eq!(code, 1, "{checked}");
    assert_eq!(
        checked["problems"].as_array().unwrap().len(),
        2,
        "{checked}"
    );
    let (code, checked) = run(&["curation", "check", "policies/vim-sft.yaml"]);
    assert_eq!(
        (code, checked["problems"].as_array().unwrap().len()),
        (0, 0)
    );

    let (_, trials) = run(&[
        "query",
        "trials",
        demo::RUN,
        "--stage",
        "local",
        "--filter",
        "grade=passed",
    ]);
    let key = &trials["items"][0]["trial"]["slot"];
    let slot = format!(
        "{}/{}/{}",
        key["pass"].as_str().unwrap(),
        key["task"].as_str().unwrap(),
        key["slot"]
    );
    let trial = [demo::RUN, "--stage", "local", "--slot", slot.as_str()];

    let (code, grades) = run(&[
        "curation",
        "grade",
        "--policy",
        "careful",
        "--run",
        demo::RUN,
        "--stage",
        "local",
        "--slot",
        slot.as_str(),
    ]);
    assert_eq!(code, 0, "{grades}");
    let grade = &grades[0];
    assert_eq!(grade["scores"]["correctness"]["value"], 1.0, "{grade}");
    assert_eq!(grade["grader"]["kind"], "code");
    assert_eq!(grade["policy"]["version"], 1);

    let (code, person) = run(&[
        &["curation", "person-grade", "--policy", "careful"][..],
        &trial,
        &[
            "--score",
            "tool-use=3",
            "--evidence",
            "it fumbled the file",
            "--author",
            "ann",
        ],
    ]
    .concat());
    assert_eq!(code, 0, "{person}");
    assert_eq!(person[0]["grader"]["kind"], "person");
    let (_, all) = run(&["curation", "grades"]);
    assert_eq!(all.as_array().unwrap().len(), 2);
    let (_, found) = run(&["curation", "disagreements", "--policy", "careful"]);
    assert_eq!(found.as_array().unwrap().len(), 1, "{found}");
    assert_eq!(found[0]["criterion"], "tool-use");

    // Without a person's decision there is no example; after one there is.
    let (code, refused) = run(&[&["curation", "example"][..], &trial].concat());
    assert_ne!(code, 0, "{refused}");
    let (code, excluded) = run(&[
        &["derive", "exclude"][..],
        &trial,
        &["--reason", "it wandered"],
    ]
    .concat());
    assert_eq!(code, 0, "{excluded}");
    let (code, example) =
        run(&[&["curation", "example"][..], &trial, &["--author", "ann"]].concat());
    assert_eq!(code, 0, "{example}");
    assert_eq!(example[0]["decision"]["admission"]["decision"], "reject");
    let (_, examples) = run(&["curation", "examples"]);
    assert_eq!(examples.as_array().unwrap().len(), 1);

    let (code, queue) = run(&["curation", "queue", "--policy", "vim-sft"]);
    assert_eq!(code, 0, "{queue}");
    assert!(queue["entries"].as_array().unwrap().is_empty());

    assert_eq!(
        before,
        digest_of_tree(&root.join(demo::RUN)),
        "the run is unchanged"
    );
}
