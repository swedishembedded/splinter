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
