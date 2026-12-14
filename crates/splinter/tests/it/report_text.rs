// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning runs whose every report reads the
// same wherever it is shown, for its clients. If your team needs expertise
// in operator tooling for machine-learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: the text the command line prints for `query compare`, `query
//! loop` and `query compute` over the workbench's demo project, byte for
//! byte (the demo's directory written as `<demo>`). The workbench shows the
//! same text, so this holds both to one rendering.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::process::Command;

use splinter_app::demo;

/// `splinter args...` in the demo project with an empty home: its stdout,
/// the demo's directory written as `<demo>`.
fn text(root: &Path, home: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .args(args)
        .env_clear()
        .env("HOME", home)
        .current_dir(root)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "{args:?}: {stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout.replace(&root.display().to_string(), "<demo>")
}

#[test]
fn the_compare_loop_and_compute_reports_read_as_they_always_have() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let root = project.root.canonicalize().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    // seed: the intervals' seed, fixed so the report is one text.
    let compared = text(
        &root,
        &home,
        &[
            "query",
            "compare",
            demo::RUN,
            demo::FORKED_RUN,
            "--seed",
            "7",
        ],
    );
    assert_eq!(compared, COMPARED, "{compared}");
    // seed: as above; the demo's run root holds no generation.
    let generations = text(&root, &home, &["query", "loop", "runs", "--seed", "7"]);
    assert_eq!(generations, GENERATIONS, "{generations}");
    let compute = text(&root, &home, &["query", "compute", demo::RUN]);
    assert_eq!(compute, COMPUTE, "{compute}");
}

const COMPARED: &str = "\
intervals bootstrapped from seed 7
  [0] runs/vim
  [1] runs/fork-r16
eval-lora-r8
  [0] candidate 1.000 [0.676, 1.000]  baseline 0.250 [0.071, 0.591]  improved
  [1] no such evaluation
  [0] vs [1]: incomparable (evaluation)
eval-lora-r16
  [0] no such evaluation
  [1] candidate 1.000 [0.676, 1.000]  baseline 0.250 [0.071, 0.591]  improved
  [0] vs [1]: incomparable (evaluation)
";

const GENERATIONS: &str = "intervals bootstrapped from seed 7\nno generations\n";

const COMPUTE: &str = "\
runs/vim
jobs
  not recorded: no job of the state root ran its controller: it was carried out in the process \
that started it, or under another state root
stages
  not recorded: no committed stage recorded the devices brain held for it
servers
  not recorded: no committed stage reached a brain server
baseline
  not recorded: the run keeps no baseline-v1 record (baseline.json)
";
