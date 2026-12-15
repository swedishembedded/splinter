// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories made in
// batches over many recorded trajectories, resumed where they stopped, for
// its clients. If your team needs expertise in turning agent failures and
// detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a counterfactual batch over the trajectories marked in the
//! workbench's Trajectories view, the way a person asks for one, in a
//! pseudo-terminal over the demo project: two trajectories are marked and
//! a transformation that names no message is applied to them as a detached
//! job; the job stores one counterfactual of each, the recorded run left as
//! it was.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::pty::Session;

/// Every file under `dir` with its bytes, in order.
fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap().flatten() {
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                pending.push(path);
            } else {
                all.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
            }
        }
    }
    all.sort();
    all
}

/// How many counterfactuals the project's annotation file names.
fn counterfactuals(demo: &Path) -> usize {
    std::fs::read_to_string(demo.join("annotations/messages.jsonl"))
        .map_or(0, |text| text.matches("\"counterfactual\"").count())
}

#[test]
fn trajectories_are_marked_and_a_counterfactual_batch_over_them_runs_as_a_detached_job() {
    let home = tempfile::tempdir().unwrap();
    let mut s = Session::launch_in(home.path(), &["tui", "--demo"]);
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));
    let start = String::from_utf8_lossy(&s.raw.lock().unwrap()).into_owned();
    let demo = start
        .lines()
        .find_map(|l| l.split("building the demo project in ").nth(1))
        .map(|d| PathBuf::from(d.trim()))
        .expect("the demo says where it is built");
    let recorded = files(&demo.join("runs/vim"));

    // Two trajectories marked, the mark drawn before their names.
    s.press(b"y");
    s.wait_for("Trajectories", Duration::from_secs(30));
    s.wait_for("train/001-first", Duration::from_secs(30));
    s.press(b"ggcjc");
    s.wait_for("+ ", Duration::from_secs(10));

    // A transformation that names no message, applied to exactly them.
    s.press(b":cf-batch apply alternative-solution solve it afresh\r");
    s.wait_for("counterfactual batch over 2", Duration::from_secs(60));

    // The job stores one counterfactual of each as the view reads it.
    let until = Instant::now() + Duration::from_secs(240);
    while counterfactuals(&demo) < 2 {
        assert!(
            Instant::now() < until,
            "the batch stored {} counterfactuals",
            counterfactuals(&demo)
        );
        std::thread::sleep(Duration::from_millis(500));
    }
    assert_eq!(counterfactuals(&demo), 2);
    assert_eq!(
        files(&demo.join("runs/vim")),
        recorded,
        "the recorded run is left as it was"
    );
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
}
