// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where every decision names the exact trial it is about, for
// its clients. If your team needs expertise in curating training data at
// scale, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a trial named the way the trials table names it (pass, task, index
//! among the task's attempts, attempt) resolves to the slot the run recorded
//! it in, whichever pass of its stage ran it: a stage with two passes holds
//! the same task and index once in each.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use serde_json::json;
use splinter_sdk::trajectories::slot_of;

fn trial(pass: &str, task: &str, slot: u32, attempt: u32) -> String {
    let zero = format!("blake3:{}", "0".repeat(64));
    json!({
        "schema": "splinter.trial/1",
        "slot": {"pass": pass, "task": task, "slot": slot},
        "attempt": attempt, "task": task, "task_digest": zero,
        "agent": {"name": "sven", "version": null, "invocation": zero},
        "grade": {"status": "graded", "cause": null, "counted": true, "score": 1.0,
                  "passed": true, "metrics": {}, "vetoes": []},
        "native_dir": "x"
    })
    .to_string()
}

/// A run whose stage `local` holds two passes over the same task.
fn run_with_two_passes(dir: &Path) {
    std::fs::write(dir.join("recipe.lock.json"), "{}").unwrap();
    std::fs::create_dir_all(dir.join("local")).unwrap();
    let lines = [
        trial("student", "train/a", 0, 0),
        trial("student", "train/a", 1, 0),
        trial("teacher", "train/a", 0, 0),
        trial("teacher", "train/a", 0, 1),
    ];
    std::fs::write(dir.join("local/trials.jsonl"), lines.join("\n")).unwrap();
}

#[test]
fn a_trial_resolves_to_the_slot_of_its_own_pass_in_a_stage_of_several() {
    let dir = tempfile::tempdir().unwrap();
    run_with_two_passes(dir.path());
    // The same task, index and attempt is in both passes.
    let student = slot_of(dir.path(), "local", "student", "train/a", 0, 0).unwrap();
    assert_eq!(student.to_string(), "student/train/a/0");
    let teacher = slot_of(dir.path(), "local", "teacher", "train/a", 0, 1).unwrap();
    assert_eq!(teacher.to_string(), "teacher/train/a/0");
}

#[test]
fn a_trial_the_pass_does_not_hold_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    run_with_two_passes(dir.path());
    // The student's pass has no second attempt of its first slot.
    let refused = slot_of(dir.path(), "local", "student", "train/a", 0, 1).unwrap_err();
    assert!(
        refused.to_string().contains("student/train/a#0.1"),
        "{refused}"
    );
}
