// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a long batch can be watched from any machine and a
// stalled one is seen as stalled, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a batch run's progress is read from its run state alone: how many
//! of the items its inputs hold are done, which failed and why, and whether
//! a controller still holds it. A read is bounded, and writes nothing.

use std::path::Path;

use serde_json::json;
use splinter_factory::curate::{
    batch_progress, BatchKind, BatchState, MAX_FAILURES, MAX_REASON_CHARS,
};

const HOST: &str = "reader";
const NOW: u64 = 1_000;

/// A stable 64-hex digest text per stage name.
fn stage_hex(name: &str) -> String {
    let seed = name
        .bytes()
        .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
    format!("{seed:016x}").repeat(4)
}

fn stage(name: &str, state: &str, error: Option<&str>) -> serde_json::Value {
    json!({
        "stage_id": format!("blake3:{}", stage_hex(name)),
        "name": name, "kind": "curation.propose", "state": state, "version": 1,
        "product": null, "error": error, "updated_at": 900
    })
}

/// The batch `id` of `project`: its inputs hold `items` items, its run's
/// state the `stages`, held by a controller until `lease_until`.
fn batch(project: &Path, id: &str, items: usize, stages: &[serde_json::Value], lease_until: u64) {
    let inputs = project.join("curation/batches").join(id).join("items");
    std::fs::create_dir_all(&inputs).unwrap();
    for i in 0..items {
        std::fs::write(inputs.join(format!("{i:016x}.json")), "{}").unwrap();
    }
    let run = project.join("runs/curation").join(id);
    std::fs::create_dir_all(run.join("state")).unwrap();
    std::fs::write(run.join("recipe.lock.json"), "{}").unwrap();
    std::fs::write(
        run.join("recipe.yaml"),
        "schema: splinter.recipe/v2\nname: curation-propose\nstages: []\n",
    )
    .unwrap();
    let status = json!({
        "schema": "splinter.run-status/1", "published_at": 900,
        "lease": {"owner": "other:42@ns:7", "token": 1, "expires_at": lease_until},
        "stages": stages
    });
    std::fs::write(run.join("state/status.json"), status.to_string()).unwrap();
}

fn item(id: &str, state: &str, error: Option<&str>) -> serde_json::Value {
    stage(&format!("_items/propose/{id}"), state, error)
}

#[test]
fn a_running_batch_reports_its_items_done_failed_with_why_and_still_to_ask() {
    let project = tempfile::tempdir().unwrap();
    let stages = [
        stage("propose", "running", None),
        item("a", "completed", None),
        item("b", "completed", None),
        item("c", "failed", Some("the model server refused\nsecond line")),
        item("d", "running", None),
    ];
    batch(project.path(), "live", 6, &stages, NOW + 60);
    let all = batch_progress(project.path(), HOST, NOW);
    assert_eq!(all.len(), 1);
    let live = &all[0];
    assert_eq!((live.id.as_str(), live.kind), ("live", BatchKind::Propose));
    assert_eq!(live.state, BatchState::Running);
    assert_eq!(
        (live.total, live.done, live.running, live.failed),
        (Some(6), 2, 1, 1)
    );
    assert_eq!(live.failures.len(), 1);
    assert_eq!(live.failures[0].item, "c");
    assert_eq!(live.failures[0].why, "the model server refused");
}

#[test]
fn a_batch_nobody_holds_any_more_is_stalled_until_its_stage_commits() {
    let project = tempfile::tempdir().unwrap();
    let running = [
        stage("propose", "running", None),
        item("a", "completed", None),
    ];
    batch(project.path(), "gone", 3, &running, NOW - 1);
    let done = [
        stage("propose", "completed", None),
        item("a", "completed", None),
    ];
    batch(project.path(), "done", 1, &done, NOW - 1);
    let by_id = |id: &str| {
        batch_progress(project.path(), HOST, NOW)
            .into_iter()
            .find(|b| b.id == id)
            .unwrap()
    };
    assert_eq!(by_id("gone").state, BatchState::Stalled);
    assert_eq!(by_id("done").state, BatchState::Finished);
}

#[test]
fn a_batch_without_state_is_starting_and_without_inputs_has_no_total() {
    let project = tempfile::tempdir().unwrap();
    batch(project.path(), "new", 2, &[], NOW + 60);
    std::fs::remove_dir_all(project.path().join("curation")).unwrap();
    let all = batch_progress(project.path(), HOST, NOW);
    assert_eq!(all[0].state, BatchState::Starting);
    assert_eq!(all[0].total, None);
}

#[test]
fn what_is_reported_is_bounded() {
    let project = tempfile::tempdir().unwrap();
    let long = "x".repeat(MAX_REASON_CHARS * 2);
    let mut stages = vec![stage("propose", "running", None)];
    for i in 0..MAX_FAILURES + 5 {
        stages.push(item(&format!("{i:03}"), "failed", Some(&long)));
    }
    batch(project.path(), "many", 100, &stages, NOW + 60);
    let many = &batch_progress(project.path(), HOST, NOW)[0];
    assert_eq!(many.failed as usize, MAX_FAILURES + 5);
    assert_eq!(many.failures.len(), MAX_FAILURES);
    assert!(many
        .failures
        .iter()
        .all(|f| f.why.chars().count() == MAX_REASON_CHARS));
}

#[test]
fn a_project_without_batches_has_no_progress() {
    let project = tempfile::tempdir().unwrap();
    assert!(batch_progress(project.path(), HOST, NOW).is_empty());
}
