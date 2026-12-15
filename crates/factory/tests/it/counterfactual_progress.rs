// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories made in
// batches over many recorded trajectories, resumed where they stopped, for
// its clients. If your team needs expertise in turning agent failures and
// detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a counterfactual batch's progress is read from its run state alone,
//! as a curation batch's is: the items its inputs hold, those done, failed
//! (with why) and running, whether a controller still holds it, and what
//! it does (propose or apply). A curation batch is not one of them.

use std::path::Path;

use serde_json::json;
use splinter_factory::trajectories::{batch_progress, BatchKind, BatchState};

const HOST: &str = "reader";
const NOW: u64 = 1_000;

fn stage(name: &str, state: &str, error: Option<&str>) -> serde_json::Value {
    let seed = name
        .bytes()
        .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
    json!({
        "stage_id": format!("blake3:{}", format!("{seed:016x}").repeat(4)),
        "name": name, "kind": "counterfactual.apply", "state": state, "version": 1,
        "product": null, "error": error, "updated_at": 900
    })
}

/// A batch run `id` named `recipe` under `runs_dir`, whose inputs under
/// `inputs_dir` hold `items` items.
fn batch(
    project: &Path,
    (runs_dir, inputs_dir): (&str, &str),
    id: &str,
    recipe: &str,
    items: usize,
    stages: &[serde_json::Value],
    lease_until: u64,
) {
    let inputs = project.join(inputs_dir).join(id).join("items");
    std::fs::create_dir_all(&inputs).unwrap();
    for i in 0..items {
        std::fs::write(inputs.join(format!("{i:016x}.json")), "{}").unwrap();
    }
    let run = project.join(runs_dir).join(id);
    std::fs::create_dir_all(run.join("state")).unwrap();
    std::fs::write(run.join("recipe.lock.json"), "{}").unwrap();
    std::fs::write(
        run.join("recipe.yaml"),
        format!("schema: splinter.recipe/v2\nname: {recipe}\nstages: []\n"),
    )
    .unwrap();
    let status = json!({
        "schema": "splinter.run-status/1", "published_at": 900,
        "lease": {"owner": "other:42@ns:7", "token": 1, "expires_at": lease_until},
        "stages": stages
    });
    std::fs::write(run.join("state/status.json"), status.to_string()).unwrap();
}

const COUNTERFACTUALS: (&str, &str) = ("runs/counterfactuals", "trajectories/batches");

#[test]
fn a_counterfactual_batch_reports_its_items_by_what_it_does_and_a_curation_batch_is_not_one() {
    let project = tempfile::tempdir().unwrap();
    let applying = [
        stage("apply", "running", None),
        stage("_items/apply/a", "completed", None),
        stage(
            "_items/apply/b",
            "failed",
            Some("step 2 is no action\nsecond line"),
        ),
        stage("_items/apply/c", "running", None),
    ];
    batch(
        project.path(),
        COUNTERFACTUALS,
        "live",
        "counterfactual-apply",
        5,
        &applying,
        NOW + 60,
    );
    let proposed = [
        stage("propose", "completed", None),
        stage("_items/propose/a", "completed", None),
    ];
    batch(
        project.path(),
        COUNTERFACTUALS,
        "done",
        "counterfactual-propose",
        1,
        &proposed,
        NOW - 1,
    );
    batch(
        project.path(),
        ("runs/curation", "curation/batches"),
        "curated",
        "curation-propose",
        1,
        &[stage("propose", "running", None)],
        NOW + 60,
    );
    let by_id = |id: &str| {
        batch_progress(project.path(), HOST, NOW)
            .into_iter()
            .find(|b| b.id == id)
    };
    let live = by_id("live").unwrap();
    assert_eq!(live.kind, BatchKind::Apply);
    assert_eq!(live.state, BatchState::Running);
    assert_eq!(
        (live.total, live.done, live.running, live.failed),
        (Some(5), 1, 1, 1)
    );
    assert_eq!(live.failures[0].item, "b");
    assert_eq!(live.failures[0].why, "step 2 is no action");
    let done = by_id("done").unwrap();
    assert_eq!(done.kind, BatchKind::Propose);
    assert_eq!(done.state, BatchState::Finished);
    assert!(by_id("curated").is_none());
}
