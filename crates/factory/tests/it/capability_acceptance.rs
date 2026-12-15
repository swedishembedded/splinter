// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements release gates that hold a candidate model to
// its capability's acceptance and retention requirements, for its clients. If
// your team needs expertise in model release decisions, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a promotion that names a capability judges each candidate against
//! the capability's acceptance criteria and retention limits, records the
//! evidence of every requirement in the release, and promotes no candidate
//! that fails one; a mandatory limit no evaluation of the recipe measures
//! is refused before the run starts.

use std::path::Path;

use serde_json::Value;
use splinter_factory::capability::RequirementState;
use splinter_factory::observe::{observe, Options};
use splinter_factory::resolve::resolve;

use crate::capabilities::{project, write, CAPABILITY};
use crate::fakes::Outcome;
use crate::repo::connections;
use crate::template_runs::{run_text, Fakes};

fn recipe(root: &Path, promotion: &str) -> String {
    std::fs::read_to_string(root.join("recipes/agent-sft.yaml"))
        .unwrap()
        .replace("with: { promote: false }", promotion)
}

fn release(run: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(run.join("release/release.json")).unwrap()).unwrap()
}

/// The candidate passing all but the first `failed` slots of `task`.
fn failing_slots(task: &str, failed: u32) -> Fakes {
    let mut fakes = Fakes::new(&["train/001-hello"], 4);
    for slot in 0..failed {
        fakes
            .backend
            .candidate_slots
            .insert(format!("{task}#{slot}"), Outcome::Fail);
    }
    fakes
}

#[test]
fn a_candidate_below_its_capabilitys_acceptance_criteria_is_not_promoted() {
    let dir = project();
    let root = dir.path();
    let text = recipe(
        root,
        "with: { promote: true, requires: [target], capability: greeting }",
    );
    // Six of eight: improved over a base that passes none, below 0.9.
    run_text(
        root,
        &text,
        &root.join("runs/short"),
        &failing_slots("eval/001-greet", 2),
    );
    let record = release(&root.join("runs/short"));
    assert_eq!(record["promoted"], Value::Null, "{record:#}");
    let candidate = &record["candidates"][0];
    assert_eq!(candidate["gates"]["target"], "improved", "{candidate:#}");
    assert_eq!(candidate["eligible"], false);
    let requirement = &candidate["requirements"][0];
    assert_eq!(requirement["requirement"], "acceptance.min_pass_rate");
    assert_eq!(requirement["state"], "failed");
    assert_eq!(requirement["measured"], 0.75);
    assert_eq!(requirement["evaluation"], "eval");
    assert_eq!(requirement["next"], "teach");
    let report = std::fs::read_to_string(root.join("runs/short/release/report.md")).unwrap();
    assert!(report.contains("Capability greeting"), "{report}");

    // The observation of the run reads the same judgement back: the
    // decision about the candidate, and each requirement with what decided it.
    // seed: the interval's seed; the decision read back does not depend on it.
    let observed = observe(
        &root.join("runs/short"),
        &Options {
            seed: 3,
            utilisation: None,
        },
    )
    .unwrap();
    let decisions = &observed.generations[0].release.decisions;
    let [decision] = decisions.as_slice() else {
        panic!("one candidate was decided: {decisions:?}");
    };
    assert_eq!(decision.candidate, "lora");
    assert_eq!(decision.eligible, Some(false));
    assert_eq!(decision.capability.as_deref(), Some("greeting"));
    assert!(decision
        .gates
        .contains(&("target".to_owned(), "improved".to_owned())));
    let [requirement] = decision.requirements.as_slice() else {
        panic!("one requirement was judged: {decision:?}");
    };
    assert_eq!(requirement.requirement, "acceptance.min_pass_rate");
    assert_eq!(requirement.state, RequirementState::Failed);
    assert_eq!(requirement.measured, Some(0.75));
    assert_eq!(requirement.evaluation.as_deref(), Some("eval"));

    // Every slot passed: the requirement is met and the candidate promoted.
    run_text(
        root,
        &text,
        &root.join("runs/met"),
        &Fakes::new(&["train/001-hello"], 4),
    );
    let record = release(&root.join("runs/met"));
    assert_eq!(record["promoted"], "lora", "{record:#}");
    assert_eq!(record["candidates"][0]["requirements"][0]["state"], "met");
}

#[test]
fn a_candidate_past_its_capabilitys_retention_limit_is_not_promoted() {
    let dir = project();
    let root = dir.path();
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}retention: {{ collections: [collections/kept.yaml], max_drop: 0.1 }}\n"
        ),
    );
    // A mandatory limit no evaluation measures is refused before the run.
    let unmeasured = recipe(
        root,
        "with: { promote: true, requires: [target], capability: greeting }",
    );
    let Err(refused) = resolve(root, &unmeasured, connections()) else {
        panic!("a retention limit without a retention evaluation is refused");
    };
    let refused = refused.to_string();
    assert!(refused.contains("retention.max_drop"), "{refused}");

    // The release's own retention gate is lenient here (a margin of 0.5),
    // so the capability's limit alone decides.
    let text = recipe(
        root,
        "with: { promote: true, requires: [target, retention], retention_margin: 0.5, capability: greeting }",
    )
    .replace(
        "  - id: release\n",
        "  - { id: kept-tasks, uses: tasks.pin, inputs: { collection: $inputs.tasks }, with: { split: retention } }\n\
         \x20 - id: eval-kept\n    uses: evaluation\n    inputs: { candidate: $stages.lora.model, tasks: $stages.kept-tasks.tasks }\n    \
         with: { plan: eval/held.yaml, agent: sven, baseline: student, purpose: retention }\n  - id: release\n",
    )
    .replace(
        "inputs: { evaluations: [$stages.eval.evaluation] }",
        "inputs: { evaluations: [$stages.eval.evaluation, $stages.eval-kept.evaluation] }",
    );
    let fakes = failing_slots("retention/001-keep", 2);
    fakes
        .backend
        .script("retention/001-keep", &[Outcome::Pass; 8]);
    run_text(root, &text, &root.join("runs/forgot"), &fakes);
    let record = release(&root.join("runs/forgot"));
    assert_eq!(record["promoted"], Value::Null, "{record:#}");
    let candidate = record["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["purpose"] == "retention")
        .unwrap();
    assert_eq!(candidate["gates"]["retention"], "retained", "{candidate:#}");
    let retention = candidate["requirements"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["requirement"] == "retention.max_drop")
        .unwrap();
    assert_eq!(retention["state"], "failed", "{retention:#}");
    assert_eq!(retention["measured"], 0.25);
    assert_eq!(retention["next"], "retain");
}

/// A promotion narrowed to retention is held to the capability's retention
/// limit and not to its acceptance criteria, which measure an improvement it
/// does not require; the retention limit is judged whatever it requires.
#[test]
fn a_promotion_narrowed_to_retention_is_held_to_the_retention_limit_alone() {
    let dir = project();
    let root = dir.path();
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}retention: {{ collections: [collections/kept.yaml], max_drop: 0.1 }}\n"
        ),
    );
    let text = recipe(
        root,
        "with: { promote: true, requires: [retention], retention_margin: 0.5, capability: greeting }",
    )
    .replace(
        "  - id: release\n",
        "  - { id: kept-tasks, uses: tasks.pin, inputs: { collection: $inputs.tasks }, with: { split: retention } }\n\
         \x20 - id: eval-kept\n    uses: evaluation\n    inputs: { candidate: $stages.lora.model, tasks: $stages.kept-tasks.tasks }\n    \
         with: { plan: eval/held.yaml, agent: sven, baseline: student, purpose: retention }\n  - id: release\n",
    )
    .replace(
        "inputs: { evaluations: [$stages.eval.evaluation] }",
        "inputs: { evaluations: [$stages.eval-kept.evaluation] }",
    );
    // The base and the candidate both keep every retention task.
    let fakes = Fakes::new(&["train/001-hello"], 4);
    fakes
        .backend
        .script("retention/001-keep", &[Outcome::Pass; 8]);
    run_text(root, &text, &root.join("runs/kept"), &fakes);
    let record = release(&root.join("runs/kept"));
    assert_eq!(record["promoted"], "lora", "{record:#}");
    let judged: Vec<&str> = record["candidates"][0]["requirements"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["requirement"].as_str())
        .collect();
    assert_eq!(judged, ["retention.max_drop"], "{record:#}");

    // Past the limit, it is not promoted.
    let fakes = failing_slots("retention/001-keep", 2);
    fakes
        .backend
        .script("retention/001-keep", &[Outcome::Pass; 8]);
    run_text(root, &text, &root.join("runs/forgot"), &fakes);
    let record = release(&root.join("runs/forgot"));
    assert_eq!(record["promoted"], Value::Null, "{record:#}");
    assert_eq!(
        record["candidates"][0]["requirements"][0]["state"], "failed",
        "{record:#}"
    );
}
