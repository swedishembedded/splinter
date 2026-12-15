// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements candidate evaluations and release decisions
// generated from what a capability states, with no pipeline written by hand,
// for its clients. If your team needs expertise in evaluating and releasing
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a candidate evaluated on its capability's collections and promoted
//! by its requirements with no recipe written by hand. The generated recipe
//! forks the candidate's run, so nothing it trained is trained again; each
//! collection is measured against the base under its generated plan, the
//! release judges every requirement of the capability, and the capability's
//! status labels each evaluation with its kind of collection.

use serde_json::Value;
use splinter_factory::capability::evaluate::{
    generate, write_plans, EvaluationRequest, EvaluationSettings,
};
use splinter_factory::capability::{self, RequirementState};
use splinter_factory::capability_status;
use splinter_factory::ops::Purpose;
use splinter_factory::run::fork_from;

use crate::capabilities::{project, write, CAPABILITY};
use crate::fakes::Outcome;
use crate::template_runs::{run_text, Fakes};

#[test]
fn a_candidate_is_evaluated_and_promoted_by_its_capability_without_a_recipe_written_by_hand() {
    let dir = project();
    let root = dir.path();
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}retention: {{ collections: [collections/kept.yaml], max_drop: 0.1 }}\n"
        ),
    );
    // The candidate's run: the template's recipe up to its training.
    let template = std::fs::read_to_string(root.join("recipes/agent-sft.yaml")).unwrap();
    let trained = &template[..template.find("  - id: eval\n").unwrap()];
    let fakes = Fakes::new(&["train/001-hello"], 4);
    run_text(root, trained, &root.join("runs/trained"), &fakes);

    let greeting = capability::load(root, "greeting").unwrap();
    let generated = generate(&EvaluationRequest {
        capability: &greeting,
        recipe: trained,
        candidate: "lora",
        settings: EvaluationSettings {
            agent: "sven".into(),
            environment: "environments/default.yaml".into(),
            // Five pairs that all favour the candidate decide at alpha 0.05.
            attempts: 8,
            // seed: the plans' seed; the scripted worker draws nothing from it.
            seed: 9,
            budget: None,
        },
        final_collection: false,
        promote: Some(Vec::new()),
    })
    .unwrap();
    write_plans(root, &generated.plans).unwrap();
    write_plans(root, &generated.plans).expect("writing the same plans again is a no-op");
    fork_from(&[&root.join("runs/trained")], &root.join("runs/evaluated")).unwrap();
    let evaluating = Fakes::new(&[], 0);
    evaluating
        .backend
        .script("retention/001-keep", &[Outcome::Pass; 8]);
    run_text(
        root,
        &generated.recipe,
        &root.join("runs/evaluated"),
        &evaluating,
    );
    assert!(
        evaluating.trainer.trained.lock().unwrap().is_empty(),
        "the candidate is the run's own: nothing is trained again"
    );

    let record: Value = serde_json::from_slice(
        &std::fs::read(root.join("runs/evaluated/release/release.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(record["promoted"], "lora", "{record:#}");
    let candidate = &record["candidates"][0];
    assert_eq!(candidate["capability"], "greeting");
    let judged: Vec<(&str, &str)> = candidate["requirements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["requirement"].as_str().unwrap(),
                r["state"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        judged,
        [
            ("acceptance.min_pass_rate", "met"),
            ("retention.max_drop", "met")
        ]
    );
    let purposes: Vec<(&str, Purpose)> = generated
        .evaluations
        .iter()
        .map(|e| (e.stage.as_str(), e.purpose))
        .collect();
    assert_eq!(
        purposes,
        [
            ("held-out", Purpose::Target),
            ("retention", Purpose::Retention)
        ]
    );

    // The capability's status reads each evaluation by its kind of collection.
    let mut runs = vec![root.join("runs/trained"), root.join("runs/evaluated")];
    runs.sort();
    // seed: the bootstrap intervals' seed; the labels read none.
    let status = capability_status::status(root, &greeting, &runs, "test-host", 3);
    let candidate = status
        .candidates
        .iter()
        .find(|c| c.run.ends_with("runs/evaluated"))
        .unwrap_or_else(|| panic!("the evaluated candidate is listed: {status:#?}"));
    let labels: Vec<&str> = candidate.evaluations.iter().map(|e| e.purpose).collect();
    assert_eq!(labels, ["evaluation", "retention"], "{candidate:#?}");
    assert!(candidate
        .requirements
        .iter()
        .all(|r| r.state == RequirementState::Met));
}
