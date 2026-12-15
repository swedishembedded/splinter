// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the recipe a capability's evaluation generates.

use super::*;
use crate::capability::CapabilityFile;

// seed: a recipe states every seed it uses; nothing here draws from it.
const RECIPE: &str = "schema: splinter.recipe/v2
name: sums
models:
  student: brain:local/toy
stages:
- id: dataset
  uses: dataset.import
  inputs: { records: $inputs.records }
  with: { target: student }
- id: trained
  uses: model.train
  inputs: { dataset: $stages.dataset.dataset }
  with: { base: student, method: lora, seed: 5 }
";

fn capability(extra: &str) -> Capability {
    let text = format!(
        "schema: splinter.capability/v1\ndescription: Add.\nevaluations: [collections/held.yaml]\n\
         acceptance: {{ min_pass_rate: 0.8 }}\n\
         retention: {{ collections: [collections/kept.yaml], max_drop: 0.1 }}\n{extra}"
    );
    let file: CapabilityFile = serde_yaml::from_str(&text).unwrap();
    Capability {
        name: "sums".into(),
        path: "capabilities/sums.yaml".into(),
        file,
    }
}

fn settings() -> EvaluationSettings {
    EvaluationSettings {
        agent: "sven".into(),
        environment: "environments/eval.yaml".into(),
        attempts: 2,
        // seed: the plans' seed, stated; nothing draws from it here.
        seed: 7,
        budget: Some(RunBudget {
            completion_tokens: 4096,
            turns: 4,
        }),
    }
}

fn request<'a>(capability: &'a Capability, promote: Option<Vec<Purpose>>) -> EvaluationRequest<'a> {
    EvaluationRequest {
        capability,
        recipe: RECIPE,
        candidate: "trained",
        settings: settings(),
        final_collection: false,
        promote,
    }
}

fn stages(recipe: &str) -> Vec<Value> {
    let doc: Value = serde_yaml::from_str(recipe).unwrap();
    doc["stages"].as_sequence().unwrap().clone()
}

fn stage<'a>(stages: &'a [Value], id: &str) -> &'a Value {
    stages
        .iter()
        .find(|s| s["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("no stage {id}"))
}

#[test]
fn each_kind_of_collection_is_evaluated_once_against_the_base_under_a_plan_of_its_own() {
    let held_twice = capability(
        "collections:\n  baseline: [collections/held.yaml, collections/base.yaml]\n  \
         transfer: [collections/other.yaml]\n  negative-control: [collections/unrelated.yaml]\n  \
         efficiency: [collections/cost.yaml]\n",
    );
    let generated = generate(&request(&held_twice, None)).unwrap();
    assert_eq!(generated.baseline, "student");
    let added: Vec<(&str, &str, Purpose, bool)> = generated
        .evaluations
        .iter()
        .map(|e| (e.stage.as_str(), e.collection.as_str(), e.purpose, e.gates))
        .collect();
    assert_eq!(
        added,
        [
            ("held-out", "collections/held.yaml", Purpose::Target, true),
            (
                "transfer",
                "collections/other.yaml",
                Purpose::Transfer,
                true
            ),
            (
                "retention",
                "collections/kept.yaml",
                Purpose::Retention,
                true
            ),
            (
                "negative-control",
                "collections/unrelated.yaml",
                Purpose::Retention,
                true
            ),
            (
                "efficiency",
                "collections/cost.yaml",
                Purpose::Target,
                false
            ),
            ("baseline", "collections/base.yaml", Purpose::Target, false),
        ],
        "the held-out collection named as a baseline too is evaluated once"
    );
    assert_eq!(generated.promotion, None);
    let added_stages = stages(&generated.recipe);
    assert_eq!(
        added_stages.len(),
        2 + added.len(),
        "the run's own stages stay"
    );
    let held = stage(&added_stages, "held-out");
    assert_eq!(held["uses"], Value::from("evaluation"));
    assert_eq!(
        held["inputs"]["candidate"],
        Value::from("$stages.trained.model")
    );
    assert_eq!(held["with"]["baseline"], Value::from("student"));
    assert_eq!(held["with"]["agent"], Value::from("sven"));
    assert_eq!(held["with"]["purpose"], Value::from("target"));
    assert_eq!(held["with"]["budget"]["turns"], Value::from(4));
    // Each plan names its collection, the environment, the attempts and the seed, and is named by its content.
    let plan_path = held["with"]["plan"].as_str().unwrap();
    let plan = generated
        .plans
        .iter()
        .find(|p| p.path == plan_path)
        .unwrap();
    assert!(
        plan_path.starts_with("evaluations/sums/held-out-"),
        "{plan_path}"
    );
    let parsed = crate::eval_plan::EvalPlan::parse(&plan.text).unwrap();
    assert_eq!(parsed.collection.as_deref(), Some("collections/held.yaml"));
    assert_eq!(
        parsed.environment.as_deref(),
        Some("environments/eval.yaml")
    );
    assert_eq!((parsed.attempts, parsed.seed, parsed.split), (2, 7, None));
    assert_eq!(generated.plans.len(), added.len());
    let again = generate(&request(&held_twice, None)).unwrap();
    assert_eq!(
        again, generated,
        "the same request generates the same recipe and plans"
    );
}

#[test]
fn a_promotion_requires_the_purposes_evaluated_and_is_held_to_the_capability() {
    let with_transfer = capability("collections:\n  transfer: [collections/other.yaml]\n  efficiency: [collections/cost.yaml]\n");
    let generated = generate(&request(&with_transfer, Some(Vec::new()))).unwrap();
    assert_eq!(generated.promotion.as_deref(), Some(PROMOTION_STAGE));
    let promoted = stages(&generated.recipe);
    let release = stage(&promoted, PROMOTION_STAGE);
    assert_eq!(release["uses"], Value::from("promotion"));
    assert_eq!(release["with"]["capability"], Value::from("sums"));
    assert_eq!(release["with"]["promote"], Value::from(true));
    let requires: Vec<&str> = release["with"]["requires"]
        .as_sequence()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(requires, ["target", "transfer", "retention"]);
    let read: Vec<&str> = release["inputs"]["evaluations"]
        .as_sequence()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(
        read,
        [
            "$stages.held-out.evaluation",
            "$stages.transfer.evaluation",
            "$stages.retention.evaluation"
        ],
        "what is measured only does not decide"
    );

    // Without transfer tasks, transfer is not required; narrowed, the stage says so by its id.
    let plain = capability("");
    let narrowed = generate(&request(&plain, Some(vec![Purpose::Retention]))).unwrap();
    assert_eq!(narrowed.promotion.as_deref(), Some("release-retention"));
    let narrowed_stages = stages(&narrowed.recipe);
    let release = stage(&narrowed_stages, "release-retention");
    assert_eq!(
        release["inputs"]["evaluations"],
        serde_yaml::from_str::<Value>("[$stages.retention.evaluation]").unwrap(),
        "a narrowed promotion reads what it requires"
    );
    assert_eq!(
        release["with"]["requires"],
        serde_yaml::from_str::<Value>("[retention]").unwrap()
    );
    let Err(refused) = generate(&request(&plain, Some(vec![Purpose::Transfer]))) else {
        panic!("a promotion requiring what nothing measures is refused");
    };
    assert!(refused.contains("transfer"), "{refused}");
}

#[test]
fn evaluating_a_run_that_already_holds_the_evaluations_adds_only_what_differs() {
    let plain = capability("");
    let first = generate(&request(&plain, Some(Vec::new()))).unwrap();
    let narrowed = generate(&EvaluationRequest {
        recipe: &first.recipe,
        ..request(&plain, Some(vec![Purpose::Retention]))
    })
    .unwrap();
    let ids: Vec<String> = stages(&narrowed.recipe)
        .iter()
        .filter_map(|s| s["id"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(
        ids,
        [
            "dataset",
            "trained",
            "held-out",
            "retention",
            "release",
            "release-retention"
        ],
        "the evaluations it holds are reused, not repeated"
    );
    // Another seed is another evaluation, beside the first.
    // seed: a seed other than the first's, which is what is tested.
    let reseeded = generate(&EvaluationRequest {
        recipe: &first.recipe,
        settings: EvaluationSettings {
            seed: 8,
            ..settings()
        },
        ..request(&plain, None)
    })
    .unwrap();
    let added: Vec<&str> = reseeded
        .evaluations
        .iter()
        .map(|e| e.stage.as_str())
        .collect();
    assert_eq!(added, ["held-out-2", "retention-2"]);
}

#[test]
fn the_final_collection_is_examined_through_its_protected_plan_only_when_asked() {
    let sealed =
        capability("final: { collection: collections/final.yaml, plan: eval/final.yaml }\n");
    let plain = generate(&request(&sealed, None)).unwrap();
    assert!(plain
        .evaluations
        .iter()
        .all(|e| e.kind != EvaluationKind::Final));
    let examined = generate(&EvaluationRequest {
        final_collection: true,
        ..request(&sealed, Some(Vec::new()))
    })
    .unwrap();
    let last = examined
        .evaluations
        .iter()
        .find(|e| e.kind == EvaluationKind::Final)
        .unwrap();
    assert_eq!(
        (last.stage.as_str(), last.plan.as_str(), last.gates),
        ("final", "eval/final.yaml", true)
    );
    assert!(
        examined.plans.iter().all(|p| p.path != "eval/final.yaml"),
        "its plan is the capability's own"
    );
    let Err(refused) = generate(&EvaluationRequest {
        final_collection: true,
        ..request(&capability(""), None)
    }) else {
        panic!("a final examination without a final collection is refused");
    };
    assert!(refused.contains("final"), "{refused}");
}

#[test]
fn a_candidate_is_a_training_stage_from_a_base_role() {
    let plain = capability("");
    for (candidate, why) in [
        ("nothing", "no stage nothing"),
        ("dataset", "not a model.train stage"),
    ] {
        let Err(refused) = generate(&EvaluationRequest {
            candidate,
            ..request(&plain, None)
        }) else {
            panic!("{candidate} is no candidate");
        };
        assert!(refused.contains(why), "{refused}");
    }
}
