// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or tenant isolation for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: the terms a `dataset.sessions` product carries. A session's usage
//! record or the stage's `usage_policy` states them, a session with neither is
//! unknown, a dataset takes the most restrictive of its sessions, and a
//! `model.train` stage refuses a dataset whose terms do not allow training.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};

use super::sessions_dataset::{attempt, jsonl, person, recipe, repo, run, say, session};
use crate::fakes::FakeTrainer;

fn product_terms(dir: &tempfile::TempDir) -> Value {
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    product["terms"].clone()
}

/// A recipe that trains on the train side.
fn training_recipe(usage_policy: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: sessions-trained
inputs:
  sessions: {{ kind: files, path: sessions }}
models:
  student: \"brain:org/student\"
stages:
  - id: train
    uses: dataset.sessions
    inputs: {{ sessions: $inputs.sessions }}
    # seed: no project share is set, so the hash decides no side.
    with: {{ target: student, side: train, seed: 1, exam_from: \"2026-12-01T00:00:00Z\"{usage_policy} }}
  - id: tuned
    uses: model.train
    inputs: {{ dataset: $stages.train.dataset }}
    with: {{ base: student, method: lora, params: {{ steps: 2, rank: 4 }}, seed: 1 }}
"
    )
}

#[test]
fn a_dataset_of_sessions_with_no_stated_terms_is_unknown_and_names_its_sessions() {
    let repo = repo();
    let dir = run(&repo, &recipe(""));
    assert_eq!(product_terms(&dir)["training"], "unknown");
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        product["sources"].as_array().unwrap().len(),
        1,
        "one session of this side, named by the digest of its file"
    );

    let own = run(&repo, &recipe(", usage_policy: redistributable"));
    assert_eq!(product_terms(&own)["training"], "allowed");
}

#[test]
fn mixed_sessions_take_the_most_restrictive_terms_and_a_record_is_never_widened() {
    let repo = repo();
    let mut denied: Value = serde_json::from_str(&session(
        "d",
        "2026-11-03T10:00:00Z",
        vec![person(1, "Reconcile the ledger"), say(2, "Done.")],
    ))
    .unwrap();
    denied["extra"]["sven"]["usage_record"] = json!({"training": false});
    repo.write("sessions/d.json", &denied.to_string());
    let dir = run(&repo, &recipe(", usage_policy: redistributable"));
    let terms = product_terms(&dir);
    assert_eq!(terms["training"], "forbidden", "{terms}");

    let mut allowed = denied.clone();
    allowed["session_id"] = json!("e");
    allowed["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": "g-1"});
    repo.write("sessions/d.json", &allowed.to_string());
    let both = run(&repo, &recipe(", usage_policy: research_only"));
    let terms = product_terms(&both);
    assert_eq!(terms["training"], "allowed");
    assert_eq!(terms["commercial_use"], "forbidden");
    assert_eq!(terms["consent"]["scope"], "tenant_only", "{terms}");
}

#[test]
fn training_on_sessions_needs_their_terms_to_allow_it() {
    let repo = repo();
    let trainer = FakeTrainer::default();
    let (_, refused) = attempt(&repo, &training_recipe(""), Some(&trainer));
    let why = refused.unwrap_err();
    assert!(
        why.contains("cannot be trained on") && why.contains("--usage-policy"),
        "{why}"
    );
    assert!(
        trainer.trained.lock().unwrap().is_empty(),
        "nothing was trained"
    );

    let (_, trained) = attempt(
        &repo,
        &training_recipe(", usage_policy: redistributable"),
        Some(&trainer),
    );
    trained.unwrap();
    assert_eq!(trainer.trained.lock().unwrap().len(), 1);
}

#[test]
fn withdrawn_grants_and_files_are_left_out_and_counted() {
    let repo = repo();
    let mut customer: Value = serde_json::from_str(&session(
        "d",
        "2026-11-03T10:00:00Z",
        vec![person(1, "Reconcile the ledger"), say(2, "Done.")],
    ))
    .unwrap();
    customer["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": "g-1"});
    repo.write("sessions/d.json", &customer.to_string());
    let with = |extra: &str| recipe(&format!(", usage_policy: redistributable{extra}"));

    let kept = run(&repo, &with(""));
    assert_eq!(jsonl(&kept.path().join("train/train.jsonl")).len(), 3);

    let out = run(&repo, &with(", withdrawn_grants: [g-1]"));
    assert_eq!(jsonl(&out.path().join("train/train.jsonl")).len(), 2);
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(out.path().join("train/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["exclusions"]["withdrawn"], 1);
    assert_eq!(product["sources"].as_array().unwrap().len(), 1, "{product}");
}
