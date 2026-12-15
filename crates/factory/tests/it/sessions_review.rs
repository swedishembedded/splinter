// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from how customers
// judged an agent's work, for its clients. If your team needs expertise in
// turning verification results and review feedback into training signal,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a `dataset.sessions` stage reads what a host kept beside an
//! execution's `trajectory.json` as observed intake does. The summary and
//! review files are never read as sessions; the action a customer corrected
//! is not trained on; a review that cannot be read leaves its session out,
//! named.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};

use super::sessions_dataset::{jsonl, person, recipe, repo, run, say, session};

fn execution(repo: &crate::repo::Repo, dir: &str, feedback: &Value) {
    let mut trajectory: Value = serde_json::from_str(&session(
        "run-1",
        "2026-11-04T10:00:00Z",
        vec![
            person(1, "Total the March invoices"),
            say(2, "Reading the invoices of March."),
            say(3, "The total is 410."),
        ],
    ))
    .unwrap();
    trajectory["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": "g-7"});
    repo.write(&format!("{dir}/trajectory.json"), &trajectory.to_string());
    repo.write(
        &format!("{dir}/summary.json"),
        &json!({"plan_digest": "ab12", "steps": 3, "records": [],
                "gates": [{"gate": "totals", "task": "sum", "passed": true, "kind": "passed",
                           "exit_code": 0, "evaluations": 1}]})
        .to_string(),
    );
    repo.write(&format!("{dir}/feedback.json"), &feedback.to_string());
    repo.write(&format!("{dir}/trace.jsonl"), "{}\n");
}

fn supervised_texts(dir: &tempfile::TempDir) -> String {
    jsonl(&dir.path().join("train/train.jsonl"))
        .iter()
        .map(|line| {
            line["messages"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|m| m["train"] == true)
                .map(|m| m["content"].to_string())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn excluded(dir: &tempfile::TempDir) -> Vec<Value> {
    jsonl(&dir.path().join("train/excluded.jsonl"))
}

#[test]
fn a_corrected_action_is_not_trained_on_and_review_files_are_no_sessions() {
    let repo = repo();
    execution(
        &repo,
        "sessions/uploads/run-1",
        &json!({"decision": "rejected", "by": "person", "reason": "gross, not net",
                "corrections": [{"step": 3, "correction": "Sum the net amounts: 380."}]}),
    );
    let out = run(&repo, &recipe(", usage_policy: redistributable"));
    let supervised = supervised_texts(&out);
    assert!(
        supervised.contains("Reading the invoices of March."),
        "{supervised}"
    );
    assert!(
        !supervised.contains("The total is 410."),
        "the corrected action is not trained on: {supervised}"
    );
    let named: Vec<String> = excluded(&out)
        .iter()
        .map(|e| e["task"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert!(
        !named
            .iter()
            .any(|t| t.ends_with("summary.json") || t.ends_with("feedback.json")),
        "review files are never read as sessions: {named:?}"
    );
}

#[test]
fn a_review_that_cannot_be_read_leaves_its_session_out() {
    let repo = repo();
    execution(
        &repo,
        "sessions/uploads/run-1",
        &json!({"decision": "maybe", "by": "person"}),
    );
    let out = run(&repo, &recipe(", usage_policy: redistributable"));
    assert!(!supervised_texts(&out).contains("Reading the invoices of March."));
    let reasons: Vec<(String, String)> = excluded(&out)
        .iter()
        .map(|e| {
            (
                e["task"].as_str().unwrap_or_default().to_owned(),
                e["reason"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    assert!(
        reasons.iter().any(
            |(task, reason)| task.ends_with("trajectory.json") && reason == "review_unreadable"
        ),
        "{reasons:?}"
    );
}
