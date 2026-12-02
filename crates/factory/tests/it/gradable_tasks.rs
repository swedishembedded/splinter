// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations that decide, before anything is
// asked, which questions a grader can settle, for its clients. If your team
// needs expertise in exams whose grading is measured before it is trusted,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What an exam keeps of an existing collection of tasks: a task whose
//! reference its kind's code verifier cannot grade, and one whose kind is
//! graded by a verifier that needs a run's own inputs, could only abstain or
//! be refused at answer time, so `task.gradable` leaves them out from the
//! task and its kind alone and reports them.

use std::collections::BTreeMap;

use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::experience::{Environment, Privileged, PrivilegedKind, Span, Task};
use splinter_knowledge::tasks::Catalogue;

use splinter_factory::execute::{Call, Execute, ModelRuntime};
use splinter_factory::task_ops::Gradable;

use crate::repo::Repo;

/// Writes `task` of `kind` with `reference` as item `id` of the collection.
fn write_task(repo: &Repo, id: &str, kind: &str, reference: &str) {
    let text = "the source text";
    let span = Span::new(Digest::of(text.as_bytes()), 0, text.len() as u64).unwrap();
    let task = Task::new(
        kind,
        vec![span.clone()],
        Environment::closed_book(),
        format!("A question of kind {kind}, number {id}."),
        vec![Privileged {
            kind: PrivilegedKind::Reference,
            content: reference.into(),
            span: Some(span),
        }],
    )
    .unwrap();
    let kind = Catalogue::builtin().get(kind).unwrap().clone();
    repo.write(
        &format!("tasks/{id}/task.json"),
        &serde_json::to_string(&task).unwrap(),
    );
    repo.write(
        &format!("tasks/{id}/kind.json"),
        &serde_json::to_string(&kind).unwrap(),
    );
}

/// The collection of `tasks` (id, kind, reference), run through
/// `task.gradable`: the ids it kept, its report and its index.
fn gradable(tasks: &[(&str, &str, &str)]) -> (Vec<String>, String, serde_json::Value) {
    let repo = Repo::new();
    let mut ids: Vec<&str> = tasks.iter().map(|(id, ..)| *id).collect();
    ids.sort_unstable();
    for (id, kind, reference) in tasks {
        write_task(&repo, id, kind, reference);
    }
    let items: Vec<_> = ids
        .iter()
        .map(|id| json!({ "id": id, "path": id }))
        .collect();
    repo.write(
        "tasks/items.json",
        &json!({ "schema": "splinter.items/1", "items": items, "rejected": [] }).to_string(),
    );
    let out = tempfile::tempdir().unwrap();
    let call = Call {
        inputs: BTreeMap::from([("tasks".to_owned(), vec![repo.root.join("tasks")])]),
        item: None,
        params: &json!({}),
        files: &BTreeMap::new(),
        models: &BTreeMap::new(),
        runtime: &ModelRuntime::default(),
        variables: None,
        trainer: None,
        out: out.path().to_path_buf(),
        cancelled: &|| false,
    };
    Gradable.execute(&call).unwrap();
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.path().join("items.json")).unwrap())
            .unwrap();
    let kept = index["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["id"].as_str().unwrap().to_owned())
        .collect();
    let report = std::fs::read_to_string(out.path().join("report.md")).unwrap();
    (kept, report, index)
}

#[test]
fn a_task_whose_reference_its_code_verifier_cannot_grade_is_left_out_and_reported() {
    let (kept, report, index) = gradable(&[
        ("a-sum", "arithmetic", "12"),
        ("a-unit", "arithmetic", "11 galleries"),
        ("a-time", "arithmetic", "10:45"),
        ("a-list", "format", "3"),
        ("a-word", "format", "three"),
    ]);
    assert_eq!(kept, ["a-list", "a-sum"], "{index:#}");
    assert!(
        report.contains("kept 2 of 5") && report.contains("not a number"),
        "{report}"
    );
    assert!(report.contains("not a line count"), "{report}");
    let reasons: Vec<&str> = index["rejected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["reason"].as_str().unwrap())
        .collect();
    assert_eq!(reasons.len(), 3, "{reasons:?}");
    assert!(
        reasons.iter().all(|r| r.contains("ungradable")),
        "{reasons:?}"
    );
}

#[test]
fn a_kind_graded_by_a_verifier_that_needs_a_run_is_left_out_with_the_reason() {
    let (kept, report, index) = gradable(&[
        ("a-fact", "recall", "6 bar"),
        ("a-class", "classify", "valve"),
    ]);
    assert_eq!(kept, ["a-fact"], "{index:#}");
    assert!(
        report.contains("kept 1 of 2") && report.contains("Consistency"),
        "{report}"
    );
}
