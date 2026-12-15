// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from how customers
// judged an agent's work, for its clients. If your team needs expertise in
// turning verification results and review feedback into training signal,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: an execution directory a host uploaded (`trajectory.json` beside
//! the run's `summary.json`, the customer's `feedback.json` and its trace and
//! audit log) is taken in with what the host recorded: the gates' verdict
//! and the customer's verdict as two producers on the execution's last
//! experience, each correction as a label on the step it names, the review
//! files never read as sessions, and a review that cannot be read refusing
//! its session.

#![allow(clippy::unwrap_used)]

use std::fs;

use crate::observed_intake::{customer, intake, write};

use serde_json::json;
use splinter_core::annotation::{AnnotationBody, Label, Outcome};
use splinter_core::host_review::{ACCEPTANCE_PRODUCER, CORRECTION_PRODUCER, VERIFICATION_PRODUCER};
use splinter_pipelines::observed::ingest_observed_sessions;

fn context(test: &str) -> (crate::common::Scratch, splinter_orchestrator::Context) {
    let scratch = crate::common::Scratch::new(test);
    let ctx = splinter_orchestrator::Context::new(crate::common::config(&scratch), false)
        .unwrap()
        .with_clock(Box::new(splinter_core::clock::FixedClock::new(
            "2026-12-15T09:00:00.000Z",
        )));
    (scratch, ctx)
}

#[test]
fn a_hosts_verification_and_review_annotate_the_execution_and_its_corrected_step() {
    let (scratch, ctx) = context("host-review");
    let run = scratch.0.join("uploads/run-1");
    let mut session = customer("run-1", "terms-2026-12", "Total the March invoices");
    session["steps"][1] = json!({"step_id": 2, "source": "agent", "message": "The total is 410."});
    write(&run, "trajectory.json", &session);
    write(
        &run,
        "summary.json",
        &json!({"plan_digest": "ab12", "steps": 2, "records": [],
                "gates": [{"gate": "totals", "task": "sum", "passed": true, "kind": "passed",
                           "exit_code": 0, "evaluations": 1}]}),
    );
    write(
        &run,
        "feedback.json",
        &json!({"decision": "rejected", "by": "person", "reason": "gross, not net",
                "corrections": [{"step": 2, "correction": "Sum the net amounts: 380."}]}),
    );
    fs::write(run.join("trace.jsonl"), "{}\n").unwrap();
    fs::write(run.join("audit.jsonl"), "{}\n").unwrap();

    let report =
        ingest_observed_sessions(&ctx, &[scratch.0.join("uploads")], &intake(None)).unwrap();
    assert!(
        report.refused.is_empty(),
        "review files are no sessions: {:?}",
        report.refused
    );
    assert_eq!((report.sessions, report.reviewed), (1, 1));
    assert_eq!(report.unplaced_corrections, 0);

    let store = ctx.experiences();
    let set = report.sides["train"].set.clone();
    let members = store.get_set(&set).unwrap().members;
    let notes = store.annotations(&members[0]).unwrap().annotations;
    let verdict = |producer: &str| {
        notes
            .iter()
            .find(|n| n.producer.name == producer)
            .map(|n| match &n.body {
                AnnotationBody::Verdict {
                    outcome, evidence, ..
                } => (*outcome, evidence.clone()),
                other => panic!("{producer} wrote {other:?}"),
            })
            .unwrap_or_else(|| panic!("no verdict by {producer}"))
    };
    let (verified, evidence) = verdict(VERIFICATION_PRODUCER);
    assert_eq!(verified, Outcome::Pass, "the gates passed");
    assert!(evidence["records"]["trace.jsonl"].is_string(), "{evidence}");
    let (accepted, evidence) = verdict(ACCEPTANCE_PRODUCER);
    assert_eq!(accepted, Outcome::Fail, "the customer rejected it");
    assert_eq!(evidence["reason"], "gross, not net");
    let corrected = notes
        .iter()
        .find(|n| n.producer.name == CORRECTION_PRODUCER)
        .expect("the correction labels its step");
    assert!(matches!(
        &corrected.body,
        AnnotationBody::StepLabel { step: 2, label: Label::Bad, evidence }
            if evidence["correction"] == "Sum the net amounts: 380."
    ));
}

#[test]
fn a_review_that_cannot_be_read_refuses_its_session() {
    let (scratch, ctx) = context("host-review-bad");
    let run = scratch.0.join("run-2");
    write(
        &run,
        "trajectory.json",
        &customer("run-2", "t", "Archive the invoices"),
    );
    write(
        &run,
        "feedback.json",
        &json!({"decision": "maybe", "by": "person"}),
    );
    let report = ingest_observed_sessions(&ctx, std::slice::from_ref(&run), &intake(None)).unwrap();
    assert_eq!(report.sessions, 0);
    assert_eq!(report.refused.len(), 1);
    assert!(
        report.refused[0].reason.contains("feedback.json"),
        "{:?}",
        report.refused
    );
}
