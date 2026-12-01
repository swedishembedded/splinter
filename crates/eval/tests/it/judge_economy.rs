// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verification that spends a judge model only
// where code cannot decide, for its clients. If your team needs expertise in
// the cost of grading model output at scale, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a judge is asked only about what stronger verifiers did not decide.
//! Every verdict code reaches is final in the store's decision, so a judge's
//! opinion on it is a model call spent for nothing.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::common::{experience, reference, task};
use serde_json::json;
use splinter_core::annotation::{Outcome, Producer, Strength};
use splinter_core::experience::{Environment, Experience, Task};
use splinter_eval::verifiers::formal::ExactMatchVerifier;
use splinter_eval::verifiers::normalise::Normalisation;
use splinter_eval::verifiers::{Finding, Strongest, Verifier, VerifyError};

/// A judge that says what it is told and counts the times it was asked.
struct CountingJudge {
    asked: Arc<AtomicUsize>,
}

impl Verifier for CountingJudge {
    fn producer(&self) -> Producer {
        Producer {
            name: "test/judge".into(),
            version: "1".into(),
        }
    }

    fn strength(&self) -> Strength {
        Strength::Judged
    }

    fn verify(&self, _task: &Task, _exp: &Experience) -> Result<Finding, VerifyError> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        Ok(Finding {
            outcome: Outcome::Pass,
            evidence: json!({}),
        })
    }
}

/// An exact-match verifier that cannot decide when the task has no reference.
fn exact() -> Box<dyn Verifier> {
    Box::new(ExactMatchVerifier::new(
        Producer {
            name: "test/exact".into(),
            version: "1".into(),
        },
        Normalisation::LENIENT,
    ))
}

fn recall(references: &[&str]) -> Task {
    task(
        "recall",
        Environment::closed_book(),
        references.iter().map(|r| reference(r)).collect(),
    )
}

#[test]
fn an_attempt_code_decided_makes_no_judge_call_and_one_it_did_not_makes_one() {
    let asked = Arc::new(AtomicUsize::new(0));
    let judge = || -> Box<dyn Verifier> {
        Box::new(CountingJudge {
            asked: Arc::clone(&asked),
        })
    };
    // The judge is given first: what runs first is not what decides.
    let verifiers = Strongest::new(vec![judge(), exact()]);

    let decided = recall(&["Paris"]);
    for answer in ["Paris", "Lyon"] {
        let report = verifiers
            .run(&decided, &experience(&decided, Some(answer), "s"))
            .unwrap();
        assert_eq!(report.annotations.len(), 1, "{answer}: only code's verdict");
    }
    assert_eq!(
        asked.load(Ordering::SeqCst),
        0,
        "code decided both attempts"
    );

    // No reference: code abstains, so the judge is the one left to decide.
    let undecided = recall(&[]);
    let report = verifiers
        .run(&undecided, &experience(&undecided, Some("Paris"), "s"))
        .unwrap();
    assert_eq!(report.annotations.len(), 2, "the abstention and the judge");
    assert_eq!(asked.load(Ordering::SeqCst), 1);
}
