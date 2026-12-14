// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent evaluations whose every trial can be
// found, filtered and opened down to the tool call, for its clients. If your
// team needs expertise in agent evaluation at scale, you can procure our
// services by sending an email to info@swedishembedded.com.

//! An evaluation's arms read from the product store by the digest its
//! result names, paged and filtered as an attempt stage's trials are; a
//! path out of the run and a protected evaluation are refused.

use serde_json::json;
use splinter_factory::query::{self, ArmSide, Page, QueryError, TrialFilter};

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE};

#[test]
fn an_evaluations_arm_trials_are_read_from_the_product_its_result_names() {
    let repo = Repo::new();
    decisive(&repo);
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path();
    run(
        &resolved(&repo, RECIPE),
        run_dir,
        &backend,
        &FakeTrainer::default(),
    )
    .unwrap();

    let all = TrialFilter::default();
    for (side, grade) in [
        (ArmSide::Candidate, "passed"),
        (ArmSide::Baseline, "failed"),
    ] {
        let arm = query::arm_trials(run_dir, "eval-lora-r8", side, Page::default(), &all).unwrap();
        assert_eq!(arm.evaluation, "eval-lora-r8");
        assert_eq!(
            arm.trials.total, 8,
            "the plan's eight attempts at the held-out task"
        );
        assert!(arm.trials.items.iter().all(|t| {
            let passed = t.trial.grade.passed == Some(true);
            passed == (grade == "passed")
        }));
        // One opened with its trace, as an attempt stage's trial is.
        let first = &arm.trials.items[0];
        let opened = query::arm_trial(
            run_dir,
            "eval-lora-r8",
            side,
            &first.trial.slot.to_string(),
            None,
            Page::default(),
        )
        .unwrap();
        assert_eq!(&opened.row, first);
        let trace = opened.trace.expect("its trace, read from the store");
        assert!(!trace.steps.items.is_empty());
        let filter: TrialFilter = format!("grade={grade}").parse().unwrap();
        let page = query::arm_trials(
            run_dir,
            "eval-lora-r8",
            side,
            Page::new(0, 3).unwrap(),
            &filter,
        )
        .unwrap();
        assert_eq!((page.trials.items.len(), page.trials.next), (3, Some(3)));
    }
    // Not an evaluation, outside the run, and a protected evaluation.
    assert!(matches!(
        query::arm_trials(run_dir, "local", ArmSide::Candidate, Page::default(), &all),
        Err(QueryError::NotFound(_))
    ));
    assert!(matches!(
        query::arm_trials(run_dir, "../x", ArmSide::Candidate, Page::default(), &all),
        Err(QueryError::Refused(_))
    ));
    let exam = run_dir.join("exam");
    std::fs::create_dir_all(&exam).unwrap();
    std::fs::write(
        exam.join("result.json"),
        json!({"schema": splinter_core::factory::product::EVAL_SCHEMA, "protected": true})
            .to_string(),
    )
    .unwrap();
    assert!(matches!(
        query::arm_trials(run_dir, "exam", ArmSide::Candidate, Page::default(), &all),
        Err(QueryError::Sealed(_))
    ));
}
