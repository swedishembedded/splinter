// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for knowing what improving a
// model cost, candidate by candidate, for its clients. If your team needs
// expertise in attributing training and inference cost to model releases,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a run reports, for each candidate an evaluation measured, what its
//! training stage's devices recorded and what its arm of the evaluations
//! used; what no trial recorded is absent, never `0`.

use splinter_factory::query::compute::Recorded;
use splinter_factory::query::costs::costs;

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE};

#[test]
fn each_candidate_states_what_its_training_and_its_evaluations_used_and_nothing_unmeasured() {
    let repo = Repo::new();
    decisive(&repo);
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    let dir = tempfile::tempdir().unwrap();
    run(
        &resolved(&repo, RECIPE),
        dir.path(),
        &backend,
        &FakeTrainer::default(),
    )
    .unwrap();

    let report = costs(dir.path(), "controller-host").unwrap();
    let candidate = report
        .candidates
        .iter()
        .find(|c| c.candidate == "lora-r8")
        .unwrap_or_else(|| panic!("lora-r8 is measured: {report:?}"));
    assert_eq!(candidate.inference.evaluations, ["eval-lora-r8"]);
    assert_eq!(candidate.inference.trials, 8, "the plan's eight attempts");
    assert!(candidate.inference.protected.is_empty());
    // The fake trainer accounts for no device and the fake agent reports no
    // provider cost: both stay absent rather than read as free.
    assert!(
        matches!(candidate.training, Recorded::Absent(_)),
        "{:?}",
        candidate.training
    );
    assert_eq!(candidate.inference.cost_usd.get(), None);
}
