// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that can be traced back to
// the graded agent step every training record came from, for its clients.
// If your team needs expertise in auditable machine-learning releases, you
// can procure our services by sending an email to info@swedishembedded.com.

//! From a release to the grade of a trial that trained it: the release
//! names, at promotion, the training stage of what it promoted, the dataset
//! that trained it and that dataset's product; a dataset record names the
//! trace step each supervised message renders, and that step holds its tool
//! calls and belongs to a graded trial. A release that promoted nothing, or
//! one made before releases named their training, says so, as does one
//! whose dataset is no longer the product it names.

use splinter_factory::query::compute::Recorded;
use splinter_factory::query::{self, Page, Split};

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::promotion::{recipe, repo};

/// A run whose release promoted its candidate when `promote`, in `dir`.
fn released(dir: &std::path::Path, promote: bool) {
    let repo = repo();
    let with = if promote {
        "{ promote: true, requires: [target] }"
    } else {
        "{ promote: false }"
    };
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    // The student's own attempts succeed, so there is a candidate to train.
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    run(
        &resolved(&repo, &recipe(&["target"], with)),
        dir,
        &backend,
        &FakeTrainer::default(),
    )
    .unwrap();
}

#[test]
fn a_release_leads_through_its_dataset_and_a_record_to_a_graded_step() {
    let dir = tempfile::tempdir().unwrap();
    released(dir.path(), true);

    let origin = query::release(dir.path(), "release", "host").unwrap();
    assert_eq!(origin.promoted.as_deref(), Some("lora-r8"));
    let Recorded::Recorded(trained) = &origin.trained else {
        panic!("a promoted candidate's training is named: {origin:?}");
    };
    assert_eq!(trained.training, "lora-r8");
    assert_eq!(trained.dataset, "sft");
    let sft = query::stages(dir.path(), "host", None)
        .unwrap()
        .into_iter()
        .find(|s| s.key == "sft")
        .unwrap();
    assert_eq!(Some(&trained.dataset_product), sft.product.as_ref());

    // A record of that dataset, and the step its first supervised message
    // renders: an agent step of the trial it came from, with its calls.
    let records =
        query::records(dir.path(), &trained.dataset, Split::Train, Page::default()).unwrap();
    let record = &records.items[0];
    let provenance = record.provenance.as_ref().unwrap();
    let found =
        query::supervised_step(dir.path(), &trained.dataset, Split::Train, record.line, 0).unwrap();
    assert_eq!(found.message, provenance.supervised_messages[0]);
    assert_eq!(
        Some(found.step.step_id),
        provenance.supervised_steps.as_ref().unwrap()[0]
    );
    assert_eq!(found.step.role, "agent");
    assert_eq!(Some(&found.slot), provenance.slot.as_ref());
    assert_eq!(
        found.trial.trial.trace.as_ref().map(|t| &t.path),
        provenance.trace.as_ref(),
        "the trial whose trace the record was made from"
    );
    let detail = query::trial(
        dir.path(),
        &found.pass,
        &found.slot,
        Some(found.trial.trial.attempt),
        Page::default(),
    )
    .unwrap();
    assert_eq!(found.trial.trial.grade, detail.row.trial.grade);
    assert!(
        found.trial.trial.grade.passed.is_some(),
        "graded: {found:?}"
    );
    let message = &record.record["messages"][found.message as usize];
    let called = message["tool_calls"].as_array().map_or(0, Vec::len);
    assert_eq!(found.step.tool_calls.len(), called, "{found:?}");

    // A supervised message past the record's is refused, not guessed.
    let past = provenance.supervised_messages.len();
    assert!(query::supervised_step(dir.path(), "sft", Split::Train, record.line, past).is_err());
}

#[test]
fn a_release_without_its_training_named_says_why() {
    let dir = tempfile::tempdir().unwrap();
    released(dir.path(), false);
    let origin = query::release(dir.path(), "release", "host").unwrap();
    assert_eq!(origin.promoted, None);
    let why = origin.trained.absent().expect("nothing promoted");
    assert!(why.contains("promoted no candidate"), "{why}");

    // A release made before releases named their training.
    let promoted = tempfile::tempdir().unwrap();
    released(promoted.path(), true);
    let file = promoted.path().join("release/release.json");
    let mut release: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    let named = release.as_object_mut().unwrap().remove("trained_from");
    assert!(named.is_some(), "{release:#}");
    std::fs::write(&file, release.to_string()).unwrap();
    let origin = query::release(promoted.path(), "release", "host").unwrap();
    let why = origin.trained.absent().expect("named nothing");
    assert!(why.contains("made before"), "{why}");

    // One whose dataset is no longer the product it names.
    let mut stale = named.unwrap();
    stale["dataset_product"] = format!("sha256:{}", "0".repeat(64)).into();
    release["trained_from"] = stale;
    std::fs::write(&file, release.to_string()).unwrap();
    let origin = query::release(promoted.path(), "release", "host").unwrap();
    let why = origin.trained.absent().expect("not the product named");
    assert!(why.contains("no longer"), "{why}");

    assert!(query::release(promoted.path(), "sft", "host").is_err());
}
