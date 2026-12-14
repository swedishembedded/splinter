// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements review workflows that keep a person's
// decisions about training data in the repository they concern, for its
// clients. If your team needs expertise in human review of machine-learning
// datasets, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A trial excluded from future datasets: a rejection appended to the
//! project's review file, naming the trial by its trace's digest. A dataset
//! that reads the review file leaves the trial out with the reviewer's
//! reason; the run it came from, and its dataset, are not touched; a later
//! approval of the same trial, naming the same trace, admits it again.

use splinter_factory::derive;
use splinter_factory::query::{self, Page, Split};
use splinter_factory::review::{self, Decision};
use splinter_factory::run::fork;

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE, TRAINING};

const REVIEWS: &str = "reviews/decisions.jsonl";

fn excluded(run_dir: &std::path::Path) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(run_dir.join("sft/excluded.jsonl")).unwrap();
    text.lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .map(|e| {
            (
                e["slot"].as_str().unwrap().to_owned(),
                e["reason"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn a_trial_rejected_in_review_is_left_out_of_every_later_dataset_that_reads_the_reviews() {
    let repo = Repo::new();
    let recipe = RECIPE[..RECIPE.find(TRAINING).unwrap()].to_owned();
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let first = tempfile::tempdir().unwrap();
    run(&resolved(&repo, &recipe), first.path(), &backend, &trainer).unwrap();
    let records = |dir: &std::path::Path| {
        query::records(dir, "sft", Split::Train, Page::default())
            .unwrap()
            .total
    };
    let before = records(first.path());
    let dataset_before = std::fs::read(first.path().join("sft/train.jsonl")).unwrap();

    // Excluded through the project's review file, with its provenance.
    let slot = "local/train/001-first/0";
    let exclusion = derive::review_trial(
        &repo.root,
        first.path(),
        "local",
        slot,
        Decision::Rejected,
        "it edited the wrong file",
        "reviewer",
    )
    .unwrap();
    assert_eq!(exclusion.decision, "rejected");
    assert_eq!(exclusion.review, repo.root.join(REVIEWS));
    assert_eq!(exclusion.trial.slot, slot);
    assert_eq!(exclusion.target, "trial:local:train/001-first#0.0");
    let lines = review::decisions(&exclusion.review);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["decision"], "rejected");
    assert_eq!(lines[0]["trace"], exclusion.trial.trace.as_str());
    assert_eq!(
        exclusion.id,
        splinter_core::digest::digest_of(&lines[0]).to_string()
    );

    // A later dataset that reads the reviews leaves it out, saying why; the
    // run it came from is as it was.
    let with_reviews = recipe.replace(
        "with: { target: student, seed: 13 }",
        &format!("with: {{ target: student, seed: 13, reviews: {REVIEWS} }}"),
    );
    assert_ne!(with_reviews, recipe);
    let second = tempfile::tempdir().unwrap();
    fork(first.path(), second.path()).unwrap();
    run(
        &resolved(&repo, &with_reviews),
        second.path(),
        &backend,
        &trainer,
    )
    .unwrap();
    assert!(excluded(second.path()).contains(&(slot.to_owned(), "rejected_in_review".to_owned())));
    assert_eq!(records(second.path()), before - 1);
    assert_eq!(
        std::fs::read(first.path().join("sft/train.jsonl")).unwrap(),
        dataset_before
    );

    // Approved later, naming the same trace, it is admitted again.
    let approval = derive::review_trial(
        &repo.root,
        first.path(),
        "local",
        slot,
        Decision::Approved,
        "on a second look, fine",
        "reviewer",
    )
    .unwrap();
    assert_eq!(approval.target, exclusion.target);
    let lines = review::decisions(&exclusion.review);
    assert_eq!(lines[1]["decision"], "approved");
    assert_eq!(lines[1]["trace"], exclusion.trial.trace.as_str());
    let third = tempfile::tempdir().unwrap();
    fork(first.path(), third.path()).unwrap();
    run(
        &resolved(&repo, &with_reviews),
        third.path(),
        &backend,
        &trainer,
    )
    .unwrap();
    assert_eq!(records(third.path()), before);

    // Nothing is decided that the run does not hold, and a note decides nothing.
    let decide = |stage: &str, slot: &str, decision| {
        derive::review_trial(&repo.root, first.path(), stage, slot, decision, "x", "r")
    };
    assert!(decide("local", "local/nope/0", Decision::Rejected).is_err());
    assert!(decide("../x", slot, Decision::Rejected).is_err());
    assert!(decide("local", slot, Decision::Note).is_err());
}
