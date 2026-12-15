// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// lineage or deletion obligations for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: from a grant, a session file or a source, `affected` lists every
//! dataset, candidate and release made from the data it covers, and nothing
//! made only from other data. It answers for datasets made before any
//! withdrawal, since what it reads is what the stores record. Once the
//! grant is withdrawn, what holds its data is flagged and never trained on
//! or continued: nothing unlearns, so the way on is training from the base
//! on a dataset built after the withdrawal.

#![allow(clippy::unwrap_used)]

use crate::common;
use crate::observed_intake::{customer, intake, sft_build, write};

use common::gate::releases::release_of;
use common::gate::{candidate_on, gate_context, Brain};
use splinter_core::digest::Digest;
use splinter_core::withdrawal::Withdrawn;
use splinter_pipelines::lineage::affected;
use splinter_pipelines::observed::ingest_observed_sessions;

fn grant(reference: &str) -> Withdrawn {
    Withdrawn::Grant {
        grant_ref: reference.into(),
    }
}

#[test]
fn a_grant_leads_to_every_dataset_candidate_and_release_made_from_it_and_no_other() {
    let (scratch, ctx) = gate_context("grant-lineage", Brain::Missing);
    let customer_dir = scratch.0.join("customer");
    write(
        &customer_dir,
        "c.json",
        &customer("c", "g-1", "Close the quarter"),
    );
    let own_dir = scratch.0.join("own");
    write(
        &own_dir,
        "o.json",
        &customer("o", "g-own", "Archive the invoices"),
    );
    let ingest = |dir: &std::path::Path| {
        let report = ingest_observed_sessions(&ctx, &[dir.to_path_buf()], &intake(None)).unwrap();
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        report.sides["train"].set.clone()
    };
    let customer_set = ingest(&customer_dir);
    let own_set = ingest(&own_dir);
    let customer_data = sft_build(&ctx, &customer_set).dataset;
    let own_data = sft_build(&ctx, &own_set).dataset;
    let (candidate, _) = candidate_on(&ctx, customer_data.clone(), &[]);
    let release = release_of(&ctx, &candidate);

    let made = affected(&ctx, &grant("g-1")).unwrap();
    assert_eq!(made.datasets, [customer_data.to_string()]);
    assert_eq!(made.candidates, std::slice::from_ref(&candidate.candidate));
    assert_eq!(made.releases, [release.to_string()]);
    assert_eq!(made.experiences.len(), 1);
    assert!(!made.is_clean());

    let own = affected(&ctx, &grant("g-own")).unwrap();
    assert_eq!(own.datasets, [own_data.to_string()]);
    assert!(own.candidates.is_empty() && own.releases.is_empty());

    let bytes = std::fs::read(own_dir.join("o.json")).unwrap();
    let by_file = affected(
        &ctx,
        &Withdrawn::Session {
            sha256: Digest::sha256_of(&bytes),
        },
    )
    .unwrap();
    assert_eq!(by_file.datasets, own.datasets);

    assert!(affected(&ctx, &grant("g-never")).unwrap().is_clean());
}

#[test]
fn what_holds_withdrawn_data_is_flagged_and_neither_trained_on_nor_continued() {
    use splinter_pipelines::release::list;
    use splinter_pipelines::withdrawals::withdraw;

    let (scratch, ctx) = gate_context("withdrawn-held", Brain::Missing);
    let dir = scratch.0.join("customer");
    write(&dir, "c.json", &customer("c", "g-1", "Close the quarter"));
    write(
        &dir,
        "k.json",
        &customer("k", "g-2", "Archive the invoices"),
    );
    let report = ingest_observed_sessions(&ctx, &[dir], &intake(None)).unwrap();
    let set = report.sides["train"].set.clone();
    let before = sft_build(&ctx, &set).dataset;
    let (candidate, _) = candidate_on(&ctx, before.clone(), &[]);
    let release = release_of(&ctx, &candidate);
    assert!(!list(&ctx).unwrap().releases[0].holds_withdrawn);

    withdraw(&ctx, grant("g-1"), "customer request").unwrap();
    let listed = list(&ctx).unwrap();
    assert_eq!(listed.releases[0].id, release);
    assert!(listed.releases[0].holds_withdrawn, "the release is flagged");

    // The dataset made before the withdrawal still holds the record: training
    // on it is refused, naming it.
    let refusal = train_refusal(&ctx, &before);
    assert!(
        refusal.contains(&before.to_string()) && refusal.contains("withdrawn"),
        "{refusal}"
    );

    // A dataset built after it leaves the record out, and still the policy
    // (pinned to the flagged release) is not continued.
    let after = sft_build(&ctx, &set).dataset;
    let refusal = train_refusal(&ctx, &after);
    assert!(
        refusal.contains(&release.to_string()) && refusal.contains("from the base"),
        "{refusal}"
    );
}

/// Why training the policy on `dataset` is refused.
fn train_refusal(
    ctx: &splinter_orchestrator::Context,
    dataset: &splinter_core::dataset::DatasetId,
) -> String {
    use splinter_agent::CancelToken;
    use splinter_pipelines::train::{train, TrainRequest, Tuning, DEFAULT_REPLAY_FRACTION};
    let trainer = common::gate::FakeTrainer::knowing(&[]);
    train(
        ctx,
        &TrainRequest {
            datasets: vec![dataset.to_string()],
            rehearsal: None,
            from: common::gate::policy(),
            replay_fraction: DEFAULT_REPLAY_FRACTION,
            replay_policy: Default::default(),
            steps: Some(1),
            rank: 4,
            beta: None,
            tuning: Tuning::default(),
        },
        &trainer,
        &CancelToken::new(),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string()
}
