// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on an
// independent, pre-registered verdict, with an alias to roll back along, for
// its clients. If your team needs expertise in safe model release processes,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a learning-factory run's release enters the release store.
//!
//! * A run's promoted adapter is admitted as a release whose gate is the
//!   run's promotion and which states no training summary; the alias moves
//!   to it, a server following the alias is told its adapter, and `release
//!   list` names the run it came from.
//! * Admitting the same run's release again stores nothing new.
//! * Admitting another run moves the alias on, and `rollback` moves it back
//!   to the first, as for any release.
//! * A run whose dataset read a withdrawn session file is refused, and a
//!   release admitted before the withdrawal is flagged as holding withdrawn
//!   data, listed by `withdraw affected`, and is not continued.

#![allow(clippy::unwrap_used)]

use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_core::terms::{Distribution, UsagePolicy};
use splinter_core::withdrawal::Withdrawn;
use splinter_pipelines::lineage::affected;
use splinter_pipelines::release::admit::{admit, AdmitRequest};
use splinter_pipelines::release::{list, rollback, RollbackRequest};
use splinter_pipelines::withdrawals::{withdraw, Held};

use crate::common::Scratch;
use crate::release_tools::{context, run_release_from, ALIAS};

fn request(run: &str) -> AdmitRequest {
    AdmitRequest {
        run: run.to_owned(),
        alias: ALIAS.into(),
        distribution: Distribution::Restricted,
    }
}

#[test]
fn a_runs_release_is_admitted_moved_to_and_rolled_back_from() {
    let scratch = Scratch::new("factory-admit");
    let ctx = context(&scratch);
    let terms = UsagePolicy::Redistributable.terms("apache-2.0");
    let first_run = run_release_from(
        &scratch.0.join("runs/first"),
        &terms,
        true,
        b"first adapter",
        &[],
    );

    let first = admit(&ctx, &request(&first_run)).unwrap();
    assert!(first.stored);
    assert_eq!(first.from, None);
    assert_eq!(first.run, format!("{first_run}#release"));
    let store = ctx.releases();
    assert_eq!(store.alias(ALIAS).unwrap(), Some(first.release.clone()));
    let stored = store.get(&first.release).unwrap();
    assert_eq!(std::fs::read(&stored.artifact).unwrap(), b"first adapter");
    assert!(stored.manifest.training.is_none());
    let promotion = stored.manifest.gate.factory().expect("the run's promotion");
    assert_eq!(
        (promotion.candidate.as_str(), promotion.stage.as_str()),
        ("lora", "release")
    );
    assert_eq!(promotion.evaluations[0]["decision"], "improved");
    assert_eq!(stored.manifest.terms, terms);
    let served: serde_json::Value =
        serde_json::from_slice(&std::fs::read(store.manifest_path(ALIAS).unwrap()).unwrap())
            .unwrap();
    assert!(
        served
            .to_string()
            .contains(Digest::sha256_of(b"first adapter").hex()),
        "the server following the alias is told the admitted adapter: {served}"
    );
    let listed = list(&ctx).unwrap();
    assert_eq!(listed.releases.len(), 1);
    assert_eq!(listed.releases[0].run.as_deref(), Some(first.run.as_str()));

    let again = admit(&ctx, &request(&first_run)).unwrap();
    assert!(!again.stored);
    assert_eq!(again.release, first.release);
    assert_eq!(store.list().unwrap().len(), 1, "nothing new is stored");

    let second_run = run_release_from(
        &scratch.0.join("runs/second"),
        &terms,
        true,
        b"second adapter",
        &[],
    );
    let second = admit(&ctx, &request(&second_run)).unwrap();
    assert_eq!(second.from, Some(first.release.clone()));
    assert_eq!(store.alias(ALIAS).unwrap(), Some(second.release.clone()));

    let back = rollback(
        &ctx,
        &RollbackRequest {
            alias: ALIAS.into(),
            to: Some(first.release.0.hex()[..12].to_owned()),
            approved: true,
        },
    )
    .unwrap();
    assert!(back.moved);
    assert_eq!(store.alias(ALIAS).unwrap(), Some(first.release.clone()));
    let history: Vec<ReleaseId> = back.history.iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(
        history,
        [first.release.clone(), second.release, first.release]
    );
}

#[test]
fn a_run_trained_on_a_withdrawn_session_is_refused_and_an_admitted_one_flagged() {
    let scratch = Scratch::new("factory-withdrawn");
    let ctx = context(&scratch);
    let terms = UsagePolicy::Redistributable.terms("apache-2.0");
    let session = Digest::sha256_of(b"a customer's session file");
    let admitted_run = run_release_from(
        &scratch.0.join("runs/before"),
        &terms,
        true,
        b"trained before the withdrawal",
        std::slice::from_ref(&session),
    );
    let admitted = admit(&ctx, &request(&admitted_run)).unwrap();
    assert!(!list(&ctx).unwrap().releases[0].holds_withdrawn);

    withdraw(
        &ctx,
        Withdrawn::Session {
            sha256: session.clone(),
        },
        "customer request",
    )
    .unwrap();
    assert!(
        list(&ctx).unwrap().releases[0].holds_withdrawn,
        "the release admitted before the withdrawal is flagged"
    );
    let named = Withdrawn::Session {
        sha256: session.clone(),
    };
    assert_eq!(
        affected(&ctx, &named).unwrap().releases,
        vec![admitted.release.0.as_str().to_owned()]
    );
    let continuing = Held::new(&ctx)
        .unwrap()
        .refuse_training(&[], Some(&admitted.release))
        .unwrap_err();
    assert!(continuing.to_string().contains("withdrawn"), "{continuing}");

    let later_run = run_release_from(
        &scratch.0.join("runs/after"),
        &terms,
        true,
        b"trained on the withdrawn session",
        &[session],
    );
    let refused = admit(&ctx, &request(&later_run)).unwrap_err();
    assert!(refused.to_string().contains("withdrawn"), "{refused}");
    assert_eq!(ctx.releases().list().unwrap().len(), 1);
}
