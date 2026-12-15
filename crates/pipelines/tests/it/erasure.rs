// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, including erasure of what a customer withdrew, for its clients.
// If your team needs expertise in deletion obligations for model
// improvement, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: `withdraw erase` erases what a withdrawal covers and nothing else.
//!
//! * Without `--apply` it lists the sources, experiences and datasets it
//!   would erase and the releases trained on the data, and changes nothing.
//! * With it, the withdrawn session's source and experience are gone, the
//!   records file of the dataset that held it is written off (its manifest
//!   stays), and no file under the state root holds what the session said;
//!   another grant's session, experience and source still read.
//! * The release trained on it is still listed and flagged, erasing again
//!   finds nothing, and `withdraw affected` answers as it did before the
//!   erasure: the same sources, experiences, datasets, candidates and
//!   releases, by grant and by source.
//! * `release delete-artifact` deletes, on request, the artifact of a
//!   release that holds withdrawn data and no other's: without `--apply` it
//!   only says what it would delete; with it the file is written off as
//!   erased, the release stays listed (flagged, its artifact deleted) and in
//!   the lineage, and it never claims the model unlearned anything.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use crate::common::gate::releases::release_of;
use crate::common::gate::{candidate_on, gate_context, Brain};
use crate::observed_intake::{customer, intake, sft_build, write};
use splinter_core::withdrawal::Withdrawn;
use splinter_orchestrator::Context;
use splinter_pipelines::erasure::{delete_artifact, erase};
use splinter_pipelines::lineage::affected;
use splinter_pipelines::observed::ingest_observed_sessions;
use splinter_pipelines::release::list;
use splinter_pipelines::sessions::{intake as take, IntakeRequest, DEFAULT_MAX_SESSION_BYTES};
use splinter_pipelines::withdrawals::withdraw;

/// What the withdrawn customer said: words no other file holds.
const SAID: &str = "Reconcile the marmalade ledger for Ostrava";

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(files_under(&path));
        } else {
            out.push(path);
        }
    }
    out
}

fn holding(dir: &Path, needle: &str) -> Vec<PathBuf> {
    files_under(dir)
        .into_iter()
        .filter(|f| {
            std::fs::read(f)
                .map(|b| b.windows(needle.len()).any(|w| w == needle.as_bytes()))
                .unwrap_or(false)
        })
        .collect()
}

fn grant(reference: &str) -> Withdrawn {
    Withdrawn::Grant {
        grant_ref: reference.into(),
    }
}

/// What a release made from two customers' sessions leaves: the state, the
/// dataset, the candidate and the release trained on both; the session
/// files themselves are in the scratch directory, outside the state root.
struct Made {
    scratch: crate::common::Scratch,
    ctx: Context,
    dataset: splinter_core::dataset::DatasetId,
    candidate: splinter_pipelines::train::Candidate,
    release: splinter_core::release::ReleaseId,
}

fn made(name: &str) -> Made {
    let (scratch, ctx) = gate_context(name, Brain::Missing);
    let dir = scratch.0.join("customer");
    write(&dir, "c.json", &customer("c", "g-1", SAID));
    write(
        &dir,
        "k.json",
        &customer("k", "g-2", "Archive the invoices"),
    );
    let sessions = take(
        &ctx,
        &IntakeRequest {
            paths: &[dir.join("c.json"), dir.join("k.json")],
            max_bytes: DEFAULT_MAX_SESSION_BYTES,
            redact: false,
            usage_policy: None,
        },
    )
    .unwrap();
    assert_eq!(sessions.sessions.len(), 2, "{:?}", sessions.refused);
    let observed =
        ingest_observed_sessions(&ctx, std::slice::from_ref(&dir), &intake(None)).unwrap();
    let set = observed.sides["train"].set.clone();
    let dataset = sft_build(&ctx, &set).dataset;
    let (candidate, _) = candidate_on(&ctx, dataset.clone(), &[]);
    let release = release_of(&ctx, &candidate);
    Made {
        scratch,
        ctx,
        dataset,
        candidate,
        release,
    }
}

#[test]
fn erase_takes_out_what_a_withdrawal_covers_and_keeps_the_rest() {
    let Made {
        scratch,
        ctx,
        dataset,
        candidate,
        release,
    } = made("erasure");
    let dir = scratch.0.join("customer");
    withdraw(&ctx, grant("g-1"), "customer request").unwrap();
    let state = ctx.root().path().to_path_buf();
    // The session itself sits outside the state root, where the customer
    // put it; inside it, the copies are what is erased.
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!holding(&state, SAID).is_empty(), "the copies exist before");

    let planned = erase(&ctx, false).unwrap();
    assert!(planned.erased.is_none());
    assert_eq!(planned.plan.sources.len(), 1);
    assert_eq!(planned.plan.experiences.len(), 1);
    assert_eq!(planned.plan.datasets, std::slice::from_ref(&dataset));
    assert_eq!(planned.plan.releases, std::slice::from_ref(&release));
    let withdrawn_experience = planned.plan.experiences[0].clone();
    let withdrawn_source = planned.plan.sources[0].clone();
    let by_source = Withdrawn::Source {
        source: withdrawn_source.clone(),
    };
    let affected_before = affected(&ctx, &grant("g-1")).unwrap();
    assert_eq!(affected_before.datasets, [dataset.0.to_string()]);
    assert_eq!(
        affected_before.candidates,
        std::slice::from_ref(&candidate.candidate)
    );
    assert_eq!(affected_before.releases, [release.0.to_string()]);
    let source_affected_before = affected(&ctx, &by_source).unwrap();
    assert!(ctx.experiences().contains(&withdrawn_experience).unwrap());

    let done = erase(&ctx, true).unwrap();
    let erased = done.erased.expect("applied");
    assert!(erased.database.records > 0);
    assert_eq!(erased.artifacts, 1, "the dataset's records file");
    let config = ctx.config().clone();
    drop(ctx);
    let ctx = Context::new(config, false).unwrap();

    assert!(!ctx.experiences().contains(&withdrawn_experience).unwrap());
    assert!(ctx.sources().get_source(&withdrawn_source).is_err());
    let kept_sources = ctx.sources().list().unwrap();
    assert_eq!(kept_sources.len(), 1);
    ctx.sources().get_source(&kept_sources[0]).unwrap();
    let kept_experiences = ctx.experiences().list().unwrap();
    assert_eq!(kept_experiences.len(), 1);
    ctx.experiences().get(&kept_experiences[0]).unwrap();
    assert!(
        ctx.datasets().get(&dataset).is_err(),
        "its records are gone"
    );
    assert_eq!(
        ctx.datasets().manifest(&dataset).unwrap().experiences.len(),
        2,
        "its manifest stays as lineage"
    );
    assert_eq!(holding(&state, SAID), Vec::<PathBuf>::new());

    let listed = list(&ctx).unwrap();
    assert_eq!(listed.releases[0].id, release);
    assert!(listed.releases[0].holds_withdrawn);
    assert_eq!(affected(&ctx, &grant("g-1")).unwrap(), affected_before);
    assert_eq!(affected(&ctx, &by_source).unwrap(), source_affected_before);
    assert!(erase(&ctx, false).unwrap().plan.is_empty());
}

#[test]
fn a_flagged_releases_artifact_is_deleted_on_request_and_its_lineage_stays() {
    // The scratch directory is removed when it is dropped.
    let Made {
        scratch: _scratch,
        ctx,
        candidate,
        release,
        ..
    } = made("artifact-deletion");
    let wanted = release.0.hex().to_string();
    let refused = delete_artifact(&ctx, &wanted, true)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("holds no withdrawn data"), "{refused}");
    ctx.releases().get(&release).unwrap();

    withdraw(&ctx, grant("g-1"), "customer request").unwrap();
    let before = affected(&ctx, &grant("g-1")).unwrap();
    let planned = delete_artifact(&ctx, &wanted, false).unwrap();
    assert!(!planned.deleted && !planned.already_deleted);
    assert_eq!(planned.aliases, ["default"]);
    assert_eq!(
        planned.candidates,
        std::slice::from_ref(&candidate.candidate)
    );
    assert!(planned.not_unlearned.contains("nothing is unlearned"));
    ctx.releases().get(&release).unwrap();

    let done = delete_artifact(&ctx, "default", true).unwrap();
    assert!(done.deleted);
    assert_eq!(done.release, release);
    let missing = ctx.releases().get(&release).unwrap_err().to_string();
    assert!(missing.contains(done.artifact.hex()), "{missing}");
    assert!(!candidate.adapter.exists(), "the file is gone");
    ctx.releases().manifest(&release).unwrap();
    let listed = list(&ctx).unwrap();
    assert!(listed.releases[0].holds_withdrawn && listed.releases[0].artifact_deleted);
    assert_eq!(affected(&ctx, &grant("g-1")).unwrap(), before);

    let again = delete_artifact(&ctx, &wanted, true).unwrap();
    assert!(!again.deleted && again.already_deleted);
}
