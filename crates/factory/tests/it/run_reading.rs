// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers whose state can be
// surveyed by anyone without disturbing the run, for its clients. If your
// team needs expertise in durable machine-learning orchestration, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A run read by someone other than its controller: its stages and its
//! lease, with nothing written.

use splinter_factory::run::{Factory, Services};

use crate::factory_run::resolved;
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, DATASET, RECIPE};

/// A reader that is not the controller (a status, a project's survey) sees
/// the lease as live while its holder runs and as gone once that holder is
/// provably dead, and reading writes nothing into the run.
#[test]
fn a_run_and_its_lease_are_read_without_writing_anything() {
    let repo = Repo::new();
    let recipe = RECIPE.split(DATASET).next().unwrap();
    let resolved = resolved(&repo, recipe);
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let dir = tempfile::tempdir().unwrap();
    let services = Services {
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let me = splinter_factory::run::controller_owner("host");
    let held = Factory::open(&resolved, dir.path(), services, &me).unwrap();
    let lease =
        splinter_factory::run::lease_status(dir.path(), "host", splinter_core::clock::unix_now())
            .unwrap()
            .unwrap();
    assert!(
        lease.live,
        "a holder that runs holds a live lease: {lease:?}"
    );
    drop(held);
    let lease =
        splinter_factory::run::lease_status(dir.path(), "host", splinter_core::clock::unix_now())
            .unwrap()
            .unwrap();
    assert!(!lease.live, "a released lease is not live: {lease:?}");

    // A killed controller leaves its lease unexpired; a reader of its host
    // and pid namespace sees it is gone.
    let namespace = me
        .split_once('@')
        .and_then(|(_, rest)| rest.rsplit_once(':'))
        .map(|(namespace, _)| namespace.to_owned())
        .unwrap();
    let dead = format!("host:4294967@{namespace}:1");
    std::mem::forget(Factory::open(&resolved, dir.path(), services, &dead).unwrap());
    let lease =
        splinter_factory::run::lease_status(dir.path(), "host", splinter_core::clock::unix_now())
            .unwrap()
            .unwrap();
    assert!(!lease.live && lease.owner == dead, "{lease:?}");
    let elsewhere =
        splinter_factory::run::lease_status(dir.path(), "other", splinter_core::clock::unix_now())
            .unwrap()
            .unwrap();
    assert!(
        elsewhere.live,
        "another host cannot prove it gone: {elsewhere:?}"
    );

    let db = dir.path().join(splinter_store::factory::runstate::DB_FILE);
    let before = std::fs::metadata(&db).unwrap().modified().unwrap();
    splinter_factory::run::status(dir.path()).unwrap();
    assert_eq!(std::fs::metadata(&db).unwrap().modified().unwrap(), before);

    // A run directory with a lock and no state yet gains none.
    let fresh = tempfile::tempdir().unwrap();
    std::fs::copy(
        dir.path().join(splinter_factory::run::LOCK_FILE),
        fresh.path().join(splinter_factory::run::LOCK_FILE),
    )
    .unwrap();
    assert!(splinter_factory::run::status(fresh.path())
        .unwrap()
        .is_empty());
    assert!(splinter_factory::run::lease_status(
        fresh.path(),
        "host",
        splinter_core::clock::unix_now()
    )
    .unwrap()
    .is_none());
    assert!(!fresh.path().join("state").exists());
}
