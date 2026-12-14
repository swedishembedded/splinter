// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that can be watched
// from any machine sharing their files, for its clients. If your team needs
// expertise in observing cluster jobs without disturbing them, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A run's state read from plain files alone (the status file the writer
//! publishes, the event log, the committed product manifests) says what the
//! database says, and the committed products win over a status that lags.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use splinter_core::clock::FixedClock;
use splinter_core::digest::Digest;
use splinter_store::factory::observed;
use splinter_store::factory::products::ProductStore;
use splinter_store::factory::runstate::{
    RunState, SlotKey, StageOutcome, StageState, StatusSnapshot, STATUS_FILE,
};

fn digest(label: &str) -> Digest {
    Digest::sha256_of(label.as_bytes())
}

/// A run with a completed stage, a running one with slots in several
/// states, and a failed one, by a controller whose lease is live.
fn a_run(dir: &Path) -> RunState {
    let state = RunState::open(dir).unwrap();
    let fence = state.acquire("node-a:1@pid:[1]:1", 30, 100).unwrap();
    let (done, collect, broken) = (digest("done"), digest("collect"), digest("broken"));
    for (id, name, kind) in [
        (&done, "tasks", "task.import"),
        (&collect, "rollouts/base", "attempt.collect"),
        (&broken, "train", "model.train"),
    ] {
        let pending = state.upsert_pending(&fence, id, name, kind, 101).unwrap();
        state
            .transition(
                &fence,
                id,
                pending.version,
                StageState::Running,
                StageOutcome::None,
                102,
            )
            .unwrap();
    }
    state
        .transition(
            &fence,
            &done,
            1,
            StageState::Completed,
            StageOutcome::Product(digest("product")),
            103,
        )
        .unwrap();
    state
        .transition(
            &fence,
            &broken,
            1,
            StageState::Failed,
            StageOutcome::Error("the trainer refused".into()),
            103,
        )
        .unwrap();
    let tasks = vec!["t1".to_string(), "t2".to_string()];
    state
        .ensure_slots(&fence, &collect, "base", &tasks, 2, 104)
        .unwrap();
    let claimed = state
        .claim_next(&fence, "base", "{}", 105)
        .unwrap()
        .unwrap();
    state
        .finish_slot(&fence, &claimed.slot, &digest("trial"), 106)
        .unwrap();
    state
        .claim_next(&fence, "base", "{}", 106)
        .unwrap()
        .unwrap();
    let last = SlotKey {
        pass: "base".into(),
        task: "t2".into(),
        slot: 1,
    };
    state.abandon_slot(&fence, &last, 106).unwrap();
    // The heartbeat renews through a connection of its own.
    RunState::open(dir).unwrap().renew(&fence, 30, 107).unwrap();
    state
}

fn without_time(mut status: StatusSnapshot) -> StatusSnapshot {
    status.published_at = 0;
    status
}

#[test]
fn the_files_say_what_the_database_says() {
    let dir = tempfile::tempdir().unwrap();
    drop(a_run(dir.path()));
    let database = RunState::open_read_only(dir.path())
        .unwrap()
        .unwrap()
        .status(200)
        .unwrap();
    let files = observed::read(dir.path())
        .unwrap()
        .expect("the run has state");
    assert_eq!(without_time(files), without_time(database.clone()));
    let collect = database
        .stages
        .iter()
        .find(|s| s.record.name == "rollouts/base")
        .unwrap();
    assert_eq!(
        collect
            .slots
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect::<Vec<_>>(),
        [
            ("abandoned", 1),
            ("finished", 1),
            ("pending", 1),
            ("running", 1)
        ]
    );
    assert_eq!(
        database.lease.unwrap().expires_at,
        137,
        "the heartbeat's renewal is published"
    );
    let leftovers: Vec<_> = std::fs::read_dir(dir.path().join("state"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

/// The status file is a derived view: without it the event log says what
/// each stage last became, and a committed product (the commit point) is
/// completed whatever a lagging status or a lost event line says.
#[test]
fn the_event_log_and_committed_products_stand_in_for_a_missing_or_lagging_status() {
    let dir = tempfile::tempdir().unwrap();
    let state = a_run(dir.path());
    let database = state.status(200).unwrap();
    std::fs::remove_file(dir.path().join(STATUS_FILE)).unwrap();
    let files = observed::read(dir.path()).unwrap().unwrap();
    let states = |s: &StatusSnapshot| {
        s.stages
            .iter()
            .map(|s| (s.record.name.clone(), s.record.state, s.record.version))
            .collect::<Vec<_>>()
    };
    assert_eq!(states(&files), states(&database));
    assert_eq!(
        files.lease,
        database
            .lease
            .map(|l| splinter_store::factory::runstate::LeaseRecord {
                expires_at: 130,
                ..l
            }),
        "without the status the lease is as its last event left it"
    );

    // The training stage's product is committed, but neither the status
    // nor the event log heard of it.
    let store = ProductStore::new(
        dir.path(),
        Box::new(FixedClock::new("2026-01-01T00:00:00.000Z")),
    );
    let staging = store.begin_staging().unwrap();
    std::fs::write(staging.path().join("model.txt"), "weights").unwrap();
    let manifest = store
        .publish(
            &digest("broken"),
            "train",
            staging,
            &dir.path().join("train"),
        )
        .unwrap();
    let files = observed::read(dir.path()).unwrap().unwrap();
    let train = files
        .stages
        .iter()
        .find(|s| s.record.name == "train")
        .unwrap();
    assert_eq!(train.record.state, StageState::Completed);
    assert_eq!(train.record.product, Some(manifest.digest()));
    assert_eq!(train.record.error, None);
}

#[test]
fn a_run_without_state_reads_as_none_and_gains_nothing() {
    let dir = tempfile::tempdir().unwrap();
    assert!(observed::read(dir.path()).unwrap().is_none());
    assert!(!dir.path().join("state").exists());
}

/// A stage error is bounded in the status, so the file stays small whatever
/// a stage reports.
#[test]
fn a_long_stage_error_is_bounded_in_the_status() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("a", 30, 100).unwrap();
    let id = digest("s");
    state.upsert_pending(&fence, &id, "s", "k", 101).unwrap();
    state
        .transition(&fence, &id, 0, StageState::Running, StageOutcome::None, 102)
        .unwrap();
    state
        .transition(
            &fence,
            &id,
            1,
            StageState::Failed,
            StageOutcome::Error("é".repeat(100_000)),
            103,
        )
        .unwrap();
    let size = std::fs::metadata(dir.path().join(STATUS_FILE))
        .unwrap()
        .len();
    assert!(size < 16 * 1024, "{size} bytes");
    let files = observed::read(dir.path()).unwrap().unwrap();
    let error = files.stages[0].record.error.clone().unwrap();
    assert!(
        error.len() <= splinter_store::factory::runstate::MAX_STATUS_ERROR_BYTES + 16,
        "{}",
        error.len()
    );
}
