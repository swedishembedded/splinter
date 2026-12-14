// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements storage that keeps every committed record
// when the disk under it runs out of space, for its clients. If your team
// needs expertise in fault injection for storage systems, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec, by enumeration: a disk that fills at any write of a publish or of
//! a run-state commit. Over one publish (a shared blob, a new blob and a
//! program, beside a product committed before), the disk is filled at each
//! write it makes in turn, and that write and every later one fail with
//! `ENOSPC`. After each:
//!
//! * the publish fails with the full disk named, and its product is not
//!   committed;
//! * the product committed before is untouched and verifies through its
//!   view, and no temporary blob is left taking the space;
//! * once space returns, recovery leaves nothing partial and the publish
//!   completes where an uninterrupted one ends.
//!
//! A run-state commit that fails as SQLite's does on a full disk rolls its
//! transaction back: the lease, its fence and every stage's version stay as
//! they were, no event line claims the change, and the same change succeeds
//! once space returns. An attempt that succeeds finishes its slot in the
//! same commit, so a failed one leaves the attempt unfinished for a resume
//! to reconcile, never a running slot no resume claims again.

#![allow(clippy::unwrap_used)]

use std::fs;
use std::io;
use std::path::Path;

use splinter_core::clock::FixedClock;
use splinter_core::digest::Digest;
use splinter_store::factory::products::{ProductError, ProductStore};
use splinter_store::factory::runstate::{
    AttemptState, RunState, RunStateError, SlotState, StageOutcome, StageState, EVENTS_FILE,
};
use splinter_store::faults::injection;

fn store(root: &Path) -> ProductStore {
    ProductStore::new(root, Box::new(FixedClock::new("2026-01-01T00:00:00.000Z")))
}

fn stage(label: &str) -> Digest {
    Digest::sha256_of(label.as_bytes())
}

fn publish(
    store: &ProductStore,
    label: &str,
    files: &[(&str, &str, bool)],
) -> Result<(), ProductError> {
    let staging = store.begin_staging().unwrap();
    for (path, body, executable) in files {
        let target = staging.path().join(path);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(&target, body).unwrap();
        if *executable {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let view = store.root().join("rollouts").join(label);
    store
        .publish(&stage(label), "rollouts", staging, &view)
        .map(|_| ())
}

/// The product committed before the disk fills.
fn before(root: &Path) {
    publish(
        &store(root),
        "a",
        &[("two.txt", "2", false), ("one.txt", "1", false)],
    )
    .unwrap();
}

/// The publish the full disk interrupts.
fn scenario(root: &Path) -> Result<(), ProductError> {
    publish(
        &store(root),
        "b",
        &[
            ("shared/two.txt", "2", false),
            ("new.txt", "fresh", false),
            ("run.sh", "#!/bin/sh\n", true),
        ],
    )
}

fn is_full(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::StorageFull && error.raw_os_error() == Some(28)
}

/// Temporary files in the blob directory: space a failed write still holds.
fn temporary_blobs(root: &Path) -> Vec<String> {
    fs::read_dir(root.join("blobs/sha256"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with('.'))
        .collect()
}

#[test]
fn a_disk_that_fills_at_any_write_of_a_publish_keeps_what_was_committed_and_commits_nothing() {
    let reference = tempfile::tempdir().unwrap();
    before(reference.path());
    injection::reset();
    scenario(reference.path()).unwrap();
    let writes = injection::writes();
    let expected = store(reference.path()).manifest(&stage("b")).unwrap();
    for name in [
        "blob: bytes written",
        "view: file copied",
        "atomic write: bytes written",
        "new write: bytes written",
    ] {
        assert!(writes.contains(&name), "the publish never writes {name:?}");
    }

    for (at, name) in writes.iter().enumerate() {
        let full = format!("disk full from write {at} ({name})");
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        before(root);
        injection::fill_disk(at);
        let refused = scenario(root);
        injection::free_disk();
        match &refused {
            Err(ProductError::Io { source, .. }) if is_full(source) => {}
            other => panic!("{full}: the publish did not fail for space: {other:?}"),
        }
        let store = store(root);
        assert!(
            matches!(
                store.manifest(&stage("b")),
                Err(ProductError::UnknownProduct(_))
            ),
            "{full}: the failed publish is committed"
        );
        store
            .verify_product(&stage("a"), &root.join("rollouts/a"))
            .unwrap_or_else(|e| panic!("{full}: the earlier product: {e}"));
        assert_eq!(
            temporary_blobs(root),
            Vec::<String>::new(),
            "{full}: a temporary blob holds the space"
        );

        // Space returns: what the failure left is recovered, and the
        // publish ends where an uninterrupted one does.
        store.recover().unwrap();
        scenario(root).unwrap_or_else(|e| panic!("{full}: the publish again: {e}"));
        assert_eq!(store.manifest(&stage("b")).unwrap(), expected, "{full}");
        store
            .verify_product(&stage("b"), &root.join("rollouts/b"))
            .unwrap_or_else(|e| panic!("{full}: the publish again: {e}"));
    }
}

#[test]
fn a_run_state_commit_that_fails_for_space_rolls_back_and_the_same_change_succeeds_after() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("alpha", 10, 100).unwrap();
    let id = stage("s");
    let pending = state
        .upsert_pending(&fence, &id, "s", "train", 101)
        .unwrap();
    let trail = fs::read_to_string(dir.path().join(EVENTS_FILE)).unwrap();

    injection::fill_disk(0);
    let refused = state.transition(
        &fence,
        &id,
        pending.version,
        StageState::Running,
        StageOutcome::None,
        102,
    );
    // A second controller's lease taken while the disk is full raises no
    // token: that commit fails too.
    let taken = state.take_over("beta", "alpha", 10, 103);
    injection::free_disk();
    full_disk_refusal("the transition", refused);
    full_disk_refusal("the take-over", taken);
    assert_eq!(
        injection::writes(),
        ["run state: commit", "run state: commit"],
        "nothing after a failed commit writes"
    );

    let reader = RunState::open_read_only(dir.path()).unwrap().unwrap();
    let lease = reader.lease().unwrap().unwrap();
    assert_eq!((lease.owner.as_str(), lease.token), ("alpha", fence.token));
    assert_eq!(reader.get(&id).unwrap().unwrap(), pending, "rolled back");
    assert_eq!(
        fs::read_to_string(dir.path().join(EVENTS_FILE)).unwrap(),
        trail,
        "no event line claims the change"
    );

    // Space returns: the controller holding the fence continues.
    let running = state
        .transition(
            &fence,
            &id,
            pending.version,
            StageState::Running,
            StageOutcome::None,
            104,
        )
        .unwrap();
    assert_eq!(running.version, pending.version + 1);
    assert_eq!(running.state, StageState::Running);
}

/// SQLite's own full-database path, not an injected refusal: with the
/// database capped at its size, a change that needs new pages fails inside
/// SQLite as on a full disk, leaves nothing of itself, and succeeds once
/// there is room again.
#[test]
fn a_change_sqlite_finds_no_room_for_leaves_the_run_state_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("alpha", 10, 100).unwrap();
    let tasks: Vec<String> = (0..2000).map(|i| format!("task-{i:04}")).collect();

    state.limit_pages(true).unwrap();
    let refused = state.ensure_slots(&fence, &stage("s"), "pass", &tasks, 2, 101);
    full_disk_refusal("the slots", refused);
    assert!(
        state.list_slots("pass").unwrap().is_empty(),
        "no slot of the refused change"
    );
    let lease = state.lease().unwrap().unwrap();
    assert_eq!((lease.owner.as_str(), lease.token), ("alpha", fence.token));

    state.limit_pages(false).unwrap();
    let made = state
        .ensure_slots(&fence, &stage("s"), "pass", &tasks, 2, 102)
        .unwrap();
    assert_eq!(made, 4000);
    assert_eq!(state.list_slots("pass").unwrap().len(), 4000);
}

fn full_disk_refusal<T: std::fmt::Debug>(what: &str, result: Result<T, RunStateError>) {
    match result {
        Err(RunStateError::Sqlite(rusqlite::Error::SqliteFailure(e, _)))
            if e.code == rusqlite::ErrorCode::DiskFull => {}
        other => panic!("{what} did not fail as SQLite does on a full disk: {other:?}"),
    }
}

#[test]
fn an_attempt_that_succeeds_finishes_its_slot_in_the_same_commit() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("alpha", 10, 100).unwrap();
    state
        .ensure_slots(&fence, &stage("s"), "pass", &["t".into()], 1, 101)
        .unwrap();
    let attempt = state
        .claim_next(&fence, "pass", "{}", 102)
        .unwrap()
        .unwrap();
    let trial = stage("trial");

    injection::fill_disk(0);
    full_disk_refusal(
        "the success",
        state.succeed_attempt(&fence, attempt.id, &trial, 103),
    );
    injection::free_disk();
    assert_eq!(
        state.unfinished_attempts().unwrap(),
        std::slice::from_ref(&attempt),
        "the attempt is left for a resume to reconcile"
    );
    assert_eq!(
        state.slot(&attempt.slot).unwrap().unwrap().state,
        SlotState::Running
    );

    let slot = state
        .succeed_attempt(&fence, attempt.id, &trial, 104)
        .unwrap();
    assert_eq!((slot.state, slot.trial), (SlotState::Finished, Some(trial)));
    let attempts = state.attempts(&attempt.slot).unwrap();
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].state, AttemptState::Succeeded);
    assert!(state.unfinished_attempts().unwrap().is_empty());
}

#[test]
fn a_blob_whose_bytes_find_the_disk_full_leaves_no_temporary_file_behind() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(dir.path());
    injection::fill_disk(0);
    let refused = store.put_bytes(b"bytes");
    injection::free_disk();
    match &refused {
        Err(ProductError::Io { source, .. }) if is_full(source) => {}
        other => panic!("the blob did not fail for space: {other:?}"),
    }
    assert_eq!(temporary_blobs(dir.path()), Vec::<String>::new());
}
