// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements restart-safe controllers for long-running
// automation, with fenced leases and an auditable event trail, for its
// clients. If your team needs expertise in durable workflow state, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The factory's run state: leases and fencing, optimistic stage
//! transitions, and the slot and attempt ledger of rollouts.

#![allow(clippy::unwrap_used)]

use splinter_core::digest::Digest;
use splinter_store::factory::runstate::{
    AttemptState, RunState, RunStateError, SlotKey, SlotState, StageOutcome, StageState, DB_FILE,
    EVENTS_FILE,
};

fn digest(label: &str) -> Digest {
    Digest::sha256_of(label.as_bytes())
}

#[test]
fn a_second_controller_cannot_take_a_live_lease_and_the_first_is_fenced_off_after_expiry() {
    let dir = tempfile::tempdir().unwrap();
    let first = RunState::open(dir.path()).unwrap();
    let second = RunState::open(dir.path()).unwrap();

    let fence1 = first.acquire("alpha", 10, 100).unwrap();
    assert!(matches!(
        second.acquire("beta", 10, 105),
        Err(RunStateError::LeaseHeld { .. })
    ));
    let renewed = first.acquire("alpha", 10, 105).unwrap();
    assert_eq!(renewed.token, fence1.token, "renewal keeps the token");

    let fence2 = second.acquire("beta", 10, 200).unwrap();
    assert!(fence2.token > fence1.token);

    let stale = first.upsert_pending(&fence1, &digest("s"), "s", "train", 201);
    assert!(matches!(stale, Err(RunStateError::StaleFence { .. })));
    second
        .upsert_pending(&fence2, &digest("s"), "s", "train", 201)
        .unwrap();
}

/// Another connection's write lock held for seconds (a commit waiting on a
/// loaded disk's fsync) is waited for: the controller's next write takes
/// effect once the lock is released, instead of failing the stage with
/// "database is locked".
#[test]
fn a_write_lock_held_for_seconds_is_waited_for() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let holder = rusqlite::Connection::open(dir.path().join(DB_FILE)).unwrap();
    holder.execute_batch("BEGIN IMMEDIATE").unwrap();
    let released = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(6));
        holder.execute_batch("COMMIT").unwrap();
    });
    state.acquire("alpha", 10, 100).unwrap();
    released.join().unwrap();
}

#[test]
fn stage_transitions_use_optimistic_versions() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("alpha", 10, 0).unwrap();
    let id = digest("stage");
    let pending = state
        .upsert_pending(&fence, &id, "train", "train", 1)
        .unwrap();
    assert_eq!((pending.state, pending.version), (StageState::Pending, 0));
    assert_eq!(
        state
            .upsert_pending(&fence, &id, "train", "train", 2)
            .unwrap(),
        pending
    );

    let running = state
        .transition(&fence, &id, 0, StageState::Running, StageOutcome::None, 3)
        .unwrap();
    assert_eq!(running.version, 1);
    let conflict = state.transition(
        &fence,
        &id,
        0,
        StageState::Failed,
        StageOutcome::Error("x".into()),
        4,
    );
    assert!(matches!(
        conflict,
        Err(RunStateError::Conflict {
            expected: 0,
            actual: 1,
            ..
        })
    ));

    let product = digest("product");
    let done = state
        .transition(
            &fence,
            &id,
            1,
            StageState::Completed,
            StageOutcome::Product(product.clone()),
            5,
        )
        .unwrap();
    assert_eq!(done.product, Some(product));
    assert_eq!(state.get(&id).unwrap().unwrap(), done);
    assert_eq!(state.list().unwrap().len(), 1);
}

#[test]
fn slots_are_ensured_idempotently_and_finish_once() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("alpha", 10, 0).unwrap();
    let tasks = vec!["t1".to_string(), "t2".to_string()];
    let stage = Digest::of(b"stage");
    assert_eq!(
        state
            .ensure_slots(&fence, &stage, "pass-a", &tasks, 2, 1)
            .unwrap(),
        4
    );
    assert_eq!(
        state
            .ensure_slots(&fence, &stage, "pass-a", &tasks, 2, 2)
            .unwrap(),
        0
    );
    assert_eq!(state.list_slots("pass-a").unwrap().len(), 4);
    assert_eq!(state.slot_namespaces(&stage).unwrap(), ["pass-a"]);

    let attempt = state
        .claim_next(&fence, "pass-a", r#"{"pid":7}"#, 3)
        .unwrap()
        .unwrap();
    assert_eq!(attempt.slot, SlotKey::new("pass-a", "t1", 0));
    assert_eq!(attempt.state, AttemptState::Launched);
    let slot = state.slot(&attempt.slot).unwrap().unwrap();
    assert_eq!(slot.state, SlotState::Running);

    let trial = digest("trial");
    state
        .record_attempt(
            &fence,
            attempt.id,
            AttemptState::Succeeded,
            Some(trial.clone()),
            4,
        )
        .unwrap();
    // A failed attempt returns the slot; the slot's every attempt is kept.
    let retry_slot = SlotKey::new("pass-a", "t1", 1);
    let failed = state
        .claim_next(&fence, "pass-a", "{}", 4)
        .unwrap()
        .unwrap();
    assert_eq!(failed.slot, retry_slot);
    state
        .record_attempt(&fence, failed.id, AttemptState::Failed, None, 4)
        .unwrap();
    let again = state
        .claim_next(&fence, "pass-a", "{}", 4)
        .unwrap()
        .unwrap();
    assert_eq!(again.slot, retry_slot);
    let ids: Vec<_> = state
        .attempts(&retry_slot)
        .unwrap()
        .iter()
        .map(|a| a.id)
        .collect();
    assert_eq!(ids, [failed.id, again.id]);
    state.finish_slot(&fence, &attempt.slot, &trial, 5).unwrap();
    state.finish_slot(&fence, &attempt.slot, &trial, 6).unwrap();
    let other = state.finish_slot(&fence, &attempt.slot, &digest("other"), 7);
    assert!(matches!(other, Err(RunStateError::SlotFinished { .. })));
    assert_eq!(
        state.slot(&attempt.slot).unwrap().unwrap().trial,
        Some(trial)
    );
}

#[test]
fn unfinished_attempts_are_listed_after_reopen_and_events_are_appended() {
    let dir = tempfile::tempdir().unwrap();
    let key;
    {
        let state = RunState::open(dir.path()).unwrap();
        let fence = state.acquire("alpha", 10, 0).unwrap();
        state
            .ensure_slots(&fence, &Digest::of(b"stage"), "p", &["t".to_string()], 1, 1)
            .unwrap();
        let attempt = state
            .claim_next(&fence, "p", r#"{"container":"c1"}"#, 2)
            .unwrap()
            .unwrap();
        key = attempt.slot.clone();
        state
            .record_attempt(&fence, attempt.id, AttemptState::Running, None, 3)
            .unwrap();
    }
    let state = RunState::open(dir.path()).unwrap();
    let unfinished = state.unfinished_attempts().unwrap();
    assert_eq!(unfinished.len(), 1);
    assert_eq!(unfinished[0].slot, key);
    assert_eq!(unfinished[0].backend, r#"{"container":"c1"}"#);

    let log = std::fs::read_to_string(dir.path().join("state/events.jsonl")).unwrap();
    let lines: Vec<serde_json::Value> = log
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(lines.len() >= 4, "lease, slots, claim and attempt events");
    assert!(lines
        .iter()
        .all(|l| l.get("kind").is_some() && l.get("at").is_some()));
}

#[test]
fn a_released_lease_is_taken_at_once_and_a_dead_holders_is_taken_over() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let first = state.acquire("alpha", 600, 10).unwrap();
    state.release(&first, 11).unwrap();
    let second = state.acquire("beta", 600, 11).unwrap();
    assert!(second.token > first.token);
    // beta is gone (its caller knows); gamma takes over before the expiry.
    let third = state.take_over("gamma", "beta", 600, 12).unwrap();
    assert!(third.token > second.token);
    assert!(matches!(
        state.take_over("delta", "beta", 600, 13),
        Err(RunStateError::LeaseHeld { .. })
    ));
    assert!(matches!(
        state.release(&second, 14),
        Err(RunStateError::StaleFence { .. })
    ));
}

/// A holder renews its lease through its fence: the expiry moves and the
/// token stays, even once the lease has lapsed while no one took it; a
/// holder whose lease another controller took cannot renew it back.
#[test]
fn a_lease_is_renewed_through_its_fence_and_never_after_another_took_it() {
    let dir = tempfile::tempdir().unwrap();
    let first = RunState::open(dir.path()).unwrap();
    let second = RunState::open(dir.path()).unwrap();

    let fence = first.acquire("alpha", 10, 100).unwrap();
    first.renew(&fence, 10, 108).unwrap();
    assert!(matches!(
        second.acquire("beta", 10, 115),
        Err(RunStateError::LeaseHeld {
            expires_at: 118,
            ..
        })
    ));
    // Lapsed, but no one took it: the holder keeps it, with its token.
    first.renew(&fence, 10, 130).unwrap();
    first
        .upsert_pending(&fence, &digest("s"), "s", "train", 131)
        .unwrap();

    let taken = second.acquire("beta", 10, 200).unwrap();
    assert!(matches!(
        first.renew(&fence, 10, 201),
        Err(RunStateError::StaleFence { .. })
    ));
    second.renew(&taken, 10, 205).unwrap();
}

#[test]
fn opening_an_existing_run_state_does_not_wait_for_the_write_lock() {
    // The heartbeat and every status read open the run state while the
    // controller writes it; an open that wrote (a commit, a disk sync) would
    // queue behind each writer for nothing, so a reopen only reads.
    let dir = tempfile::tempdir().unwrap();
    drop(RunState::open(dir.path()).unwrap());
    let writer = rusqlite::Connection::open(dir.path().join(DB_FILE)).unwrap();
    writer.execute_batch("BEGIN IMMEDIATE").unwrap();
    let (opened, done) = std::sync::mpsc::channel();
    let root = dir.path().to_path_buf();
    std::thread::spawn(move || {
        let _ = opened.send(RunState::open(&root).map(|_| ()));
    });
    let outcome = done
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("the open waited for the write lock");
    outcome.unwrap();
    writer.execute_batch("COMMIT").unwrap();
}

/// A reader that is not the controller opens the run state read-only: a run
/// without state yet gains none, and the lease is read as it stands, the
/// database left byte for byte as the controller wrote it.
#[test]
fn the_run_state_is_read_without_creating_or_writing_anything() {
    let dir = tempfile::tempdir().unwrap();
    assert!(RunState::open_read_only(dir.path()).unwrap().is_none());
    assert!(
        !dir.path().join("state").exists(),
        "reading a run with no state created none"
    );

    let controller = RunState::open(dir.path()).unwrap();
    let fence = controller.acquire("alpha", 10, 100).unwrap();
    controller
        .upsert_pending(&fence, &digest("s"), "s", "train", 101)
        .unwrap();
    drop(controller);
    let before = std::fs::read(dir.path().join(DB_FILE)).unwrap();

    let reader = RunState::open_read_only(dir.path()).unwrap().unwrap();
    let lease = reader.lease().unwrap().unwrap();
    assert_eq!(
        (lease.owner.as_str(), lease.token, lease.expires_at),
        ("alpha", fence.token, 110)
    );
    assert_eq!(reader.list().unwrap().len(), 1);
    assert!(
        reader.acquire("beta", 10, 200).is_err(),
        "a read-only reader cannot take the lease"
    );
    drop(reader);
    assert_eq!(std::fs::read(dir.path().join(DB_FILE)).unwrap(), before);
}

/// The event line is appended after the commit: a disk that is full when it
/// is written (or a controller killed before it) loses the line, never the
/// change, and the run state read afterwards says what was committed.
#[test]
fn a_change_whose_event_line_was_lost_is_still_the_runs_state() {
    let dir = tempfile::tempdir().unwrap();
    let state = RunState::open(dir.path()).unwrap();
    let fence = state.acquire("alpha", 10, 100).unwrap();
    let stage = digest("s");
    let pending = state
        .upsert_pending(&fence, &stage, "s", "train", 101)
        .unwrap();
    let events = dir.path().join(EVENTS_FILE);
    let trail = std::fs::read_to_string(&events).unwrap();
    std::fs::remove_file(&events).unwrap();
    std::os::unix::fs::symlink("/dev/full", &events).unwrap();
    let refused = state.transition(
        &fence,
        &stage,
        pending.version,
        StageState::Running,
        StageOutcome::None,
        102,
    );
    assert!(
        matches!(&refused, Err(RunStateError::Io { .. })),
        "the lost line is reported: {refused:?}"
    );
    drop(state);
    std::fs::remove_file(&events).unwrap();
    std::fs::write(&events, &trail).unwrap();
    let reader = RunState::open_read_only(dir.path()).unwrap().unwrap();
    assert_eq!(
        reader.get(&stage).unwrap().unwrap().state,
        StageState::Running,
        "the change is committed though its line is missing"
    );
    assert!(!std::fs::read_to_string(&events)
        .unwrap()
        .contains("stage.transition"));
}
