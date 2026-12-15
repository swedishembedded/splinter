// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent experiments whose execution worker
// can die mid-attempt without an attempt ever being taken for a success,
// for its clients. If your team needs expertise in resilient agent
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the execution worker killed in the middle of its attempts, while
//! the controller lives. The worker is a real process (a stand-in for the
//! Harbor worker) that records each attempt's live session as the worker
//! does, before the agent starts, and is then killed by a signal.
//!
//! * The run stops with the worker's death named, the signal with it; no
//!   attempt of the batch is recorded, so none is a success.
//! * The live records the worker left say the attempts are unfinished,
//!   their sessions gone with the worker (nothing serves them).
//! * Run again, the lost attempts are attempted again, each slot once, and
//!   the run completes.

#![allow(clippy::unwrap_used)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use splinter_core::factory::product::TrialResult;
use splinter_factory::backend::HarborWorker;
use splinter_factory::live;
use splinter_factory::run::{controller_owner, Factory, Services};
use splinter_factory::view::trials_of;

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, DATASET, RECIPE};

/// A worker that records a live session for each attempt it is given, as
/// the Harbor worker does before an agent starts, and is then killed.
fn dying_worker(dir: &Path) -> PathBuf {
    let program = dir.join("worker");
    std::fs::write(
        &program,
        r#"#!/bin/bash
[ "$1" = --version ] && { echo stand-in 1; exit 0; }
while [ $# -gt 0 ]; do case "$1" in --specs) specs=$2;; --out) out=$2;; esac; shift; done
python3 -I - "$specs" "$out" <<'PY'
import json, os, sys
specs, out = sys.argv[1], sys.argv[2]
for n, line in enumerate(open(specs)):
    spec = json.loads(line)
    agent = os.path.join(out, "harbor", "job", f"t{n}__1", "agent")
    os.makedirs(agent, exist_ok=True)
    with open(os.path.join(agent, "live.json"), "w") as f:
        json.dump({"schema": "splinter.live/1", "slot": spec["slot"], "attempt": spec["attempt"],
                   "started_at": "2026-12-14T10:00:00Z", "identity": {"agent": "sven"},
                   "session_id": f"s-{n}", "socket": os.path.join(out, f"live-{n}.sock")}, f)
PY
kill -9 $$
"#,
    )
    .unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    program
}

#[test]
fn a_worker_killed_mid_attempt_records_no_success_leaves_its_attempts_gone_and_a_resume_runs_them_once(
) {
    let repo = Repo::new();
    let resolved = resolved(&repo, RECIPE.split(DATASET).next().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path().join("run");
    let worker = HarborWorker::new(dying_worker(dir.path())).unwrap();
    let trainer = FakeTrainer::default();
    let services = Services {
        withdrawals: None,
        backend: &worker,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let stopped = Factory::open(&resolved, &run_dir, services, &controller_owner("host"))
        .unwrap()
        .run()
        .unwrap_err()
        .to_string();
    assert!(
        stopped.contains("signal: 9") || stopped.contains("SIGKILL"),
        "the worker's death is named: {stopped}"
    );
    assert!(
        trials_of(&run_dir.join("local")).map_or(true, |t| t.is_empty()),
        "no attempt of the killed batch is recorded"
    );

    let left = live::attempts(&run_dir);
    assert!(!left.is_empty(), "the worker recorded its attempts live");
    for attempt in &left {
        assert!(!attempt.finished, "{}: not finished", attempt.name());
        let socket = attempt.socket.as_ref().unwrap();
        assert!(!socket.exists(), "{}: nothing serves it", attempt.name());
    }

    let backend = FakeBackend::with(Outcome::Pass);
    run(&resolved, &run_dir, &backend, &trainer).unwrap();
    let mut slots: Vec<_> = backend
        .executed()
        .into_iter()
        .filter(|s| s.slot.pass == "local")
        .map(|s| (s.task.id.clone(), s.slot.slot))
        .collect();
    let attempted = slots.len();
    slots.sort();
    slots.dedup();
    assert_eq!(
        attempted,
        slots.len(),
        "each lost slot attempted again once"
    );
    let trials = trials_of(&run_dir.join("local")).unwrap();
    assert_eq!(trials.len(), slots.len());
    assert!(trials.iter().all(TrialResult::verified_success));
}
