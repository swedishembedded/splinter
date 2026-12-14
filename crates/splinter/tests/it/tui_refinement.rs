// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: a recorded trajectory refined in the workbench, the way a person
//! does it, in a pseudo-terminal over the demo project. The person opens a
//! trial's conversation, keeps its failed action as context only and omits
//! a check the record does not need (each with a reason), inspects the
//! projected record with its token counts and loss mask, commits it,
//! replays it as a detached job on a stand-in execution worker whose
//! attempt the task's verifier passes, sees the replay verify it, and finds
//! the recorded run unchanged.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::pty::Session;

/// A stand-in execution worker: answers its version, and makes each
/// attempt of a batch a verified success that recorded `TRAJECTORY` (the
/// path is put in place of the word before it runs).
const REPLAYING_WORKER: &str = r#"#!/bin/sh
[ "$1" = --version ] && { echo stand-in 1; exit 0; }
[ "$1" = run ] || exit 3
while [ $# -gt 0 ]; do
  case "$1" in
    --specs) specs=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    *) shift ;;
  esac
done
n=0
while IFS= read -r spec; do
  slot=$(printf '%s' "$spec" | sed -n 's/.*"slot":\({[^}]*}\).*/\1/p')
  name=replay-$n
  dir="$out/harbor/job/$name"
  mkdir -p "$dir/agent" "$out/attempts/replay"
  result='{"trial_name":"'$name'","task_name":"vim/train-001-first","verifier_result":{"rewards":{"reward":1.0}},"exception_info":null}'
  printf '%s\n' "$result" > "$dir/result.json"
  cp 'TRAJECTORY' "$dir/agent/trajectory.json"
  printf '{"schema":"splinter.attempt/1","slot":%s,"attempt":0,"evidence":{"result":%s},"native_dir":"harbor/job/%s","native_files":["harbor/job/%s/result.json"],"trace":"harbor/job/%s/agent/trajectory.json","agent_version":"stand-in 1"}\n' \
    "$slot" "$result" "$name" "$name" "$name" > "$out/attempts/replay/$n.json"
  n=$((n+1))
done < "$specs"
"#;

/// Every file under `dir` with its bytes, in order.
fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap().flatten() {
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                pending.push(path);
            } else {
                all.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
            }
        }
    }
    all.sort();
    all
}

#[test]
fn a_failed_action_is_kept_as_context_a_check_omitted_the_record_replayed_and_verified() {
    let home = tempfile::tempdir().unwrap();
    let trajectory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../factory/tests/it/fixtures/sven-trial/agent/trajectory.json");
    let worker = home.path().join("worker.sh");
    std::fs::write(
        &worker,
        REPLAYING_WORKER.replace("TRAJECTORY", &trajectory.display().to_string()),
    )
    .unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let mut s = Session::launch_in(
        home.path(),
        &["--harbor-worker", worker.to_str().unwrap(), "tui", "--demo"],
    );
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));
    let start = String::from_utf8_lossy(&s.raw.lock().unwrap()).into_owned();
    let demo = start
        .lines()
        .find_map(|l| l.split("building the demo project in ").nth(1))
        .map(|d| PathBuf::from(d.trim()))
        .expect("the demo says where it is built");
    let recorded = files(&demo.join("runs/vim"));

    // A recorded trajectory: the finished run's first student attempt.
    s.press(b"G");
    s.wait_for("Stages of runs/vim", Duration::from_secs(10));
    s.press(b"lj\r");
    s.wait_for("Trials of local", Duration::from_secs(10));
    s.wait_for("train/001-first", Duration::from_secs(10));
    s.press(b"\r");
    s.wait_for(
        "Conversation of train/001-first#0.0",
        Duration::from_secs(10),
    );
    s.wait_for("refinement: original", Duration::from_secs(30));

    // Its failed action (step 2 replaced the character under the cursor)
    // kept as context only, with the reason.
    s.press(b"jX");
    s.wait_for("REASON", Duration::from_secs(10));
    s.press(b"replaced the wrong character\r");
    s.wait_for("step 2 set to context only", Duration::from_secs(30));
    s.wait_for("[context only]", Duration::from_secs(30));
    // A check that changed nothing (step 7) omitted.
    s.press(b"jjjjjD");
    s.wait_for("REASON", Duration::from_secs(10));
    s.press(b"a check the record does not need\r");
    s.wait_for("step 7 set to omit", Duration::from_secs(30));
    s.wait_for("[omit]", Duration::from_secs(30));

    // The projected record: its counts, its tokens (not counted without a
    // brain service, and why), its loss mask, and what it needs.
    s.press(b"P");
    s.wait_for("projected record of the draft", Duration::from_secs(30));
    s.wait_for("tokens: not counted", Duration::from_secs(10));
    s.wait_for("loss mask by message", Duration::from_secs(10));
    s.wait_for("evidence: unverified-synthetic", Duration::from_secs(10));
    s.wait_for("causal: step 7", Duration::from_secs(10));

    // Committed as a derived trajectory, then replayed as a detached job.
    s.press(b"W");
    s.wait_for("committed as", Duration::from_secs(30));
    s.wait_for(
        "projected record of the derived trajectory",
        Duration::from_secs(30),
    );
    s.press(b"@");
    s.wait_for("started as job", Duration::from_secs(30));
    // The replay passes the task's verifier: the record is verified.
    s.wait_for("evidence: verified-derived", Duration::from_secs(180));
    s.wait_for("passed", Duration::from_secs(10));

    // The original is unchanged.
    assert_eq!(
        files(&demo.join("runs/vim")),
        recorded,
        "the recorded run is left as it was"
    );
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
}
