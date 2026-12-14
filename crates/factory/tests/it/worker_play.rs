// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent training data that people shape by
// working alongside the agent, for its clients. If your team needs
// expertise in human-in-the-loop agent training, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a played session's worker runs in its caller's process group, the
//! terminal's foreground one, so the person's terminal is its to read and
//! to put in raw mode; a worker put in a group of its own would be stopped
//! by the terminal the moment it read from it.

use std::os::unix::fs::PermissionsExt;

use splinter_core::factory::execution::ExecutionSpec;
use splinter_factory::backend::{Batch, ExecutionBackend, HarborWorker};

/// The process group of the process `pid`, as `/proc` says.
fn group_of(pid: &str) -> String {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    // The name in parentheses may hold spaces; the group is the third field
    // after it.
    let after = &stat[stat.rfind(')').unwrap() + 2..];
    after.split(' ').nth(2).unwrap().to_owned()
}

#[test]
fn a_played_session_runs_in_its_callers_process_group() {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("worker");
    std::fs::write(
        &program,
        r#"#!/bin/sh
[ "$1" = --version ] && { echo playing 1; exit 0; }
while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
mkdir -p "$out/attempts/played/t"
cut -d' ' -f5 /proc/$$/stat > "$out/group"
printf '{"schema":"splinter.attempt/1","slot":{"pass":"played","task":"t","slot":0},"attempt":0,"evidence":{"result":{}},"native_dir":"harbor/t"}\n' \
  > "$out/attempts/played/t/0-0.json"
"#,
    )
    .unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    let worker = HarborWorker::new(&program).unwrap();
    let spec: ExecutionSpec = serde_json::from_value(serde_json::json!({
        "schema": "splinter.execution/1",
        "slot": {"pass": "played", "task": "t", "slot": 0},
        "attempt": 0,
        "task": {"id": "t", "name": "t/1", "digest": format!("blake3:{}", "a".repeat(64))},
        "task_dir": "tasks/t",
        "agent": {"name": "sven"},
        "sandbox": {"provider": "auto"},
        "seed": 1,
    }))
    .unwrap();
    let out = dir.path().join("out");
    let report = worker
        .play(
            &spec,
            Batch {
                specs: std::slice::from_ref(&spec),
                tasks: dir.path(),
                files: dir.path(),
                out: &out,
                concurrency: 1,
                machine_mounts: &std::collections::BTreeMap::new(),
            },
            None,
        )
        .unwrap();
    assert_eq!(report.slot.pass, "played");
    let worker_group = std::fs::read_to_string(out.join("group")).unwrap();
    assert_eq!(worker_group.trim(), group_of("self"));
}
