// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions that hand a credential to an
// untrusted execution environment without it ever reaching a log, a product
// or a digest, for its clients. If your team needs expertise in secret
// handling for agent infrastructure, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a model binding carries its credential as a file. The `brain`
//! connection, which names none, is given the key Splinter holds for its
//! brain endpoints as a file only its owner can read, written for the length
//! of a batch beside nothing that outlives it; the key is never in a
//! specification, a log or a product. Another connection with no token gets
//! none, and the machine facts the worker needs reach it as arguments.

use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use splinter_core::factory::execution::ExecutionSpec;
use splinter_core::factory::worker::WorkerTools;
use splinter_factory::backend::credentials::Secret;
use splinter_factory::backend::{Batch, ExecutionBackend, HarborWorker};

const KEY: &str = "brain-key-9f3a1c";

fn spec(connection: &str, token_file: Option<&str>) -> ExecutionSpec {
    serde_json::from_value(serde_json::json!({
        "schema": "splinter.execution/1",
        "slot": {"pass": "local", "task": "train/001", "slot": 0},
        "attempt": 0,
        "task": {"id": "train/001", "name": "t/1", "digest": format!("blake3:{}", "a".repeat(64))},
        "task_dir": "tasks/train/001",
        "agent": {"name": "sven"},
        "model": {
            "connection": connection, "model": "m", "protocol": "openai",
            "url": "http://127.0.0.1:1/v1", "token_file": token_file,
        },
        "sandbox": {"provider": "auto"},
        "seed": 1,
    }))
    .unwrap()
}

/// A worker that, as `run`, records what it was given into `seen`: its
/// arguments, the specifications, and for each credential file they name its
/// mode and content; then ends having produced no attempt.
fn recording_worker(dir: &Path, seen: &Path) -> std::path::PathBuf {
    let program = dir.join("worker");
    std::fs::write(
        &program,
        format!(
            r#"#!/bin/bash
[ "$1" = --version ] && {{ echo recording 1; exit 0; }}
mkdir -p '{seen}'
printf '%s\n' "$@" > '{seen}/argv'
while [ $# -gt 0 ]; do [ "$1" = --specs ] && specs=$2; shift; done
cp "$specs" '{seen}/specs'
n=0
for file in $(grep -o '"token_file":"[^"]*"' "$specs" | cut -d'"' -f4); do
  n=$((n+1))
  stat -c %a "$file" > '{seen}'/mode.$n 2>/dev/null
  stat -c %a "$(dirname "$file")" > '{seen}'/directory-mode.$n 2>/dev/null
  cat "$file" > '{seen}'/content.$n 2>/dev/null
done
exit 0
"#,
            seen = seen.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    program
}

/// The worker at `program`. A script just written can be refused with "text
/// file busy" while another test's fork still holds the descriptor it was
/// written through; that ends within moments, so the start is tried again.
fn started(program: std::path::PathBuf) -> HarborWorker {
    for _ in 0..50 {
        match HarborWorker::new(&program) {
            Err(e) if e.to_string().contains("Text file busy") => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            started => return started.unwrap(),
        }
    }
    HarborWorker::new(&program).unwrap()
}

struct Ran {
    out: std::path::PathBuf,
    seen: std::path::PathBuf,
    _dir: tempfile::TempDir,
}

fn run(worker: impl FnOnce(HarborWorker) -> HarborWorker, specs: &[ExecutionSpec]) -> Ran {
    let dir = tempfile::tempdir().unwrap();
    let seen = dir.path().join("seen");
    let backend = worker(started(recording_worker(dir.path(), &seen)));
    let out = dir.path().join("out");
    backend
        .execute(Batch {
            specs,
            tasks: dir.path(),
            files: dir.path(),
            out: &out,
            concurrency: 1,
            machine_mounts: &std::collections::BTreeMap::new(),
        })
        .unwrap();
    Ran {
        out,
        seen,
        _dir: dir,
    }
}

fn every_file(root: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            if entry.path().is_dir() {
                stack.push(entry.path());
            } else {
                found.push(entry.path());
            }
        }
    }
    found
}

#[test]
fn a_brain_model_is_asked_with_the_key_splinter_holds_from_a_private_file_that_is_gone_after_the_batch(
) {
    let ran = run(
        |worker| worker.with_brain_key(Secret::new(KEY)),
        &[spec("brain", None)],
    );
    let read = |name: &str| std::fs::read_to_string(ran.seen.join(name)).unwrap();
    assert_eq!(
        read("content.1").trim(),
        KEY,
        "the worker could read the key"
    );
    assert_eq!(read("mode.1").trim(), "600", "only its owner reads it");
    assert_eq!(read("directory-mode.1").trim(), "700");
    assert!(
        !read("specs").contains(KEY),
        "the specification names the file, never the key"
    );
    for file in every_file(&ran.out) {
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        assert!(!text.contains(KEY), "{} holds the key", file.display());
    }
    assert!(
        every_file(&ran.out)
            .iter()
            .all(|f| !f.to_string_lossy().contains("credentials")),
        "the credential files end with the batch"
    );
}

#[test]
fn a_connection_that_names_its_credential_file_keeps_it_and_one_that_names_none_is_asked_without() {
    let ran = run(
        |worker| worker.with_brain_key(Secret::new(KEY)),
        &[spec("hosted", Some("/etc/keys/hosted.key")), {
            let mut other = spec("hosted", None);
            other.slot.slot = 1;
            other
        }],
    );
    let specs = std::fs::read_to_string(ran.seen.join("specs")).unwrap();
    let models: Vec<serde_json::Value> = specs
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["model"].clone())
        .collect();
    assert_eq!(models[0]["token_file"], "/etc/keys/hosted.key");
    assert_eq!(
        models[1]["token_file"],
        serde_json::Value::Null,
        "the brain key is not sent to another connection"
    );
    assert!(!specs.contains(KEY));
}

#[test]
fn a_brain_model_with_no_key_held_is_asked_without_one() {
    let ran = run(|worker| worker, &[spec("brain", None)]);
    let specs = std::fs::read_to_string(ran.seen.join("specs")).unwrap();
    assert!(specs.contains("\"token_file\":null"), "{specs}");
    assert!(
        !ran.seen.join("content.1").exists(),
        "no credential file was written"
    );
}

#[test]
fn the_machine_the_worker_runs_on_is_told_on_its_command_line() {
    let ran = run(
        |worker| {
            worker.with_tools(WorkerTools {
                sven: Some("/usr/libexec/sven".into()),
                gateway_host: Some("10.1.2.3".into()),
                ..WorkerTools::default()
            })
        },
        &[spec("hosted", None)],
    );
    let argv = std::fs::read_to_string(ran.seen.join("argv")).unwrap();
    let words: Vec<&str> = argv.lines().collect();
    for pair in [
        ["--sven-bin", "/usr/libexec/sven"],
        ["--gateway-host", "10.1.2.3"],
    ] {
        assert!(
            words.windows(2).any(|w| w == pair),
            "{pair:?} missing from {words:?}"
        );
    }
}
