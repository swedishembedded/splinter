// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: the counterfactual verbs of `splinter trajectories` on the demo
//! project. A failed trial is branched at a message (made without a run,
//! listed, compared before it ran, refused as training material), then
//! branched and run in this process on a stand-in execution worker whose
//! attempt the verifier passes: compared side by side, chosen to train. A
//! transformation that needs a written message is refused without one, a
//! batch of alternative solutions over a filter is made once and not again,
//! and the recorded run is left as it was.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use splinter_app::demo;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint};

/// A stand-in execution worker: answers its version, and makes each
/// attempt of a batch that continues a conversation (a counterfactual's
/// run) a verified success, and every other a failure, each recording
/// `TRAJECTORY`. A fork computes its attempt stages again on it, since the
/// worker is not the one the demo's attempts were made with.
const PASSING_WORKER: &str = r#"#!/bin/sh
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
  name=cf-$n
  dir="$out/harbor/job/$name"
  mkdir -p "$dir/agent" "$out/attempts/cf"
  reward=0.0
  printf '%s' "$spec" | grep -q '"continuation":{' && reward=1.0
  result='{"trial_name":"'$name'","task_name":"vim/train-001-first","verifier_result":{"rewards":{"reward":'$reward'}},"exception_info":null}'
  printf '%s\n' "$result" > "$dir/result.json"
  cp 'TRAJECTORY' "$dir/agent/trajectory.json"
  printf '{"schema":"splinter.attempt/1","slot":%s,"attempt":0,"evidence":{"result":%s},"native_dir":"harbor/job/%s","native_files":["harbor/job/%s/result.json"],"trace":"harbor/job/%s/agent/trajectory.json","agent_version":"stand-in 1"}\n' \
    "$slot" "$result" "$name" "$name" "$name" > "$out/attempts/cf/$n.json"
  n=$((n+1))
done < "$specs"
"#;

/// `splinter --json args...` in `root` with `home` as the home directory:
/// its exit code and stdout as JSON.
fn json(root: &Path, home: &Path, args: &[&str]) -> (i32, Value) {
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .arg("--json")
        .args(args)
        .env_clear()
        .env("HOME", home)
        .current_dir(root)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "{args:?} printed no JSON ({e}): {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (output.status.code().unwrap_or(-1), value)
}

/// Every file of `dir` with its bytes, in order.
fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                all.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    all.sort();
    all
}

#[test]
fn a_failed_trial_is_branched_run_compared_chosen_and_batched_from_the_command_line() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let trajectory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../factory/tests/it/fixtures/sven-trial/agent/trajectory.json");
    let worker = dir.path().join("worker.sh");
    std::fs::write(
        &worker,
        PASSING_WORKER.replace("TRAJECTORY", &trajectory.display().to_string()),
    )
    .unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let run = |args: &[&str]| json(&root, &home, args);
    let recorded = files(&root.join(demo::RUN));
    // The demo's failed student attempt: a request (1), two actions (2 and
    // 4, each answered in the step after it), a final reply (6).
    let trial = ["--stage", "local", "--slot", "local/train/001-first/2"];
    let with = |verb: &[&str], rest: &[&str]| -> Vec<String> {
        [verb, &[demo::RUN], &trial[..], rest]
            .concat()
            .into_iter()
            .map(str::to_owned)
            .collect()
    };
    let call = |args: Vec<String>| {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        run(&args)
    };

    let (code, made) = call(with(
        &["trajectories", "branch"],
        &["--step", "4", "--reason", "the second action", "--no-run"],
    ));
    assert_eq!(code, 0, "{made}");
    let id = made["id"].as_str().unwrap().to_owned();
    assert_eq!(made["evidence"], "unverified-synthetic");
    assert_eq!(made["derived"]["counterfactual"]["branch_point"], 4);
    let (code, listed) = call(with(&["trajectories", "counterfactuals"], &[]));
    assert_eq!(code, 0, "{listed}");
    assert_eq!(listed.as_array().unwrap().len(), 1);
    let (code, compared) = run(&["trajectories", "compare", &id]);
    assert_eq!(code, 0, "{compared}");
    assert_eq!(compared["original"]["verification"], "failed");
    assert!(compared["derived"].is_null());
    let (code, refused) = run(&[
        "trajectories",
        "choose",
        &id,
        "--train",
        "derived",
        "--reason",
        "spec",
    ]);
    assert_ne!(code, 0, "{refused}");
    assert_eq!(refused["refused"], true);
    // A written action is the person's or the teacher's to write.
    let (code, refused) = call(with(
        &["trajectories", "transform"],
        &[
            "--kind",
            "correct-action",
            "--step",
            "4",
            "--reason",
            "spec",
            "--no-run",
        ],
    ));
    assert_ne!(code, 0, "{refused}");

    // Branched and run here: the stand-in worker's attempt passes.
    let out = root.join("runs/vim-branch");
    let (code, ran) = call(
        [
            &["--harbor-worker", worker.to_str().unwrap()][..],
            &with(
                &["trajectories", "branch"],
                &[
                    "--step",
                    "2",
                    "--reason",
                    "the first action",
                    "--seed",
                    "3",
                    "--out",
                    out.to_str().unwrap(),
                ],
            )
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ]
        .concat()
        .into_iter()
        .map(str::to_owned)
        .collect(),
    );
    assert_eq!(code, 0, "{ran}");
    assert_eq!(ran["passed"], true, "{ran}");
    let ran_id = ran["derived"].as_str().unwrap().to_owned();
    let (_, compared) = run(&["trajectories", "compare", &ran_id]);
    assert_eq!(compared["derived"]["verification"], "passed", "{compared}");
    assert_eq!(compared["evidence"], "verified-derived");
    let (code, chosen) = run(&[
        "trajectories",
        "choose",
        &ran_id,
        "--train",
        "derived",
        "--reason",
        "the branch solved it",
    ]);
    assert_eq!(code, 0, "{chosen}");
    assert_eq!(chosen["trains"], "derived");

    // A teacher's correction of the failed step, held to the step before
    // it and run here: its guidance is the continuation's turn.
    let teacher = ScriptedEndpoint::start(vec![Card::base("deepseek/deepseek-v4.1-flash")])
        .without_key()
        .with_reply(|seen| {
            let keep = seen
                .last_user
                .split("Answer with keep_through ")
                .nth(1)
                .and_then(|t| t.split_whitespace().next())
                .unwrap_or("0")
                .to_owned();
            format!(r#"{{"keep_through": {keep}, "guidance": "Move to the o first."}}"#)
        });
    let config = home.join(".config/splinter/config.yaml");
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(
        &config,
        format!(
            "connections:\n  hosted: {{ protocol: openai, url: \"{}\" }}\n",
            teacher.url()
        ),
    )
    .unwrap();
    let corrected_out = root.join("runs/vim-corrected-step");
    let (code, corrected) = call(
        [
            &["--harbor-worker", worker.to_str().unwrap()][..],
            &with(
                &["trajectories", "correct"],
                &[
                    "--step",
                    "2",
                    "--teacher",
                    "teacher",
                    "--reason",
                    "a teacher's correction",
                    "--seed",
                    "4",
                    "--out",
                    corrected_out.to_str().unwrap(),
                ],
            )
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ]
        .concat()
        .into_iter()
        .map(str::to_owned)
        .collect(),
    );
    assert_eq!(code, 0, "{corrected}");
    assert_eq!(corrected["passed"], true, "{corrected}");
    assert!(
        teacher
            .seen()
            .iter()
            .any(|r| r.last_user.contains("keep_through 1")),
        "the teacher is held to the step before the failed one"
    );

    // A batch of alternative solutions over the failed attempts, made once.
    let batch = [
        "trajectories",
        "batch",
        "--apply",
        "alternative-solution",
        "--reason",
        "solve each again",
        "--filter",
        "verification=failed task=train/001-first",
        "--concurrency",
        "2",
    ];
    let (code, first) = run(&batch);
    assert_eq!(code, 0, "{first}");
    let stored = first["report"]["stored"].as_u64().unwrap();
    assert!(stored >= 1, "{first}");
    let (code, again) = run(&batch);
    assert_eq!(code, 0, "{again}");
    assert_eq!(again["report"]["stored"], 0);
    assert!(again["report"]["plan"]["pending"]
        .as_array()
        .unwrap()
        .is_empty());
    let (code, proposals) = run(&["trajectories", "proposals"]);
    assert_eq!(code, 0, "{proposals}");
    assert!(proposals.as_array().unwrap().is_empty());

    assert_eq!(
        files(&root.join(demo::RUN)),
        recorded,
        "the recorded run is left as it was"
    );
}
