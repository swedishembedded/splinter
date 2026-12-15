// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: counterfactuals made in the workbench's message editor, the way a
//! person makes them, in a pseudo-terminal over the demo project. The
//! person opens the demo's failed student attempt, branches it at its
//! first action and has a scripted teacher write a correction there, each
//! with a reason; both run as detached jobs on a stand-in execution worker
//! whose attempts the task's verifier passes, and the projected record
//! lists them verified. A model's proposal is asked for, accepted and run.
//! The person compares the latest counterfactual (the accepted proposal's)
//! with the original side by side, chooses its derived execution to train,
//! writes a corrected action in the editor over the selected message (the
//! recorded one prefilled, checked, saved) and has it run, and finds the
//! recorded run unchanged.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::time::Duration;

use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint};

use crate::pty::Session;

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

const GUIDANCE: &str = "Move to the o before you replace it, then read the file back.";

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

/// The message id of step `step` the request text names.
fn message(text: &str, step: u64) -> Option<String> {
    let end = text.find(&format!("#{step}\""))?;
    let start = text[..end].rfind('"')? + 1;
    Some(text[start..end + format!("#{step}").len()].to_owned())
}

/// The scripted hosted models: the teacher keeps the step its instruction
/// names and writes [`GUIDANCE`]; the proposer proposes an injected fault
/// at the trajectory's first action.
fn reply(last_user: &str) -> String {
    if let Some(at) = last_user.find("Answer with keep_through ") {
        let keep: String = last_user[at + 25..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        return serde_json::json!({ "keep_through": keep.parse::<u64>().unwrap_or(0), "guidance": GUIDANCE })
            .to_string();
    }
    let at = message(last_user, 2).unwrap_or_default();
    serde_json::json!({ "transformations": [{
        "kind": "inject-fault", "messages": [at],
        "reason": "show how it recovers when the edit fails" }] })
    .to_string()
}

#[test]
fn a_failed_attempt_is_branched_corrected_proposed_compared_and_chosen_in_the_editor() {
    let home = tempfile::tempdir().unwrap();
    let trajectory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../factory/tests/it/fixtures/sven-trial/agent/trajectory.json");
    let worker = home.path().join("worker.sh");
    std::fs::write(
        &worker,
        PASSING_WORKER.replace("TRAJECTORY", &trajectory.display().to_string()),
    )
    .unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let hosted = ScriptedEndpoint::start(vec![
        Card::base("deepseek/deepseek-v4.1-flash"),
        Card::base("org/proposer"),
    ])
    .without_key()
    .with_reply(|seen| reply(&seen.last_user));
    let config = home.path().join(".home/.config/splinter/config.yaml");
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(
        &config,
        format!(
            "connections:\n  hosted: {{ protocol: openai, url: \"{}\" }}\n",
            hosted.url()
        ),
    )
    .unwrap();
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

    // The demo's failed student attempt: its third slot.
    s.press(b"G");
    s.wait_for("Stages of runs/vim", Duration::from_secs(10));
    s.press(b"lj\r");
    s.wait_for("Trials of local", Duration::from_secs(10));
    s.wait_for("train/001-first", Duration::from_secs(10));
    s.press(b"jj\r");
    s.wait_for(
        "Conversation of train/001-first#2.0",
        Duration::from_secs(10),
    );
    s.wait_for("refinement: original", Duration::from_secs(30));

    // Branched at its first action, with the reason.
    s.press(b"j>");
    s.wait_for("REASON", Duration::from_secs(10));
    s.press(b"go on again from the first action\r");
    s.wait_for("branch made as", Duration::from_secs(30));
    // A teacher's correction of the same step.
    s.press(b"!");
    s.wait_for("REASON", Duration::from_secs(10));
    s.press(b"a teacher's correction\r");
    s.wait_for("generate-correction made as", Duration::from_secs(30));

    // Both run and pass the verifier; the projected record lists them, a
    // run that passed before its evidence (verified derived).
    s.press(b"P");
    s.wait_for("counterfactual", Duration::from_secs(30));
    s.wait_for_line(
        "generate-correction at step 1",
        "passed",
        Duration::from_secs(240),
    );
    s.wait_for_line("branch at step 2", "passed", Duration::from_secs(240));
    assert!(
        hosted
            .seen()
            .iter()
            .any(|r| r.last_user.contains("keep_through 1")),
        "the teacher was held to the step before the failed one"
    );

    // A model's proposal, accepted and run.
    s.press(b":propose-transforms hosted:org/proposer\r");
    s.wait_for("proposals asked", Duration::from_secs(30));
    s.wait_for("inject-fault at [2]", Duration::from_secs(240));
    s.press(b":accept-transform\r");
    s.wait_for("accepted proposal", Duration::from_secs(30));
    s.wait_for_line("inject-fault at step 2", "passed", Duration::from_secs(240));

    // The latest counterfactual beside the original, then chosen to train.
    s.press(b"P");
    s.press(b":cf-compare\r");
    s.wait_for("beside its source", Duration::from_secs(30));
    s.wait_for("original: local", Duration::from_secs(10));
    s.wait_for("derived: ", Duration::from_secs(10));
    // Esc closes the comparison; the next key waits for the conversation,
    // so the terminal never reads the two as one escape sequence.
    s.press(b"\x1b");
    s.wait_gone("original: local", Duration::from_secs(10));
    s.wait_for("refinement: original", Duration::from_secs(10));
    s.press(b":train derived the correction solved it\r");
    s.wait_for("derived trains", Duration::from_secs(30));

    // A corrected action written over the selected message in the editor:
    // prefilled with the recorded one, checked as the SDK checks it, and
    // saved as a counterfactual whose run is a detached job.
    s.press(b":transform correct-action the edit used the wrong key\r");
    s.wait_for("correct-action at step 2", Duration::from_secs(30));
    s.wait_for("starts its run as a detached job", Duration::from_secs(30));
    s.press(b"\t\t\r");
    s.wait_for("correct-action made as", Duration::from_secs(30));
    s.press(b"P");
    s.wait_for_line(
        "correct-action at step 2",
        "passed",
        Duration::from_secs(240),
    );

    assert_eq!(
        files(&demo.join("runs/vim")),
        recorded,
        "the recorded run is left as it was"
    );
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
}
