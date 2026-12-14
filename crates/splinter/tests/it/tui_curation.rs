// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: curation in the real workbench on a pseudo-terminal. A decision
//! model (a live stand-in endpoint) proposed about the demo run's
//! trajectories; the person opens the review queue (`u`), inspects a
//! proposal beside its trajectory, accepts one as it stands (`K`), changes
//! another's disposition in the verdict's form and records it, and sees the
//! group counts move from needing a person to approved.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::process::Command;
use std::time::Duration;

use serde_json::{json, Value};
use splinter_app::demo;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, Seen, SCRIPTED_KEY};

use crate::pty::Session;

const POLICY: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
model: curator
calibration: { min_labelled: 20, max_false_acceptance: 0.2, max_false_rejection: 0.3, min_admission_agreement: 0.7 }
";

/// The id of the second message of the trajectory asked about.
fn second_message(seen: &Seen) -> String {
    let text = &seen.last_user;
    let end = text.rfind("#2\"").expect("the input names its messages") + 2;
    let start = text[..end].rfind('"').unwrap() + 1;
    text[start..end].to_owned()
}

const DOWN: &[u8] = b"\x1b[B";
const RIGHT: &[u8] = b"\x1b[C";
const END: &[u8] = b"\x1b[F";
const DELETE: &[u8] = b"\x1b[3~";
const BACKSPACE: &[u8] = b"\x7f";

#[test]
fn a_proposal_is_inspected_changed_and_accepted_and_the_group_counts_move() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let root = project.root.clone();
    std::fs::create_dir_all(root.join("policies")).unwrap();
    std::fs::write(root.join("policies/vim-sft.yaml"), POLICY).unwrap();
    let endpoint = ScriptedEndpoint::start(vec![Card::base("Qwen/Qwen3-4B")]).with_reply(|seen| {
        json!({
            "admission": {"decision": "approve", "objectives": ["sft"]},
            "messages": [{"message": second_message(seen), "disposition": "context-only",
                          "reason": "its result was not used"}],
            "reason": "the verifier passed it",
            "needs_person": false,
        })
        .to_string()
    });
    std::fs::write(
        root.join("connections.yaml"),
        format!(
            "connections:\n  brain: {{ protocol: openai, url: \"{}\" }}\n",
            endpoint.url()
        ),
    )
    .unwrap();
    let key = dir.path().join("brain.key");
    std::fs::write(&key, SCRIPTED_KEY).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .current_dir(&root)
        .env_clear()
        .env("HOME", root.join(".home"))
        .arg("--state")
        .arg(root.join(".state"))
        .args(["--json", "--brain-endpoint", &endpoint.url()])
        .args(["--brain-key-file", key.to_str().unwrap()])
        .args([
            "curation",
            "propose",
            "--policy",
            "vim-sft",
            "--run",
            demo::RUN,
        ])
        .args(["--stage", "local"])
        .args(["--model", "brain:Qwen/Qwen3-4B"])
        .output()
        .unwrap();
    let ran: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "propose printed no JSON ({e}): {}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    let proposed = ran["stored"].as_u64().unwrap_or_else(|| panic!("{ran}"));
    assert!(proposed >= 2, "{ran}");

    let mut s = Session::launch_in(&root, &["tui"]);
    s.wait_for("splinter", Duration::from_secs(60));
    s.press(b"u");
    s.wait_for("Review queue of vim-sft", Duration::from_secs(30));
    s.wait_for(&format!("needs-person {proposed}"), Duration::from_secs(30));

    // The proposal beside its trajectory: its admission, the disposition
    // proposed for a message, why a person must review it.
    s.press(b"l");
    s.wait_for("Proposal for train/", Duration::from_secs(20));
    s.wait_for(
        "approve for sft: the verifier passed it",
        Duration::from_secs(20),
    );
    s.wait_for(
        "-> context-only (its result was not used)",
        Duration::from_secs(20),
    );
    s.wait_for("a person must review it", Duration::from_secs(20));

    // Accepted as it stands.
    s.press(b"K");
    s.wait_for("approved 1", Duration::from_secs(30));

    // Another changed in the verdict's form: the verdict to `change`, the
    // message's disposition to `supervise`.
    s.press(b"gg\r");
    s.wait_for("Curation of train/", Duration::from_secs(20));
    s.wait_for("disposition: context-only", Duration::from_secs(20));
    s.press(b"\t");
    for _ in 0..9 {
        s.press(RIGHT);
    }
    for _ in 0.."accept".len() {
        s.press(DELETE);
    }
    s.press(b"change");
    for _ in 0..9 {
        s.press(DOWN);
    }
    s.press(END);
    for _ in 0.."context-only".len() {
        s.press(BACKSPACE);
    }
    s.press(b"supervise");
    s.wait_for("writes the person's decision", Duration::from_secs(20));
    s.press(b"\t\r");
    s.wait_for("approved 2", Duration::from_secs(30));
    s.wait_for(
        &if proposed > 2 {
            format!("needs-person {}", proposed - 2)
        } else {
            "approved 2".to_owned()
        },
        Duration::from_secs(10),
    );
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());

    // The change was written through the annotation file.
    let annotations = std::fs::read_to_string(root.join("annotations/messages.jsonl")).unwrap();
    assert!(annotations.contains("\"supervise\""), "{annotations}");
}
