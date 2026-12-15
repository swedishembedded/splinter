// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: `splinter trajectories` refines a recorded trajectory from the
//! command line: a disposition by step, refused where it cannot apply; the
//! draft previewed through the run's own dataset settings; committed as a
//! derived trajectory that previews as the draft did and validates; the run
//! it came from left as it was. Tokens are not counted and the record not
//! rendered without a brain service, and say so; with one, the record comes
//! rendered by its chat template with its per-token loss mask.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::process::Command;

use serde_json::Value;
use splinter_app::demo;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;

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
fn files(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap() {
            let path = entry.unwrap().path();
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
fn a_trajectory_is_refined_previewed_and_committed_from_the_command_line() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let run = |args: &[&str]| json(&root, &home, args);
    let before = files(&root.join(demo::RUN));

    let (code, trials) = run(&[
        "query",
        "trials",
        demo::RUN,
        "--stage",
        "local",
        "--filter",
        "grade=passed",
    ]);
    assert_eq!(code, 0, "{trials}");
    let key = &trials["items"][0]["trial"]["slot"];
    let slot = format!(
        "{}/{}/{}",
        key["pass"]
            .as_str()
            .unwrap_or_else(|| panic!("no passed trial: {trials}")),
        key["task"].as_str().unwrap(),
        key["slot"]
    );
    let trial = ["--stage", "local", "--slot", slot.as_str()];
    let (_, detail) = run(&[&["query", "trial", demo::RUN][..], &trial].concat());
    let steps = detail["trace"]["steps"]["items"].as_array().unwrap();
    let action = steps
        .iter()
        .find(|s| s["role"] == "agent" && !s["tool_calls"].as_array().unwrap().is_empty())
        .expect("an action");
    let step = action["step_id"].as_u64().unwrap().to_string();
    assert!(action["message_id"]
        .as_str()
        .unwrap()
        .ends_with(&format!("#{step}")));
    let request = steps.iter().find(|s| s["role"] == "user").unwrap()["step_id"]
        .as_u64()
        .unwrap()
        .to_string();

    let annotate = |at: &str, disposition: &str| {
        run(&[
            &["trajectories", "annotate", demo::RUN][..],
            &trial,
            &[
                "--step",
                at,
                "--disposition",
                disposition,
                "--reason",
                "spec",
            ],
        ]
        .concat())
    };
    let (code, refused) = annotate(&request, "supervise");
    assert_ne!(code, 0, "{refused}");
    assert_eq!(refused["refused"], true);
    let (code, annotated) = annotate(&step, "context-only");
    assert_eq!(code, 0, "{annotated}");
    assert_eq!(annotated["effective"].as_object().unwrap().len(), 1);
    // Listed across the project's runs as a draft.
    let (code, drafts) = run(&["trajectories", "list", "--filter", "refinement=draft"]);
    assert_eq!(code, 0, "{drafts}");
    assert!(
        drafts["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["stage"] == "local" && r["refinement"] == "draft"),
        "{drafts}"
    );

    let preview = |subject: &[&str]| {
        run(&[
            &["trajectories", "preview", demo::RUN][..],
            &trial,
            subject,
            &["--dataset", "sft"],
        ]
        .concat())
    };
    let (code, draft) = preview(&["--draft"]);
    assert_eq!(code, 0, "{draft}");
    let context = draft["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant" && m["disposition"] == "context-only")
        .expect("the action, as context");
    assert_eq!(context["supervised"], false);
    assert!(draft["tokens"].is_null());
    assert!(draft["tokens_unavailable"].is_string());
    // Without a brain the record is not rendered: absent, with why.
    assert!(draft["rendered"].is_null());
    assert!(draft["template_unavailable"].is_string(), "{draft}");
    assert_eq!(draft["validation"]["evidence"], "original");
    // With one, brain renders the same record line with its per-token mask.
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let brain = ScriptedEndpoint::start(vec![Card::base("Qwen/Qwen3-4B")])
        .with_training(JobScript::over(store.clone()));
    let key = dir.path().join("brain.key");
    std::fs::write(&key, SCRIPTED_KEY).unwrap();
    let (code, rendered) = run(&[
        &[
            "--brain-endpoint",
            &brain.url(),
            "--brain-key-file",
            key.to_str().unwrap(),
            "--brain-artifact-store",
            store.to_str().unwrap(),
            "trajectories",
            "preview",
            demo::RUN,
        ][..],
        &trial,
        &["--draft", "--dataset", "sft"],
    ]
    .concat());
    assert_eq!(code, 0, "{rendered}");
    assert_eq!(rendered["line"], draft["line"]);
    assert!(rendered["template_unavailable"].is_null(), "{rendered}");
    let segments = rendered["rendered"]["examples"][0]["segments"]
        .as_array()
        .unwrap();
    let supervised: u64 = segments
        .iter()
        .filter(|s| s["trained"] == true)
        .map(|s| s["tokens"].as_u64().unwrap())
        .sum();
    assert_eq!(rendered["tokens"]["supervised"], supervised, "{rendered}");
    assert_eq!(brain.jobs().checks().last().unwrap()["render"], true);

    let (code, committed) = run(&[&["trajectories", "commit", demo::RUN][..], &trial].concat());
    assert_eq!(code, 0, "{committed}");
    let id = committed["id"].as_str().unwrap().to_owned();
    let (code, shown) = run(&["trajectories", "show", &id]);
    assert_eq!(code, 0, "{shown}");
    assert_eq!(shown["source"]["slot"], slot);
    let (code, derived) = preview(&["--derived", &id]);
    assert_eq!(code, 0, "{derived}");
    assert_eq!(derived["line"], draft["line"]);
    let (code, validated) = run(&[
        &["trajectories", "validate", demo::RUN][..],
        &trial,
        &["--derived", &id, "--dataset", "sft"],
    ]
    .concat());
    assert_eq!(code, 0, "{validated}");
    assert_eq!(validated["evidence"], "original");

    assert_eq!(
        files(&root.join(demo::RUN)),
        before,
        "the run is left as it was"
    );
}

#[test]
fn an_edits_file_in_its_documented_form_is_committed_from_yaml_and_json() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let (root, home) = (project.root.clone(), project.root.join(".home"));
    let run = |args: &[&str]| json(&root, &home, args);
    let (code, trials) = run(&[
        "query",
        "trials",
        demo::RUN,
        "--stage",
        "local",
        "--filter",
        "grade=passed",
    ]);
    assert_eq!(code, 0, "{trials}");
    let key = &trials["items"][0]["trial"]["slot"];
    let slot = format!(
        "{}/{}/{}",
        key["pass"].as_str().unwrap(),
        key["task"].as_str().unwrap(),
        key["slot"]
    );
    let trial = ["--stage", "local", "--slot", slot.as_str()];
    let (_, detail) = run(&[&["query", "trial", demo::RUN][..], &trial].concat());
    let action = detail["trace"]["steps"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["role"] == "agent" && !s["tool_calls"].as_array().unwrap().is_empty())
        .expect("an action")["step_id"]
        .as_u64()
        .unwrap();
    let message = "{role: assistant, content: '', tool_calls: [{name: write_file, \
                   arguments: {path: answer.txt, text: \"5\\n\"}, result: wrote 2 bytes}]}";
    for (name, text) in [
        (
            "edits.yaml",
            format!("- replace: {{step: {action}, message: {message}}}\n"),
        ),
        (
            "edits.json",
            format!(
                "[{{\"replace\": {{\"step\": {action}, \"message\": {{\"role\": \"assistant\", \
                 \"content\": \"\", \"tool_calls\": [{{\"name\": \"write_file\", \"arguments\": \
                 {{\"path\": \"answer.txt\", \"text\": \"5\\n\"}}, \"result\": \"wrote 2 bytes\"}}]}}}}}}]"
            ),
        ),
    ] {
        let file = dir.path().join(name);
        std::fs::write(&file, text).unwrap();
        let (code, committed) = run(&[
            &["trajectories", "commit", demo::RUN][..],
            &trial,
            &["--edits", file.to_str().unwrap()],
        ]
        .concat());
        assert_eq!(code, 0, "{name}: {committed}");
        let (code, shown) = run(&["trajectories", "show", committed["id"].as_str().unwrap()]);
        assert_eq!(code, 0, "{shown}");
        let edits = shown["refinement"]["edits"].as_array().unwrap();
        assert_eq!(edits.len(), 1, "{name}: {shown}");
        assert_eq!(edits[0]["replace"]["step"], action, "{name}: {shown}");
    }
}
