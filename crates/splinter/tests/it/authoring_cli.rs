// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning projects a person starts from
// nothing and fills with tasks of their own, for its clients. If your team
// needs expertise in authoring verifiable agent tasks, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a project starts empty. `splinter init DIR` without a template
//! writes a project file and only what a first task needs, refuses to write
//! over a project, and leaves `init --template` as it was. Run as a new user
//! runs it: the real binary, an empty home, no environment.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// An empty home.
struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let home = std::env::temp_dir().join(format!(
            "splinter-authoring-cli-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        Self(home)
    }

    /// `splinter args...` in `dir` with this home and nothing else: its exit
    /// code and what it printed on either stream.
    fn run_in(&self, dir: &Path, args: &[&str]) -> (i32, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args(args)
            .env_clear()
            .env("HOME", &self.0)
            .current_dir(dir)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        (output.status.code().unwrap_or(-1), text)
    }

    /// `splinter --json args...` in `dir`: its exit code and its output as
    /// JSON.
    fn json_in(&self, dir: &Path, args: &[&str]) -> (i32, Value) {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args(&all)
            .env_clear()
            .env("HOME", &self.0)
            .current_dir(dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
            panic!(
                "{args:?} printed no JSON ({e}): {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
        (output.status.code().unwrap_or(-1), value)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn an_empty_project_holds_a_project_file_and_what_a_first_task_needs() {
    let home = Home::new("empty");
    let (code, out) = home.json_in(&home.0, &["init", "project"]);
    assert_eq!(code, 0, "{out}");
    let project = home.0.join("project");
    let text = std::fs::read_to_string(project.join("splinter.yaml")).unwrap();
    assert!(text.contains("schema: splinter.project/v1"), "{text}");
    for dir in ["capabilities", "tasks"] {
        assert!(project.join(dir).is_dir(), "{dir} is made");
    }
    for file in [
        "collections/tasks.yaml",
        "environments/default.yaml",
        "environments/Dockerfile",
    ] {
        assert!(project.join(file).is_file(), "{file} is written");
    }
    assert!(!project.join("recipes").exists(), "no recipe is written");
    assert_eq!(out["template"], Value::Null, "{out}");

    // The project reads as one, and a second init writes over nothing.
    let (code, status) = home.json_in(&project, &["project", "status"]);
    assert_eq!(code, 0, "{status}");
    assert_eq!(status["runs"], serde_json::json!([]), "{status}");
    let (code, text) = home.run_in(&home.0, &["init", "project"]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("splinter.yaml"), "{text}");
}

#[test]
fn a_template_is_still_written_by_name() {
    let home = Home::new("template");
    let (code, text) = home.run_in(&home.0, &["init", "--template", "agent-sft", "repo"]);
    assert_eq!(code, 0, "{text}");
    assert!(home.0.join("repo/recipes/agent-sft.yaml").is_file());
    assert!(!home.0.join("repo/splinter.yaml").exists());
}
