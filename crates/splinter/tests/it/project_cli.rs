// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec: a task repository is a project. Its `splinter.yaml` pins the state
//! root, the job attempt root and a default bindings file, under the flags
//! and over the defaults. Run as a new user runs it: the real binary, an
//! empty home, no environment.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// An empty home holding a task repository of one task.
pub(crate) struct Project {
    pub(crate) home: PathBuf,
    pub(crate) root: PathBuf,
}

pub(crate) fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

impl Project {
    pub(crate) fn new(name: &str) -> Self {
        let home = std::env::temp_dir().join(format!(
            "splinter-project-cli-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&home);
        let root = home.join("bench");
        let task = root.join("tasks/demo/train/001-one");
        write(&task.join("task.toml"), "[task]\nname = \"demo/one\"\n");
        write(&task.join("instruction.md"), "Do it.\n");
        write(&task.join("tests/test.sh"), "exit 0\n");
        write(
            &root.join("collections/demo.yaml"),
            "schema: splinter.collection/v1\nname: demo\nroot: tasks/demo\n",
        );
        write(
            &root.join("recipes/pin.yaml"),
            "schema: splinter.recipe/v2\nname: pin\n\
             inputs: { course: { kind: files, path: collections/demo.yaml } }\nstages:\n\
             \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n",
        );
        Self { home, root }
    }

    /// `splinter args...` in the repository with this home and nothing
    /// else: its exit code, stdout and stderr.
    pub(crate) fn run(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args(args)
            .env_clear()
            .env("HOME", &self.home)
            .current_dir(&self.root)
            .output()
            .unwrap();
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    /// `splinter --json args...`: its exit code and stdout as JSON.
    pub(crate) fn json(&self, args: &[&str]) -> (i32, Value) {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let (code, stdout, stderr) = self.run(&all);
        let value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{args:?} printed no JSON ({e}): {stdout}\n{stderr}"));
        (code, value)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

#[test]
fn a_project_file_pins_state_attempts_and_bindings_under_the_flags() {
    let project = Project::new("pins");
    let submit = ["jobs", "submit", "--", "/bin/true"];
    // Without the file the state is the home's.
    let (code, plain) = project.json(&submit);
    assert_eq!(code, 0, "{plain}");
    let launch = plain["job"]["launch"].as_str().unwrap().to_owned();
    assert!(
        launch.starts_with(project.home.join(".splinter/jobs").to_str().unwrap()),
        "{launch}"
    );

    write(
        &project.root.join("splinter.yaml"),
        "schema: splinter.project/v1\nstate: .state\njob_attempt_root: .attempts\n\
         bindings: bindings/default.yaml\n",
    );
    let (code, listed) = project.json(&["jobs", "list"]);
    assert_eq!(code, 0, "{listed}");
    assert_eq!(
        listed["jobs"],
        serde_json::json!([]),
        "the project's own state"
    );
    let (code, pinned) = project.json(&["jobs", "submit", "--", "/bin/sh", "-c", "true"]);
    assert_eq!(code, 0, "{pinned}");
    let launch = pinned["job"]["launch"].as_str().unwrap();
    assert!(
        launch.starts_with(project.root.join(".attempts").to_str().unwrap()),
        "{launch}"
    );
    assert!(project.root.join(".state").is_dir());

    // An explicit flag wins over the file.
    let other = project.home.join("other");
    let (code, flagged) = project.json(&["--state", other.to_str().unwrap(), "jobs", "list"]);
    assert_eq!(code, 0, "{flagged}");
    assert_eq!(flagged["jobs"], serde_json::json!([]), "{flagged}");

    // The default bindings bind what the recipe leaves open; a flag beats them.
    write(
        &project.root.join("recipes/open.yaml"),
        "schema: splinter.recipe/v2\nname: open\nparams: { n: { type: integer } }\nstages: []\n",
    );
    let (code, _, text) = project.run(&["validate", "recipes/open.yaml"]);
    assert_ne!(code, 0, "the named bindings file is missing: {text}");
    assert!(text.contains("bindings/default.yaml"), "{text}");
    write(
        &project.root.join("bindings/default.yaml"),
        "schema: splinter.bindings/v1\nparams: { n: 3 }\n",
    );
    let (code, out, text) = project.run(&["validate", "recipes/open.yaml"]);
    assert_eq!(code, 0, "{out}{text}");

    // A file that is not a project file is refused, naming it.
    write(
        &project.root.join("splinter.yaml"),
        "schema: splinter.project/v1\nmodels: {}\n",
    );
    let (code, _, text) = project.run(&["jobs", "list"]);
    assert_eq!(code, 2, "{text}");
    assert!(
        text.contains("splinter.yaml") && text.contains("models"),
        "{text}"
    );
}

#[test]
fn query_project_is_the_project_file_and_every_runs_verdict() {
    let project = Project::new("snapshot");
    write(
        &project.root.join("splinter.yaml"),
        "schema: splinter.project/v1\nruns: [runs]\nstate: .state\njob_attempt_root: .attempts\n\
         bindings: bindings/default.yaml\n",
    );
    write(
        &project.root.join("bindings/default.yaml"),
        "schema: splinter.bindings/v1\n",
    );
    let run = project.root.join("runs/pin");
    let (code, _, text) = project.run(&["run", "recipes/pin.yaml", "--out", run.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");

    let (code, snapshot) = project.json(&["query", "project"]);
    assert_eq!(code, 0, "{snapshot}");
    let root = |p: &str| project.root.join(p).to_str().unwrap().to_owned();
    let settings = &snapshot["project"];
    assert_eq!(settings["dir"], project.root.to_str().unwrap());
    assert_eq!(settings["run_roots"], serde_json::json!([root("runs")]));
    assert_eq!(settings["state"], root(".state"));
    assert_eq!(settings["job_attempt_root"], root(".attempts"));
    assert_eq!(settings["bindings"], root("bindings/default.yaml"));

    // The runs are `project status`' runs with the same verdicts and reasons.
    let (code, status) = project.json(&["project", "status"]);
    assert_eq!(code, 0, "{status}");
    assert_eq!(snapshot["runs"], status["runs"]);
    assert_eq!(snapshot["runs"][0]["verdict"], "complete");

    // A directory that is not the working directory's project is read as
    // its own project; its pinned state root cannot be the one in effect.
    let other = project.home.join("elsewhere");
    write(
        &other.join("splinter.yaml"),
        "schema: splinter.project/v1\nstate: .other-state\n",
    );
    let (code, _, text) = project.run(&["query", "project", other.to_str().unwrap()]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains(".other-state"), "{text}");
}
