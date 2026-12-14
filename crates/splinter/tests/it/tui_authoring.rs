// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches that take a person
// from an empty project to a running agent without writing a pipeline, for
// its clients. If your team needs expertise in end-to-end testing of
// terminal software, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: from an empty project to a run without writing a recipe, in the
//! real binary on a pseudo-terminal. `splinter init DIR` makes the project
//! and bare `splinter` opens it on what can be done next; a task is written
//! from the new-task form (its id, its instruction and its expected files
//! typed into fields, every edit checked), selected in the Tasks view,
//! validated with the result shown whole, and run from the run form, whose
//! plan is shown, as a detached job the workbench goes to. Tasks imported
//! from a directory are proposed, inspected and admitted, then run.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::process::Command;
use std::time::Duration;

use crate::pty::Session;

/// A stand-in execution worker that answers its version and fails every
/// batch: validation's attempts and the run's never reach an agent.
const FAILING_WORKER: &str = "#!/bin/sh\n[ \"$1\" = --version ] && { echo stand-in 1; exit 0; }\n\
echo 'the stand-in worker runs nothing' >&2\nexit 3\n";

#[test]
fn an_empty_project_gets_a_task_that_is_validated_and_run_without_a_recipe() {
    let home = tempfile::tempdir().unwrap();
    let project = home.path().join("project");
    let init = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .env("HOME", home.path().join(".home"))
        .arg("--state")
        .arg(home.path().join(".state"))
        .arg("init")
        .arg(&project)
        .output()
        .unwrap();
    assert!(init.status.success(), "{init:?}");
    let worker = home.path().join("worker.sh");
    std::fs::write(&worker, FAILING_WORKER).unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

    let mut s = Session::launch_in(&project, &["--harbor-worker", worker.to_str().unwrap()]);
    s.wait_for("Project and what can be done next", Duration::from_secs(30));
    s.wait_for("no task yet", Duration::from_secs(30));

    // The new-task form: the id, then the instruction and the expected
    // files typed into their fields; each edit is checked.
    s.press(b"T");
    s.wait_for("New task", Duration::from_secs(10));
    s.wait_for("instruction: text", Duration::from_secs(10));
    s.press(b"train/001-hello\t\r");
    s.press(b"Write hello into hello.txt.\r");
    s.wait_for("instruction: Write hello", Duration::from_secs(10));
    s.press(b"jjjjj\r");
    s.press(b"{hello.txt: \"hello\\n\"}\r");
    s.wait_for("valid; saving it makes:", Duration::from_secs(30));
    s.press(b"\t\t\r");
    s.wait_for("wrote the task train/001-hello", Duration::from_secs(30));

    // The Tasks view opens on it, listed with its revision.
    s.wait_for_line("train/001-hello", "none", Duration::from_secs(30));

    // Validated: read from its files, attempted on the worker, the result
    // shown whole.
    s.press(b"V");
    s.wait_for("validating 1 task", Duration::from_secs(10));
    s.wait_for("a task is not valid", Duration::from_secs(120));
    s.wait_for("INVALID train/001-hello", Duration::from_secs(10));
    s.press(b"q");
    s.wait_for_line("train/001-hello", " no  ", Duration::from_secs(30));

    // Run from the run form: its plan shown, then started detached and gone
    // to.
    s.press(b"R");
    s.wait_for(
        "Run collections/tasks.yaml:train/001-hello",
        Duration::from_secs(10),
    );
    s.wait_for("the run computes", Duration::from_secs(60));
    s.press(b"\t\t\r");
    s.wait_for("launched as job", Duration::from_secs(60));
    s.wait_for("Stages of runs/tasks-", Duration::from_secs(60));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
}

#[test]
fn imported_tasks_are_proposed_admitted_and_run_from_the_workbench() {
    let home = tempfile::tempdir().unwrap();
    let project = home.path().join("project");
    let init = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .env("HOME", home.path().join(".home"))
        .arg("--state")
        .arg(home.path().join(".state"))
        .arg("init")
        .arg(&project)
        .output()
        .unwrap();
    assert!(init.status.success(), "{init:?}");
    let incoming = home.path().join("incoming/sortnames");
    std::fs::create_dir_all(incoming.join("tests")).unwrap();
    std::fs::write(incoming.join("task.toml"), "[task]\nname = \"sortnames\"\n").unwrap();
    std::fs::write(
        incoming.join("instruction.md"),
        "Sort the names in names.txt.\n",
    )
    .unwrap();
    std::fs::write(incoming.join("tests/test.sh"), "exit 0\n").unwrap();
    let worker = home.path().join("worker.sh");
    std::fs::write(&worker, FAILING_WORKER).unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

    let mut s = Session::launch_in(&project, &["--harbor-worker", worker.to_str().unwrap()]);
    s.wait_for("Project and what can be done next", Duration::from_secs(30));

    // The import form: the directory typed into its field, what it would
    // propose shown, then proposed.
    s.press(b"I");
    s.wait_for("Import tasks", Duration::from_secs(10));
    s.wait_for("directories: list of paths", Duration::from_secs(10));
    // The field opens holding `[]`.
    s.press(b"\r\x7f\x7f");
    s.press(format!("[{}]\r", home.path().join("incoming").display()).as_bytes());
    s.wait_for("proposes 1 task", Duration::from_secs(30));
    s.press(b"\t\t\r");
    s.wait_for("proposed 1 task", Duration::from_secs(30));

    // The proposal, in focus beside the attempts: inspected and admitted.
    s.wait_for_line("sortnames", "proposed", Duration::from_secs(30));
    s.press(b"\r");
    s.wait_for("Proposed task sortnames", Duration::from_secs(10));
    s.wait_for("Sort the names in names.txt.", Duration::from_secs(30));
    s.press(b"\t\t\r");
    s.wait_for(
        "admitted as collections/tasks.yaml:sortnames",
        Duration::from_secs(30),
    );

    // A task now: run from the run form as a detached job.
    // Listed in the Tasks table once the inventory is read again.
    s.wait_for("Tasks (1)", Duration::from_secs(30));
    s.press(b"R");
    s.wait_for(
        "Run collections/tasks.yaml:sortnames",
        Duration::from_secs(10),
    );
    s.wait_for("the run computes", Duration::from_secs(60));
    s.press(b"\t\t\r");
    s.wait_for("launched as job", Duration::from_secs(60));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
}
