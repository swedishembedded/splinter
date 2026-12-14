// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches that can be killed in
// the middle of an edit without losing or half-writing anything a person
// committed, for its clients. If your team needs expertise in end-to-end
// testing of terminal software, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec: the workbench killed (SIGKILL, in the real binary on a
//! pseudo-terminal) in the middle of an edit.
//!
//! * Killed with the project's configuration form edited and not saved, the
//!   project file is the one committed before, byte for byte.
//! * Killed with the new-task form filled in and not saved, no task, no
//!   revision and no collection snapshot is written; the task committed
//!   before, its revision and snapshot records are unchanged.
//! * An open form is a draft held in the workbench's memory, its undo with
//!   it: killed, it is gone, and nothing of it reached the project.
//!   Reopened, the workbench shows the project as committed: the committed
//!   task listed, no form open, and it quits cleanly.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::pty::Session;

/// Every file under `root` but the home and state the sessions keep there,
/// with its bytes: what the project holds.
fn project_files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if dir == root && (name == ".home" || name == ".state") {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_path_buf(),
                    std::fs::read(&path).unwrap(),
                );
            }
        }
    }
    files
}

/// Kills the workbench as a crash would: no destructor, no terminal reset.
fn kill(s: &mut Session) {
    s.child.kill().unwrap();
    s.child.wait().unwrap();
}

#[test]
fn a_workbench_killed_mid_edit_leaves_the_committed_project_as_it_was() {
    let home = tempfile::tempdir().unwrap();
    let project = home.path().join("project");
    let splinter = |dir: &Path, args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .current_dir(dir)
            .env("HOME", home.path().join(".home"))
            .arg("--state")
            .arg(home.path().join(".state"))
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
    };
    splinter(home.path(), &["init", project.to_str().unwrap()]);
    let expected = home.path().join("kept.txt");
    std::fs::write(&expected, "kept\n").unwrap();
    splinter(
        &project,
        &[
            "tasks",
            "new",
            "train/001-kept",
            "--instruction",
            "Write kept into kept.txt.",
            "--expect",
            &format!("kept.txt={}", expected.display()),
        ],
    );
    let committed = project_files(&project);
    assert!(
        committed.keys().any(|p| p.starts_with("records")),
        "the committed task's records: {committed:?}"
    );

    // The configuration form, a field edited and not saved.
    let mut s = Session::launch_in(&project, &[]);
    s.wait_for("Project and what can be done next", Duration::from_secs(30));
    s.press(b"p");
    s.wait_for("runs: list of paths", Duration::from_secs(10));
    s.press(b"\r\x7f\x7f");
    s.press(b"[elsewhere]\r");
    s.wait_for("elsewhere", Duration::from_secs(10));
    kill(&mut s);
    assert_eq!(
        project_files(&project),
        committed,
        "a configuration edit not saved reached the project"
    );

    // The new-task form, filled in and not saved.
    let mut s = Session::launch_in(&project, &[]);
    s.wait_for("Project and what can be done next", Duration::from_secs(30));
    s.press(b"T");
    s.wait_for("New task", Duration::from_secs(10));
    s.wait_for("instruction: text", Duration::from_secs(10));
    s.press(b"train/002-draft\t\r");
    s.press(b"Write draft into draft.txt.\r");
    s.wait_for("instruction: Write draft", Duration::from_secs(10));
    kill(&mut s);
    assert_eq!(
        project_files(&project),
        committed,
        "a task form not saved reached the project"
    );

    // Reopened: the project as committed, no form open.
    let mut s = Session::launch_in(&project, &[]);
    s.wait_for("Project and what can be done next", Duration::from_secs(30));
    s.press(b"t");
    s.wait_for("train/001-kept", Duration::from_secs(30));
    assert!(!s.text().contains("train/002-draft"), "{}", s.text());
    assert!(!s.text().contains("New task"), "{}", s.text());
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
    assert_eq!(project_files(&project), committed);
}
