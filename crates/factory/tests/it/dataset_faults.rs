// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets whose
// snapshots survive a crash at any step of their build without a partial
// one ever being taken for whole, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec, by enumeration: a dataset specification's build killed at each of
//! its crash points (its records and checks written, its snapshot record
//! written, each step of the snapshot's commit), in a child process as a
//! crash would end it.
//!
//! * No partial snapshot is ever visible: the project lists none, or the one
//!   whole snapshot, which verifies.
//! * The next build completes once (reusing the snapshot when the crash came
//!   after its commit), and a build of the same inputs after it reuses that
//!   snapshot.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use splinter_factory::dataset_spec::{build, snapshots, BuildContext, DatasetSpec};
use splinter_store::faults::injection;

use crate::dataset_builder::{attempts_of, resolve_run, Project};
use crate::fakes::FakeTrainer;

const PROBE: &str = "dataset_faults::probe";
const ROOT_ARG: &str = "dataset-faults-root=";
const SPEC_ARG: &str = "dataset-faults-spec=";
const AT_ARG: &str = "dataset-faults-at=";
const POINTS_ARG: &str = "dataset-faults-points=";
/// Where the specification is kept in the project.
const SPEC: &str = "datasets/both.yaml";

/// The build of the specification `spec` in the project `root`.
fn build_in(root: &Path, spec: &Path) -> splinter_factory::dataset_spec::Built {
    let trainer = FakeTrainer::default();
    let ctx = BuildContext {
        project: root,
        resolve: &resolve_run,
        trainer: Some(&trainer),
    };
    build(&ctx, &DatasetSpec::load(root, spec).unwrap()).unwrap()
}

/// Run as a child: build, recording the crash points passed, or ended at
/// the one numbered.
#[test]
#[ignore = "a child process of the dataset build fault enumeration, run by it"]
fn probe() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |prefix: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("the enumeration passes {prefix}"))
            .to_owned()
    };
    let at = arg(AT_ARG);
    match at.as_str() {
        "record" => injection::record_process(),
        at => injection::arm_process(at.parse().unwrap()),
    }
    build_in(&PathBuf::from(arg(ROOT_ARG)), &PathBuf::from(arg(SPEC_ARG)));
    if at == "record" {
        std::fs::write(arg(POINTS_ARG), injection::seen_process().join("\n")).unwrap();
    }
}

fn child(root: &Path, at: &str, points: &Path) -> (Option<i32>, String) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            PROBE,
            "--test-threads=1",
            "--quiet",
            "--nocapture",
        ])
        .arg(format!("{ROOT_ARG}{}", root.display()))
        .arg(format!("{SPEC_ARG}{SPEC}"))
        .arg(format!("{AT_ARG}{at}"))
        .arg(format!("{POINTS_ARG}{}", points.display()))
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A copy of the project tree `from` at `to`, as the build found it.
fn copy_tree(from: &Path, to: &Path) {
    let status = Command::new("cp")
        .arg("-a")
        .arg(from)
        .arg(to)
        .status()
        .unwrap();
    assert!(status.success(), "cp -a {}", from.display());
}

#[test]
fn a_dataset_build_killed_at_any_step_leaves_no_partial_snapshot_and_builds_once_after() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let second = p.run("second", &attempts_of("train/002-second"));
    let spec = p.spec_text(&[&first, &second], "");
    std::fs::create_dir_all(p.repo.root.join("datasets")).unwrap();
    std::fs::write(p.repo.root.join(SPEC), spec).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let pristine = scratch.path().join("pristine");
    copy_tree(&p.repo.root, &pristine);

    let points_file = scratch.path().join("points.txt");
    let recording = scratch.path().join("recording");
    copy_tree(&pristine, &recording);
    let (code, stderr) = child(&recording, "record", &points_file);
    assert_eq!(code, Some(0), "the recording build: {stderr}");
    let seen: Vec<String> = std::fs::read_to_string(&points_file)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(
        seen.iter().any(|b| b.starts_with("dataset build:")),
        "{seen:?}"
    );
    // The build's own steps, the first blob of the snapshot and every step
    // of its commit.
    let points = seen.iter().enumerate().filter(|(at, name)| {
        let first_blob =
            name.starts_with("blob:") && !seen[at.saturating_sub(1)].starts_with("blob:");
        name.starts_with("dataset build:") || name.starts_with("publish:") || first_blob
    });
    for (at, name) in points {
        let crash = format!("crash point {at} ({name})");
        let root = scratch.path().join(format!("at-{at}"));
        copy_tree(&pristine, &root);
        let (code, stderr) = child(&root, &at.to_string(), &points_file);
        assert_eq!(code, Some(injection::CRASHED), "{crash}: {stderr}");

        let visible =
            snapshots(&root).unwrap_or_else(|e| panic!("{crash}: the snapshots do not read: {e}"));
        assert!(visible.len() <= 1, "{crash}: {visible:?}");
        let built = build_in(&root, Path::new(SPEC));
        assert_eq!(built.reused, visible.len() == 1, "{crash}");
        if let Some(committed) = visible.first() {
            assert_eq!(built.snapshot.id, committed.id, "{crash}");
        }
        let again = build_in(&root, Path::new(SPEC));
        assert!(
            again.reused,
            "{crash}: an identical build reuses the snapshot"
        );
        assert_eq!(again.snapshot.id, built.snapshot.id, "{crash}");
        assert_eq!(snapshots(&root).unwrap().len(), 1, "{crash}");
    }
}
