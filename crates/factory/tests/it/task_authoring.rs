// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Spec: a task is authored without a recipe, in the task format a
//! collection already reads. A new task is written as one manifest file and
//! refuses to overwrite one; every revision is named by the digest a run's
//! lock pins, a revision made through authoring names the one it replaced,
//! and each change to a collection is a new content-addressed snapshot that
//! leaves the earlier ones, and what a run pinned from them, as they were.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_factory::authoring::{self, AuthoringError, DEFAULT_COLLECTION};
use splinter_factory::collection;
use splinter_factory::environment::Tool;
use splinter_factory::task_manifest::{CommandVerifier, Files, Solution, TaskManifest, Verify};

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    splinter_factory::templates::init_empty(dir.path()).unwrap();
    dir
}

fn greeting() -> TaskManifest {
    let mut task = TaskManifest::new(
        "environments/default.yaml",
        "Write a greeting into hello.txt.",
    );
    task.family = Some("files".into());
    task.initial = Files {
        files: BTreeMap::from([("notes.txt".into(), "draft\n".into())]),
    };
    task.verify = Some(Verify {
        files: None,
        command: Some(CommandVerifier {
            run: "grep -q hello /app/hello.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt".into(),
            directory: None,
            files: BTreeMap::new(),
        }),
    });
    task.solution = Some(Solution {
        script: "echo hello > hello.txt".into(),
    });
    task.tools = vec![Tool {
        name: "search".into(),
        command: "search-server".into(),
        args: vec!["--stdio".into()],
    }];
    task
}

fn pinned_digest(project: &Path, id: &str) -> splinter_core::digest::Digest {
    let loaded = collection::load(project, DEFAULT_COLLECTION).unwrap();
    loaded.collection.task(id).unwrap().digest.clone()
}

#[test]
fn a_new_task_is_a_manifest_of_the_collection_named_by_its_pinned_digest() {
    let project = project();
    let made = authoring::create(
        project.path(),
        DEFAULT_COLLECTION,
        "train/001-hello",
        &greeting(),
    )
    .unwrap();
    assert_eq!(made.path, project.path().join("tasks/train/001-hello.yaml"));
    assert_eq!(
        made.revision.revision,
        pinned_digest(project.path(), "train/001-hello")
    );
    assert_eq!(made.revision.replaces, None);
    assert_eq!(made.snapshot.tasks, 1);

    // It compiles into the Harbor task a worker runs, with its own tools.
    let loaded = collection::load(project.path(), DEFAULT_COLLECTION).unwrap();
    let toml = std::fs::read_to_string(loaded.dir("train/001-hello").join("task.toml")).unwrap();
    assert!(
        toml.contains("search-server") && toml.contains("files"),
        "{toml}"
    );
    assert!(loaded
        .dir("train/001-hello")
        .join("solution/solve.sh")
        .is_file());

    // A second task with the id, or one over a folder of that id, is
    // refused, and nothing is written or recorded.
    let before = std::fs::read(&made.path).unwrap();
    let mut other = greeting();
    other.instruction = "Something else.".into();
    let refused = authoring::create(
        project.path(),
        DEFAULT_COLLECTION,
        "train/001-hello",
        &other,
    );
    assert!(
        matches!(refused, Err(AuthoringError::Exists(_))),
        "{refused:?}"
    );
    std::fs::create_dir_all(project.path().join("tasks/train/002-folder")).unwrap();
    let refused = authoring::create(
        project.path(),
        DEFAULT_COLLECTION,
        "train/002-folder",
        &other,
    );
    assert!(
        matches!(refused, Err(AuthoringError::Exists(_))),
        "{refused:?}"
    );
    assert_eq!(std::fs::read(&made.path).unwrap(), before);
    assert_eq!(authoring::revisions(project.path()).unwrap().len(), 1);
}

#[test]
fn a_task_that_would_not_compile_is_refused_before_anything_is_written() {
    let project = project();
    let mut broken = greeting();
    broken.environment = "environments/missing.yaml".into();
    let refused = authoring::create(project.path(), DEFAULT_COLLECTION, "train/001-x", &broken);
    assert!(
        matches!(refused, Err(AuthoringError::Invalid(_))),
        "{refused:?}"
    );
    for id in ["../escape", "/abs", "train/x.yaml", ""] {
        let refused = authoring::create(project.path(), DEFAULT_COLLECTION, id, &greeting());
        assert!(
            matches!(refused, Err(AuthoringError::Invalid(_))),
            "{id}: {refused:?}"
        );
    }
    assert!(std::fs::read_dir(project.path().join("tasks"))
        .unwrap()
        .next()
        .is_none());
    assert!(authoring::revisions(project.path()).unwrap().is_empty());
}

#[test]
fn a_revision_names_the_one_it_replaced_and_earlier_snapshots_stay() {
    let project = project();
    let first = authoring::create(
        project.path(),
        DEFAULT_COLLECTION,
        "train/001-hello",
        &greeting(),
    )
    .unwrap();
    let first_snapshot = authoring::snapshot_path(project.path(), &first.snapshot);
    let pinned_before = std::fs::read(&first_snapshot).unwrap();

    let mut changed = greeting();
    changed.instruction = "Write a friendly greeting into hello.txt.".into();
    let revised = authoring::revise(
        project.path(),
        DEFAULT_COLLECTION,
        "train/001-hello",
        &changed,
    )
    .unwrap();
    assert_eq!(
        revised.revision.replaces,
        Some(first.revision.revision.clone())
    );
    assert_ne!(revised.revision.revision, first.revision.revision);
    assert_eq!(
        revised.revision.revision,
        pinned_digest(project.path(), "train/001-hello")
    );
    assert_eq!(
        revised.snapshot.replaces,
        Some(first.snapshot.snapshot.clone())
    );

    // Adding a task is a new snapshot too; the first is read back unchanged.
    let added = authoring::create(
        project.path(),
        DEFAULT_COLLECTION,
        "eval/001-bye",
        &greeting(),
    )
    .unwrap();
    assert_eq!(added.snapshot.tasks, 2);
    assert_eq!(std::fs::read(&first_snapshot).unwrap(), pinned_before);
    let earlier: splinter_core::factory::task::TaskCollection =
        serde_json::from_slice(&pinned_before).unwrap();
    assert_eq!(
        earlier.task("train/001-hello").unwrap().digest,
        first.revision.revision
    );

    // A task changed on disk is recorded once against the last revision.
    let file = project.path().join("tasks/train/001-hello.yaml");
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::write(&file, text.replace("friendly", "warm")).unwrap();
    let recorded =
        authoring::record_revision(project.path(), DEFAULT_COLLECTION, "train/001-hello")
            .unwrap()
            .unwrap();
    assert_eq!(recorded.replaces, Some(revised.revision.revision.clone()));
    assert!(
        authoring::record_revision(project.path(), DEFAULT_COLLECTION, "train/001-hello")
            .unwrap()
            .is_none(),
        "an unchanged task is no new revision"
    );
    let history: Vec<_> = authoring::revisions(project.path())
        .unwrap()
        .into_iter()
        .filter(|r| r.task == "train/001-hello")
        .collect();
    assert_eq!(history.len(), 3);

    // Revising what does not exist is refused.
    let refused = authoring::revise(project.path(), DEFAULT_COLLECTION, "train/404", &changed);
    assert!(
        matches!(refused, Err(AuthoringError::Missing(_))),
        "{refused:?}"
    );
}
