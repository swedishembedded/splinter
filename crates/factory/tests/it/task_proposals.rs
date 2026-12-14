// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Spec: tasks imported from Harbor task directories, or made by a generator
//! stage of a run, are proposed before they join a collection. Each is kept
//! as a copy named by the digest a collection would pin; one that does not
//! compile, or is a task already, is refused with why; the same task
//! proposed twice is one proposal. A proposal is admitted (copied into a
//! collection, its revision and the collection's new snapshot recorded,
//! the earlier snapshot left as it was) or rejected with a reason; an
//! admission stands.

use std::path::{Path, PathBuf};

use splinter_factory::authoring::{self, AuthoringError, DEFAULT_COLLECTION};
use splinter_factory::collection;
use splinter_factory::task_proposals::{self, Keep, Origin, Standing};

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    splinter_factory::templates::init_empty(dir.path()).unwrap();
    dir
}

/// A Harbor task folder: its `task.toml`, instruction and verifier.
fn harbor(dir: &Path, name: &str, family: &str) -> PathBuf {
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::write(
        dir.join("task.toml"),
        format!("[task]\nname = \"{name}\"\n\n[metadata]\nfamily = \"{family}\"\n"),
    )
    .unwrap();
    std::fs::write(dir.join("instruction.md"), format!("Do {name}.\n")).unwrap();
    std::fs::write(
        dir.join("tests/test.sh"),
        "echo 1 > /logs/verifier/reward.txt\n",
    )
    .unwrap();
    dir.to_path_buf()
}

fn manifest(instruction: &str) -> String {
    format!(
        "schema: splinter.task/v1\nenvironment: environments/default.yaml\n\
         instruction: {instruction}\nexpected:\n  files:\n    out.txt: \"done\\n\"\n"
    )
}

#[test]
fn harbor_tasks_are_proposed_inspected_then_admitted_or_rejected() {
    let project = project();
    let source = tempfile::tempdir().unwrap();
    harbor(&source.path().join("train/sort"), "sort", "text");
    harbor(&source.path().join("train/count"), "count", "text");
    std::fs::write(
        source.path().join("train/upper.yaml"),
        manifest("Write done into out.txt."),
    )
    .unwrap();
    let broken = source.path().join("train/broken.yaml");
    std::fs::write(
        &broken,
        manifest("x").replace("environments/default.yaml", "environments/none.yaml"),
    )
    .unwrap();

    // Previewed first: what would be proposed, nothing kept.
    let preview = task_proposals::propose_directories(
        project.path(),
        &[source.path().to_path_buf()],
        Keep::Preview,
    )
    .unwrap();
    assert_eq!((preview.proposed.len(), preview.refused.len()), (3, 1));
    assert!(task_proposals::list(project.path()).unwrap().is_empty());
    assert!(!project.path().join("records/proposals").exists());

    let found = task_proposals::propose_directories(
        project.path(),
        &[source.path().to_path_buf()],
        Keep::Record,
    )
    .unwrap();
    let mut ids: Vec<&str> = found.proposed.iter().map(|p| p.id.as_str()).collect();
    ids.sort_unstable();
    assert_eq!(ids, ["train/count", "train/sort", "train/upper"]);
    assert_eq!(found.refused.len(), 1, "{found:?}");
    assert_eq!(found.refused[0].path, broken);
    assert!(found.refused[0].reason.contains("does not compile"));
    let sort = found
        .proposed
        .iter()
        .find(|p| p.id == "train/sort")
        .unwrap();
    assert_eq!(sort.family.as_deref(), Some("text"));
    assert_eq!(
        sort.origin,
        Origin::Directory {
            path: source.path().display().to_string()
        }
    );

    // Proposed again: the same proposals, nothing recorded twice; the copy
    // is the project's, so the source may go.
    let again = task_proposals::propose_directories(
        project.path(),
        &[source.path().to_path_buf()],
        Keep::Record,
    )
    .unwrap();
    assert!(again.proposed.is_empty());
    assert_eq!(again.known.len(), 3);
    drop(source);
    let listed = task_proposals::list(project.path()).unwrap();
    assert_eq!(listed.len(), 3);
    assert!(listed.iter().all(|l| l.standing == Standing::Proposed));
    assert!(listed.iter().all(|l| l.path.exists()), "{listed:?}");

    // One task admitted first: the snapshot it makes is kept.
    let count = &found
        .proposed
        .iter()
        .find(|p| p.id == "train/count")
        .unwrap();
    let first = task_proposals::admit(
        project.path(),
        &task_proposals::short(&count.proposal),
        DEFAULT_COLLECTION,
        None,
    )
    .unwrap();
    assert_eq!(first.revision.revision, count.proposal);
    assert_eq!(first.snapshot.tasks, 1);

    // Admitted under another id: copied, writable, its revision the
    // digest the collection pins, the collection's snapshot new.
    let admitted = task_proposals::admit(
        project.path(),
        &sort.proposal.hex()[..10],
        DEFAULT_COLLECTION,
        Some("train/001-sort"),
    )
    .unwrap();
    let loaded = collection::load(project.path(), DEFAULT_COLLECTION).unwrap();
    let pinned = loaded.collection.task("train/001-sort").unwrap();
    assert_eq!(pinned.digest, admitted.revision.revision);
    assert_eq!(admitted.snapshot.tasks, 2);
    assert_eq!(
        admitted.snapshot.replaces,
        Some(first.snapshot.snapshot.clone())
    );
    assert!(!std::fs::metadata(admitted.path.join("task.toml"))
        .unwrap()
        .permissions()
        .readonly());
    // The earlier snapshot still pins what it pinned.
    let earlier = authoring::snapshot_tasks(project.path(), &first.snapshot).unwrap();
    assert_eq!(earlier.tasks.len(), 1);
    assert_eq!(earlier.tasks[0].id, "train/count");

    // An admission stands: neither admitted again nor rejected.
    let twice = task_proposals::admit(
        project.path(),
        &sort.proposal.hex()[..10],
        DEFAULT_COLLECTION,
        Some("train/002-sort"),
    );
    assert!(matches!(twice, Err(AuthoringError::Exists(_))), "{twice:?}");
    let late = task_proposals::reject(project.path(), &sort.proposal.hex()[..10], "no");
    assert!(matches!(late, Err(AuthoringError::Exists(_))), "{late:?}");

    // A manifest is rejected with its reason, then admitted after all,
    // never over a task of its id.
    let upper = found
        .proposed
        .iter()
        .find(|p| p.id == "train/upper")
        .unwrap();
    let unreasoned = task_proposals::reject(project.path(), upper.proposal.hex(), " ");
    assert!(matches!(unreasoned, Err(AuthoringError::Invalid(_))));
    task_proposals::reject(project.path(), upper.proposal.hex(), "too easy").unwrap();
    let standing = task_proposals::find(project.path(), upper.proposal.hex()).unwrap();
    assert_eq!(
        standing.standing,
        Standing::Rejected {
            reason: "too easy".into()
        }
    );
    let taken = task_proposals::admit(
        project.path(),
        upper.proposal.hex(),
        DEFAULT_COLLECTION,
        Some("train/001-sort"),
    );
    assert!(matches!(taken, Err(AuthoringError::Exists(_))), "{taken:?}");
    let manifest = task_proposals::admit(
        project.path(),
        upper.proposal.hex(),
        DEFAULT_COLLECTION,
        None,
    )
    .unwrap();
    assert_eq!(manifest.path, project.path().join("tasks/train/upper.yaml"));
    assert_eq!(manifest.snapshot.tasks, 3);
    assert_eq!(authoring::revisions(project.path()).unwrap().len(), 3);

    // A task of a collection already is not proposed again.
    let copy = tempfile::tempdir().unwrap();
    harbor(&copy.path().join("sort"), "sort", "text");
    let refused = task_proposals::propose_directories(
        project.path(),
        &[copy.path().join("sort")],
        Keep::Record,
    )
    .unwrap();
    assert!(refused.proposed.is_empty());
    assert!(
        refused.refused[0].reason.contains("train/001-sort"),
        "{refused:?}"
    );
}

#[test]
fn nothing_is_proposed_from_a_stage_without_a_committed_product() {
    let project = project();
    let run = tempfile::tempdir().unwrap();
    // A stage's directory alone is not a committed product.
    std::fs::create_dir_all(run.path().join("made/train")).unwrap();
    std::fs::write(
        run.path().join("made/train/variant.yaml"),
        manifest("Write done into out.txt."),
    )
    .unwrap();
    let missing = task_proposals::propose_stage(project.path(), run.path(), "made", Keep::Record);
    assert!(
        matches!(missing, Err(AuthoringError::Missing(_))),
        "{missing:?}"
    );
    assert!(task_proposals::list(project.path()).unwrap().is_empty());
}
