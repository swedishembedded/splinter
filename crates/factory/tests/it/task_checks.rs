// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes and
// checks as they type, for its clients. If your team needs expertise in
// authoring tasks for agent training, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a task document is checked before it is written, every problem at
//! once: an id a collection cannot hold or that is taken, a document that
//! does not parse, each field that does not hold, and a task that does not
//! compile; a document `create` writes has none, and a revision is checked
//! against the task it replaces.

use splinter_factory::authoring::{self, DEFAULT_COLLECTION};

const TASK: &str = "schema: splinter.task/v1\nenvironment: environments/default.yaml\n\
instruction: Write hello into hello.txt.\nexpected:\n  files: { hello.txt: \"hello\\n\" }\n";

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    splinter_factory::templates::init_empty(dir.path()).unwrap();
    dir
}

#[test]
fn every_problem_of_a_task_document_is_named_before_it_is_written() {
    let project = project();
    let check = |id: &str, text: &str, replacing: bool| {
        authoring::problems(project.path(), DEFAULT_COLLECTION, id, text, replacing)
    };
    assert_eq!(check("train/001-hello", TASK, false), Vec::<String>::new());

    // The id, and every field, at once.
    let empty =
        "schema: splinter.task/v1\nenvironment: environments/default.yaml\ninstruction: ''\n";
    let found = check("../escape", empty, false);
    assert_eq!(found.len(), 3, "{found:?}");
    assert!(found[0].contains("task id"), "{found:?}");
    assert!(found.iter().any(|p| p.contains("instruction is empty")));
    assert!(found.iter().any(|p| p.contains("expected")));
    assert!(check("train/x", "instruction: [\n", false)[0].contains("does not parse"));
    let elsewhere = TASK.replace("environments/default.yaml", "environments/none.yaml");
    assert!(check("train/x", &elsewhere, false)[0].contains("does not compile"));

    // Written, the id is taken for a new task and revisable as itself.
    let manifest = splinter_factory::task_manifest::parse(TASK).unwrap();
    authoring::create(
        project.path(),
        DEFAULT_COLLECTION,
        "train/001-hello",
        &manifest,
    )
    .unwrap();
    assert!(check("train/001-hello", TASK, false)[0].contains("already there"));
    assert_eq!(check("train/001-hello", TASK, true), Vec::<String>::new());
    assert!(check("train/002-none", TASK, true)[0].contains("has no task"));
}
