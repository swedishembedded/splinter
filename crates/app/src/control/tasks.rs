// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs from one workbench, without writing a pipeline, for its
// clients. If your team needs expertise in authoring tasks for agent
// training, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The project's own tasks, through the SDK's authoring: a task's
//! `splinter.task/v1` document read (a new one's starter), checked as the
//! task it would write (`authoring::problems`), and written as a new task
//! (`authoring::create_task`) or as a task's new revision
//! (`authoring::revise_task`); tasks validated (`authoring::validate_tasks`).

use std::path::Path;

use splinter_sdk::authoring::{
    self, TaskManifest, ValidateRequest, DEFAULT_COLLECTION, DEFAULT_ENVIRONMENT,
};
use splinter_sdk::{report, Config};

use super::Outcome;
use crate::document::DocField;
use crate::sanitize::{clean, clean_line};

/// Where a new task is written, in words.
pub(super) const NEW_ORIGIN: &str =
    "a task of collections/tasks.yaml unless its id names another collection";

/// The fields of a task's form, by where its document holds them.
pub(super) fn fields() -> Vec<DocField> {
    vec![
        DocField::new(
            &["instruction"],
            "text",
            "what the agent is asked, as it is shown",
            false,
        ),
        DocField::new(
            &["name"],
            "text",
            "the task's name; its id when not given",
            false,
        ),
        DocField::new(
            &["family"],
            "text",
            "the family it is grouped and split by",
            false,
        ),
        DocField::new(
            &["environment"],
            "path",
            "the environment file it runs in (its image and tools), relative to the project",
            false,
        ),
        DocField::new(
            &["initial", "files"],
            "map of path to text",
            "the workspace the agent starts in: { notes.txt: \"draft\" }",
            true,
        ),
        DocField::new(
            &["expected", "files"],
            "map of path to text",
            "the files verifier: the workspace a solution leaves, compared byte for byte",
            true,
        ),
        DocField::new(
            &["verify", "command", "run"],
            "shell command",
            "a command verifier in place of expected: writes /logs/verifier/reward.txt",
            false,
        ),
        DocField::new(
            &["solution", "script"],
            "shell script",
            "the reference solution, run in the workspace",
            false,
        ),
        DocField::new(
            &["limits", "agent_seconds"],
            "seconds",
            "how long the agent may take",
            true,
        ),
        DocField::new(
            &["limits", "verifier_seconds"],
            "seconds",
            "how long the verifier may take",
            true,
        ),
        DocField::new(
            &["tools"],
            "list of tools",
            "MCP servers offered at this task: [{ name: lookup, command: lookup-server }]",
            true,
        ),
    ]
}

/// The document a new task starts from: its schema, the default
/// environment and an instruction still to write.
pub(super) fn starter() -> String {
    format!("schema: splinter.task/v1\nenvironment: {DEFAULT_ENVIRONMENT}\ninstruction: ''\n")
}

/// The collection file and the id `reference` names: `ID` in the default
/// collection, or `COLLECTION:ID`.
pub(super) fn named(reference: &str) -> (&str, &str) {
    reference
        .trim()
        .split_once(':')
        .unwrap_or((DEFAULT_COLLECTION, reference.trim()))
}

/// The text of the task manifest `manifest` (relative to `root`).
pub(super) fn read(root: &Path, manifest: &str) -> Result<String, String> {
    let file = root.join(manifest);
    std::fs::read_to_string(&file)
        .map(|t| clean(&t))
        .map_err(|e| clean_line(&format!("{}: {e}", file.display())))
}

/// Every problem with writing `text` as the task `id` of `collection` (a
/// new one, or with `replacing` its new revision), and what writing it
/// makes.
pub(super) fn check(
    root: &Path,
    collection: &str,
    id: &str,
    text: &str,
    replacing: bool,
) -> (Vec<String>, Vec<String>) {
    if id.is_empty() {
        return (
            vec![
                "type the task's id: its path below the collection's root, its split first \
                  (train/001-first), or COLLECTION:ID"
                    .into(),
            ],
            Vec::new(),
        );
    }
    let problems = authoring::problems(root, collection, id, text, replacing)
        .iter()
        .map(|p| clean_line(p))
        .collect();
    let preview = if replacing {
        vec![
            format!("writes the new revision of {id} in {collection}"),
            "the revision it replaces is recorded with it, and the collection's new snapshot"
                .into(),
        ]
    } else {
        vec![
            format!("writes the task {id} into {collection}, as one file"),
            "its revision and the collection's new snapshot are recorded in records/".into(),
        ]
    };
    (problems, preview.iter().map(|l| clean_line(l)).collect())
}

/// Writes `text` as the task `id` of `collection` (a new one, or with
/// `replacing` its new revision); what was written, in words.
pub(super) fn write(
    root: &Path,
    collection: &str,
    id: &str,
    text: &str,
    replacing: bool,
) -> Result<String, String> {
    let manifest: TaskManifest =
        serde_yaml::from_str(text).map_err(|e| format!("the task does not parse: {e}"))?;
    let authored = if replacing {
        authoring::revise_task(root, &format!("{collection}:{id}"), &manifest)
    } else {
        authoring::create_task(root, Some(collection), id, &manifest)
    }
    .map_err(|e| clean_line(&e.to_string()))?;
    let short = |d: &splinter_sdk::vocabulary::digest::Digest| -> String {
        d.hex().chars().take(12).collect()
    };
    let replaced = authored
        .revision
        .replaces
        .as_ref()
        .map(|r| format!(", replacing {}", short(r)))
        .unwrap_or_default();
    Ok(clean_line(&format!(
        "wrote the task {} (revision {}{replaced}); {} now holds {} tasks",
        authored.task,
        short(&authored.revision.revision),
        authored.snapshot.collection,
        authored.snapshot.tasks
    )))
}

/// The tasks `tasks` (as `COLLECTION:ID`) validated as `splinter tasks
/// validate` validates them, the result read whole.
pub(super) fn validate(config: &Config, tasks: &[String]) -> Result<Outcome, String> {
    let validated = authoring::validate_tasks(
        config,
        &ValidateRequest {
            tasks: tasks.to_vec(),
            ..ValidateRequest::default()
        },
    )
    .map_err(|e| clean_line(&e.to_string()))?;
    Ok(Outcome::Report {
        title: format!(
            "validate {}: {}",
            tasks.join(", "),
            if validated.all_valid() {
                "every task is valid"
            } else {
                "a task is not valid"
            }
        ),
        lines: report::validated(&validated)
            .lines()
            .map(clean_line)
            .collect(),
        failed: !validated.all_valid(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_task_is_checked_with_its_id_and_written_then_revised() {
        let dir = tempfile::tempdir().unwrap();
        splinter_sdk::project::init(dir.path()).unwrap();
        let root = dir.path();
        assert!(check(root, DEFAULT_COLLECTION, "", &starter(), false).0[0]
            .contains("type the task's id"));
        let (collection, id) = named("train/001-hello");
        let (problems, _) = check(root, collection, id, &starter(), false);
        assert!(
            problems.iter().any(|p| p.contains("instruction")),
            "{problems:?}"
        );
        let task = starter().replace(
            "instruction: ''",
            "instruction: Write hello.\nexpected:\n  files: { hello.txt: \"hello\\n\" }",
        );
        assert_eq!(
            check(root, collection, id, &task, false).0,
            Vec::<String>::new()
        );
        let notice = write(root, collection, id, &task, false).unwrap();
        assert!(
            notice.contains("train/001-hello") && notice.contains("1 tasks"),
            "{notice}"
        );

        let changed = read(root, "tasks/train/001-hello.yaml")
            .unwrap()
            .replace("Write hello.", "Write hello, once.");
        assert_eq!(
            check(root, collection, id, &changed, true).0,
            Vec::<String>::new()
        );
        let notice = write(root, collection, id, &changed, true).unwrap();
        assert!(notice.contains("replacing"), "{notice}");
        assert_eq!(
            named("collections/x.yaml:a/b"),
            ("collections/x.yaml", "a/b")
        );
    }
}
