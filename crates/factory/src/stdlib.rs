// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines assembled from a
// maintained library of verified workflows, for its clients. If your team
// needs expertise in reproducible model training and evaluation, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The standard workflows: recipes Splinter ships and maintains, which a
//! stage instantiates as `with: { recipe: "std:NAME@VERSION" }` with no file
//! in its repository. Each is an ordinary workflow, written in the language
//! every recipe is (`splinter workflows NAME` prints it), versioned so that a
//! change of what one computes is a new version, never a silent change of
//! an old one. A workflow binds no model, profile or path of its own: its
//! caller gives all three.

/// The prefix that names a standard workflow.
pub const PREFIX: &str = "std:";

/// Every standard workflow, by `NAME@VERSION`, with its text.
pub const WORKFLOWS: &[(&str, &str)] = &[
    (
        "assessment.independent@1",
        include_str!("../stdlib/assessment.independent@1.yaml"),
    ),
    (
        "assessment.retention@1",
        include_str!("../stdlib/assessment.retention@1.yaml"),
    ),
    (
        "corpus.prepare@1",
        include_str!("../stdlib/corpus.prepare@1.yaml"),
    ),
    (
        "curriculum.frontier@1",
        include_str!("../stdlib/curriculum.frontier@1.yaml"),
    ),
    (
        "experience.student-teacher@1",
        include_str!("../stdlib/experience.student-teacher@1.yaml"),
    ),
    (
        "knowledge.assessment@1",
        include_str!("../stdlib/knowledge.assessment@1.yaml"),
    ),
    (
        "knowledge.assessment@2",
        include_str!("../stdlib/knowledge.assessment@2.yaml"),
    ),
    (
        "knowledge.datasets@1",
        include_str!("../stdlib/knowledge.datasets@1.yaml"),
    ),
    (
        "knowledge.experience@1",
        include_str!("../stdlib/knowledge.experience@1.yaml"),
    ),
    (
        "knowledge.tasks@1",
        include_str!("../stdlib/knowledge.tasks@1.yaml"),
    ),
    (
        "learning.documents@1",
        include_str!("../stdlib/learning.documents@1.yaml"),
    ),
    (
        "learning.generation@1",
        include_str!("../stdlib/learning.generation@1.yaml"),
    ),
    (
        "learning.sessions@1",
        include_str!("../stdlib/learning.sessions@1.yaml"),
    ),
    (
        "learning.sft@1",
        include_str!("../stdlib/learning.sft@1.yaml"),
    ),
    (
        "practice.forward@1",
        include_str!("../stdlib/practice.forward@1.yaml"),
    ),
    (
        "practice.outcome-first@1",
        include_str!("../stdlib/practice.outcome-first@1.yaml"),
    ),
];

/// The text of the standard workflow `name` (`NAME@VERSION`).
#[must_use]
pub fn workflow(name: &str) -> Option<&'static str> {
    WORKFLOWS
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, text)| *text)
}

/// The text of the workflow `path` names: a standard one (`std:NAME@N`), or
/// a file of the repository read by `load`.
///
/// # Errors
/// No such standard workflow (naming those there are), or `load`'s error.
pub fn load(path: &str, load: &dyn Fn(&str) -> Result<String, String>) -> Result<String, String> {
    let Some(name) = path.strip_prefix(PREFIX) else {
        return load(path);
    };
    workflow(name).map(str::to_owned).ok_or_else(|| {
        let known: Vec<&str> = WORKFLOWS.iter().map(|(n, _)| *n).collect();
        format!(
            "no standard workflow {name}; there are: {}",
            known.join(", ")
        )
    })
}

/// Every standard file a stage may name as `std:PATH` where it names a
/// repository file: the catalogues, schemas and prompts the standard workflows use.
pub const FILES: &[(&str, &str)] = &[
    (
        "catalogues/knowledge@1.yaml",
        include_str!("../stdlib/catalogues/knowledge@1.yaml"),
    ),
    (
        "prompts/describe@1.md",
        include_str!("../stdlib/prompts/describe@1.md"),
    ),
    (
        "prompts/reasons@1.md",
        include_str!("../stdlib/prompts/reasons@1.md"),
    ),
    (
        "schemas/reasons@1.json",
        include_str!("../stdlib/schemas/reasons@1.json"),
    ),
    (
        "prompts/propose-tasks@1.md",
        include_str!("../stdlib/prompts/propose-tasks@1.md"),
    ),
    (
        "prompts/propose-tasks-from-session@1.md",
        include_str!("../stdlib/prompts/propose-tasks-from-session@1.md"),
    ),
    (
        "prompts/propose-outcomes@1.md",
        include_str!("../stdlib/prompts/propose-outcomes@1.md"),
    ),
    (
        "schemas/outcomes@1.json",
        include_str!("../stdlib/schemas/outcomes@1.json"),
    ),
    (
        "schemas/tasks@1.json",
        include_str!("../stdlib/schemas/tasks@1.json"),
    ),
    (
        "schemas/request@1.json",
        include_str!("../stdlib/schemas/request@1.json"),
    ),
    (
        "prompts/vary-task@1.md",
        include_str!("../stdlib/prompts/vary-task@1.md"),
    ),
    (
        "schemas/variants@1.json",
        include_str!("../stdlib/schemas/variants@1.json"),
    ),
];

/// The text of the file `path` names: a standard file (`std:PATH`), or the
/// repository's file at `path` under `repository`.
///
/// # Errors
/// No such standard file (naming those there are), or the file cannot be
/// read.
pub fn read_file(repository: &std::path::Path, path: &str) -> Result<String, String> {
    let Some(name) = path.strip_prefix(PREFIX) else {
        return std::fs::read_to_string(repository.join(path)).map_err(|e| format!("{path}: {e}"));
    };
    FILES
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, text)| (*text).to_owned())
        .ok_or_else(|| {
            let known: Vec<&str> = FILES.iter().map(|(n, _)| *n).collect();
            format!("no standard file {name}; there are: {}", known.join(", "))
        })
}
