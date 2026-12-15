// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in turning
// repositories, documentation and recorded work into agent tasks, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The import form: tasks proposed from directories or a run's generator
//! stage (`proposals::import_tasks`, previewed on every edit by
//! `proposals::preview_import`), or made from a repository, documents or
//! recorded sessions by a run planned on every edit
//! (`proposals::plan_generated`) and started as a detached job, whose tasks
//! are proposed when it commits.

use std::path::{Path, PathBuf};

use serde_yaml::{Mapping, Value};
use splinter_sdk::authoring::proposals::{
    self, GenerateFrom, GenerateRequest, ImportSource, Proposed, VARIANTS_STAGE,
};
use splinter_sdk::authoring::{Launch, Started};
use splinter_sdk::project::{ControllerCommand, Detached};
use splinter_sdk::{Config, Jobs};

use super::proposals::{given, options};
use crate::document::DocField;
use crate::sanitize::clean_line;

/// The options of an import.
const KEYS: [&str; 11] = [
    "directories",
    "run",
    "stage",
    "repository",
    "revision",
    "documents",
    "sessions",
    "author",
    "redact",
    "usage_policy",
    "environment",
];

/// What an import asks for.
enum Ask {
    /// Tasks proposed from where they are.
    Propose(ImportSource),
    /// Tasks made by a run, proposed when it commits.
    Generate(GenerateRequest),
}

/// The fields of the import form.
pub(super) fn import_fields() -> Vec<DocField> {
    vec![
        DocField::new(
            &["directories"],
            "list of paths",
            "Harbor task folders, task manifests, or directories holding them",
            true,
        ),
        DocField::new(
            &["run"],
            "path",
            "a run whose generator stage made tasks (variants, practice, a repository's history)",
            false,
        ),
        DocField::new(
            &["stage"],
            "stage",
            "the stage of that run whose product holds the tasks",
            false,
        ),
        DocField::new(
            &["repository"],
            "path",
            "a git repository whose own tests catch the faults seeded into it, made into tasks",
            false,
        ),
        DocField::new(
            &["revision"],
            "text",
            "the repository's commit (HEAD when left out)",
            false,
        ),
        DocField::new(
            &["documents"],
            "path",
            "documents an author model writes tasks from, section by section",
            false,
        ),
        DocField::new(
            &["sessions"],
            "path",
            "recorded sven sessions an author model writes tasks from, session by session",
            false,
        ),
        DocField::new(
            &["author"],
            "model",
            "the model that writes tasks from documents or sessions (brain:Qwen/Qwen3-8B)",
            false,
        ),
        DocField::new(
            &["redact"],
            "true or false",
            "remove recognised secrets from every session before the author is shown it",
            false,
        ),
        DocField::new(
            &["usage_policy"],
            "policy",
            "the usage policy of a session without a usage record (redistributable for your own)",
            false,
        ),
        DocField::new(
            &["environment"],
            "path",
            "the environment file tasks of documents or sessions run in",
            false,
        ),
    ]
}

/// The document an import starts from: no directory yet, and each run of
/// variants of the project named in a comment.
pub(super) fn import_starter(root: &Path) -> String {
    let mut text = "directories: []\n".to_owned();
    let mut runs: Vec<String> = std::fs::read_dir(root.join("runs"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with("vary-").then(|| format!("runs/{name}"))
        })
        .collect();
    runs.sort();
    for run in runs {
        text.push_str(&format!("# run: {run}\n# stage: {VARIANTS_STAGE}\n"));
    }
    text.push_str(
        "# or tasks made by a run, proposed when it commits:\n# repository: PATH\n\
         # documents: PATH\n# sessions: PATH\n# author: brain:Qwen/Qwen3-8B\n",
    );
    text
}

/// What the import document `text` asks for, or every problem with it.
fn ask(root: &Path, text: &str) -> Result<Ask, Vec<String>> {
    let map = options(text, "import", &KEYS)?;
    let directories: Vec<String> = match map.get("directories") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Sequence(items)) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| vec!["directories names a path that is not text".to_owned()])
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(vec!["directories is not a list of paths".into()]),
    };
    let generators: Vec<&str> = ["repository", "documents", "sessions"]
        .into_iter()
        .filter(|k| given(&map, k).is_some())
        .collect();
    let stated_run = given(&map, "run").is_some() || given(&map, "stage").is_some();
    let sources = generators.len() + usize::from(!directories.is_empty()) + usize::from(stated_run);
    if sources > 1 {
        return Err(vec![
            "import from one source: directories, a run's stage, a repository, documents or \
             sessions"
                .into(),
        ]);
    }
    let mut problems = Vec::new();
    for (key, needs) in [
        ("revision", "repository"),
        ("redact", "sessions"),
        ("usage_policy", "sessions"),
    ] {
        if given(&map, key).is_some() && generators.first() != Some(&needs) {
            problems.push(format!("{key} is an option of {needs}"));
        }
    }
    if !problems.is_empty() {
        return Err(problems);
    }
    if let Some(generator) = generators.first() {
        return generate(&map, generator).map(Ask::Generate);
    }
    propose(root, &map, directories).map(Ask::Propose)
}

/// The run that makes tasks from `generator`, as `map` states it.
fn generate(map: &Mapping, generator: &str) -> Result<GenerateRequest, Vec<String>> {
    let path = PathBuf::from(given(map, generator).unwrap_or_default());
    let redact = match given(map, "redact").as_deref() {
        None | Some("false") => false,
        Some("true") => true,
        Some(other) => return Err(vec![format!("redact is true or false, not {other}")]),
    };
    let from = match generator {
        "repository" => GenerateFrom::Repository {
            path,
            revision: given(map, "revision"),
            max_tasks: None,
        },
        "documents" => GenerateFrom::Documents(path),
        _ => GenerateFrom::Sessions {
            path,
            redact,
            usage_policy: given(map, "usage_policy"),
        },
    };
    Ok(GenerateRequest {
        from,
        author: given(map, "author"),
        environment: given(map, "environment"),
        seed: None,
        out: None,
    })
}

/// The directories, or the run and its stage, `map` proposes from.
fn propose(
    root: &Path,
    map: &Mapping,
    directories: Vec<String>,
) -> Result<ImportSource, Vec<String>> {
    match (given(map, "run"), given(map, "stage")) {
        (Some(run), Some(stage)) => Ok(ImportSource::Stage {
            run: root.join(run),
            stage,
        }),
        (Some(_), None) => Err(vec![
            "stage is missing: the run's stage that made the tasks".into(),
        ]),
        (None, Some(_)) => Err(vec![
            "run is missing: the run whose stage made the tasks".into()
        ]),
        (None, None) if directories.is_empty() => Err(vec![
            "name a directory of tasks (directories), a run and its stage, or a repository, \
             documents or sessions to make tasks from"
                .into(),
        ]),
        (None, None) => Ok(ImportSource::Directories(
            directories.iter().map(|d| root.join(d)).collect(),
        )),
    }
}

/// Whether the import `text` asks for tasks made by a run, which is started
/// rather than saved.
pub(super) fn generates(root: &Path, text: &str) -> bool {
    matches!(ask(root, text), Ok(Ask::Generate(_)))
}

/// Starts the run the import `text` asks for as a detached job of
/// `controller`; its tasks are proposed when it commits.
pub(super) fn import_start(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    text: &str,
) -> Result<Detached, String> {
    let Ok(Ask::Generate(request)) = ask(&config.working_dir, text) else {
        return Err("the import makes no tasks by a run".into());
    };
    let planned =
        proposals::plan_generated(config, &request).map_err(|e| clean_line(&e.to_string()))?;
    match proposals::start_generated(config, &planned, Launch::Detached { jobs, controller })
        .map_err(|e| clean_line(&e.to_string()))?
    {
        Started::Detached(detached) => Ok(detached),
        _ => Err("the run was not started as a detached job".into()),
    }
}

/// The plan of the run `request` asks for, in lines.
fn generated_preview(config: &Config, request: &GenerateRequest) -> Result<Vec<String>, String> {
    let planned = proposals::plan_generated(config, request).map_err(|e| e.to_string())?;
    let plan = &planned.plan;
    let root = &config.working_dir;
    let shown = |p: &Path| p.strip_prefix(root).unwrap_or(p).display().to_string();
    let mut preview = vec![
        format!("run {} makes tasks", shown(&plan.run)),
        format!("the run computes {} stages:", plan.stages.len()),
    ];
    preview.extend(
        plan.stages
            .iter()
            .map(|stage| format!("  {} {}", stage.key, stage.operation)),
    );
    preview.push(format!(
        "the tasks of its stage {} are proposed when it commits",
        plan.stage
    ));
    preview.push(format!(
        "it keeps this recipe as {}:",
        shown(&plan.recipe_file)
    ));
    preview.extend(plan.recipe.lines().map(|l| format!("  {l}")));
    Ok(preview.iter().map(|l| clean_line(l)).collect())
}

/// Every problem with the import `text` asks for, or what it would
/// propose and refuse (the plan of the run that makes tasks, when it asks
/// for one); nothing is kept.
pub(super) fn import_check(config: &Config, text: &str) -> (Vec<String>, Vec<String>) {
    let root = config.working_dir.as_path();
    let previewed = match ask(root, text) {
        Err(problems) => Err(problems),
        Ok(Ask::Generate(request)) => {
            return match generated_preview(config, &request) {
                Ok(preview) => (Vec::new(), preview),
                Err(why) => (vec![clean_line(&why)], Vec::new()),
            }
        }
        Ok(Ask::Propose(source)) => {
            proposals::preview_import(root, &source).map_err(|e| vec![e.to_string()])
        }
    };
    match previewed {
        Err(problems) => (problems.iter().map(|p| clean_line(p)).collect(), Vec::new()),
        Ok(found) if found.proposed.is_empty() && found.known.is_empty() => (
            vec![if found.refused.is_empty() {
                "no task is there: a task is a folder holding a task.toml, or a task manifest"
                    .to_owned()
            } else {
                clean_line(&format!(
                    "every task there is refused: {}",
                    found
                        .refused
                        .iter()
                        .map(|r| r.reason.clone())
                        .collect::<Vec<_>>()
                        .join("; ")
                ))
            }],
            Vec::new(),
        ),
        Ok(found) => (Vec::new(), found_lines(root, &found)),
    }
}

/// What a proposing call found, in lines.
fn found_lines(root: &Path, found: &Proposed) -> Vec<String> {
    let mut lines = vec![format!(
        "proposes {} task{}, each kept until it is admitted or rejected:",
        found.proposed.len(),
        if found.proposed.len() == 1 { "" } else { "s" }
    )];
    lines.extend(found.proposed.iter().map(|p| format!("  {}", p.id)));
    if !found.known.is_empty() {
        lines.push(format!("{} proposed before:", found.known.len()));
        lines.extend(found.known.iter().map(|p| format!("  {}", p.id)));
    }
    if !found.refused.is_empty() {
        lines.push(format!("refuses {}:", found.refused.len()));
        lines.extend(found.refused.iter().map(|r| {
            let path = r.path.strip_prefix(root).unwrap_or(&r.path);
            format!("  {}: {}", path.display(), r.reason)
        }));
    }
    lines.iter().map(|l| clean_line(l)).collect()
}

/// Imports what `text` names as proposals; what was proposed, in words.
pub(super) fn import_save(root: &Path, text: &str) -> Result<String, String> {
    let source = match ask(root, text).map_err(|p| clean_line(&p.join("; ")))? {
        Ask::Propose(source) => source,
        Ask::Generate(_) => return Err("a run that makes tasks is started, not saved".into()),
    };
    let found = proposals::import_tasks(root, &source).map_err(|e| clean_line(&e.to_string()))?;
    Ok(clean_line(&format!(
        "proposed {} task{} ({} before, {} refused); each waits under Proposed tasks to be \
         admitted or rejected",
        found.proposed.len(),
        if found.proposed.len() == 1 { "" } else { "s" },
        found.known.len(),
        found.refused.len()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_made_by_a_run_are_planned_from_one_source_and_its_options() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        splinter_sdk::project::init(root).unwrap();
        std::fs::write(
            root.join("connections.yaml"),
            "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("notes")).unwrap();
        std::fs::write(root.join("notes/a.md"), "# a\n\ntext\n").unwrap();
        let mut config = Config::from_vars(|_| None, &root.join(".home"));
        config.working_dir = root.to_path_buf();

        let (problems, preview) =
            import_check(&config, "documents: notes\nauthor: hosted:org/author\n");
        assert_eq!(problems, Vec::<String>::new());
        assert!(preview[0].contains("makes tasks"), "{preview:?}");
        assert!(
            preview
                .iter()
                .any(|l| l.contains("proposed when it commits")),
            "{preview:?}"
        );
        assert!(generates(
            root,
            "documents: notes\nauthor: hosted:org/author\n"
        ));
        assert!(!generates(root, "directories: [notes]\n"));

        let (problems, _) = import_check(&config, "documents: notes\n");
        assert!(problems[0].contains("author is missing"), "{problems:?}");
        let (problems, _) = import_check(&config, "documents: notes\nsessions: s\n");
        assert!(problems[0].contains("one source"), "{problems:?}");
        let (problems, _) = import_check(&config, "documents: notes\nrevision: HEAD\n");
        assert!(
            problems[0].contains("revision is an option of repository"),
            "{problems:?}"
        );
        assert!(
            import_save(root, "documents: notes\nauthor: hosted:org/author\n")
                .unwrap_err()
                .contains("started")
        );
    }
}
