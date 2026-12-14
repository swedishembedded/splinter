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
//! (`authoring::revise_task`); tasks validated by `splinter tasks validate`
//! as a process of its own;
//! chosen tasks run from a request document (`authoring::plan_tasks_run`,
//! `authoring::start_tasks_run`), planned on every edit and started as a
//! detached job.

use std::path::Path;

use splinter_sdk::authoring::{
    self, Launch, RunRequest, Started, TaskManifest, Validated, DEFAULT_COLLECTION,
    DEFAULT_ENVIRONMENT,
};
use splinter_sdk::project::{ControllerCommand, Detached};
use splinter_sdk::{report, Config, Jobs};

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

/// A run of chosen tasks as its form's document states it: the options
/// of `splinter tasks run`, by the same names.
struct RunDocument {
    tasks: Vec<String>,
    agent: String,
    model: Option<String>,
    environment: Option<String>,
    attempts: u32,
    seed: Option<u64>,
    out: Option<String>,
}

/// The names a run's document may hold.
const RUN_KEYS: [&str; 7] = [
    "tasks",
    "agent",
    "model",
    "environment",
    "attempts",
    "seed",
    "out",
];

impl RunDocument {
    /// The run `text` states, or every problem with it.
    fn parse(text: &str) -> Result<Self, Vec<String>> {
        use serde_yaml::Value;
        let doc: Value =
            serde_yaml::from_str(text).map_err(|e| vec![format!("the run does not parse: {e}")])?;
        let map = doc
            .as_mapping()
            .ok_or_else(|| vec!["the run is not a mapping of options".to_owned()])?;
        let mut problems = Vec::new();
        for key in map.keys() {
            let name = key.as_str().unwrap_or_default();
            if !RUN_KEYS.contains(&name) {
                problems.push(format!(
                    "unknown option {name:?} (the options are {})",
                    RUN_KEYS.join(", ")
                ));
            }
        }
        let text_of = |name: &str| -> Option<String> {
            match map.get(name)? {
                Value::String(s) => Some(s.clone()),
                Value::Null => None,
                other => Some(serde_json::to_string(other).unwrap_or_default()),
            }
        };
        let number = |name: &str, problems: &mut Vec<String>| -> Option<u64> {
            match map.get(name)? {
                Value::Null => None,
                value => value.as_u64().or_else(|| {
                    problems.push(format!("{name} is not a whole number"));
                    None
                }),
            }
        };
        let tasks = match map.get("tasks") {
            Some(Value::Sequence(items)) => items
                .iter()
                .filter_map(|item| match item.as_str() {
                    Some(task) => Some(task.to_owned()),
                    None => {
                        problems.push("tasks names a task that is not text".into());
                        None
                    }
                })
                .collect(),
            _ => {
                problems.push("tasks is not a list of tasks (COLLECTION:ID)".into());
                Vec::new()
            }
        };
        let agent = text_of("agent").unwrap_or_else(|| {
            problems.push("agent is missing: a profile of the project or sven".into());
            String::new()
        });
        let attempts = number("attempts", &mut problems).unwrap_or(1);
        let seed = number("seed", &mut problems);
        let run = Self {
            tasks,
            agent,
            model: text_of("model"),
            environment: text_of("environment"),
            attempts: u32::try_from(attempts).unwrap_or(u32::MAX),
            seed,
            out: text_of("out"),
        };
        if problems.is_empty() {
            Ok(run)
        } else {
            Err(problems)
        }
    }
}

/// The fields of a run's form.
pub(super) fn run_fields() -> Vec<DocField> {
    vec![
        DocField::new(&["tasks"], "list of tasks", "the tasks, as COLLECTION:ID, all of one collection", true),
        DocField::new(
            &["agent"],
            "profile or agent",
            "a profile of the project (profiles/NAME.yaml) or an agent the worker runs by name (sven, claude-code)",
            false,
        ),
        DocField::new(
            &["model"],
            "ROLE=REF",
            "the model the agent is given (policy=brain:Qwen/Qwen3-4B); left out for an agent that brings its own",
            false,
        ),
        DocField::new(&["environment"], "path", "the environment file the attempts run in", false),
        DocField::new(&["attempts"], "count", "attempts per task", true),
        DocField::new(&["seed"], "number", "the seed the attempts are drawn by (drawn when left out)", true),
        DocField::new(&["out"], "path", "the run directory (runs/tasks-HEX, named by the recipe, when left out)", false),
    ]
}

/// The document a run of `tasks` starts from.
pub(super) fn run_starter(tasks: &[String]) -> String {
    let listed: Vec<String> = tasks
        .iter()
        .map(|t| serde_json::to_string(t).unwrap_or_default())
        .collect();
    format!(
        "tasks: [{}]\nagent: sven\nenvironment: {DEFAULT_ENVIRONMENT}\nattempts: {}\n",
        listed.join(", "),
        authoring::DEFAULT_ATTEMPTS
    )
}

/// The run `text` asks for, planned; nothing runs.
fn planned(config: &Config, text: &str) -> Result<authoring::PlannedRun, Vec<String>> {
    let document = RunDocument::parse(text)?;
    let model = match document.model.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(given) => match given.split_once('=') {
            Some((role, model)) if !role.is_empty() && !model.is_empty() => {
                Some((role.to_owned(), model.to_owned()))
            }
            _ => return Err(vec![format!("model {given:?} is not ROLE=REF")]),
        },
    };
    authoring::plan_tasks_run(
        config,
        &RunRequest {
            tasks: document.tasks,
            model,
            agent: document.agent,
            environment: document.environment,
            attempts: document.attempts,
            seed: document.seed,
            out: document.out.map(Into::into),
        },
    )
    .map_err(|e| vec![e.to_string()])
}

/// Every problem with the run `text` asks for, or its plan: the run, its
/// tasks and seed, each stage, and the recipe it keeps.
pub(super) fn run_check(config: &Config, text: &str) -> (Vec<String>, Vec<String>) {
    match planned(config, text) {
        Err(problems) => (problems.iter().map(|p| clean_line(p)).collect(), Vec::new()),
        Ok(planned) => {
            let plan = &planned.plan;
            let root = &config.working_dir;
            let shown = |p: &Path| p.strip_prefix(root).unwrap_or(p).display().to_string();
            let mut preview = vec![
                format!(
                    "run {} attempts {} of {}",
                    shown(&plan.run),
                    plan.tasks.join(", "),
                    plan.collection
                ),
                format!(
                    "seed {}{}",
                    plan.seed,
                    if plan.seed_drawn {
                        " (drawn; it is drawn anew when the run starts)"
                    } else {
                        ""
                    }
                ),
                format!("the run computes {} stages:", plan.stages.len()),
            ];
            preview.extend(
                plan.stages
                    .iter()
                    .map(|stage| format!("  {} {}", stage.key, stage.operation)),
            );
            preview.push(format!(
                "it keeps this recipe as {}:",
                shown(&plan.recipe_file)
            ));
            preview.extend(plan.recipe.lines().map(|l| format!("  {l}")));
            (Vec::new(), preview.iter().map(|l| clean_line(l)).collect())
        }
    }
}

/// Starts the run `text` asks for as a detached job of `controller`: what
/// was launched, and the seed when it was drawn.
pub(super) fn run_start(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    text: &str,
) -> Result<(Detached, Option<u64>), String> {
    let planned = planned(config, text).map_err(|p| clean_line(&p.join("; ")))?;
    let drawn = planned.plan.seed_drawn.then_some(planned.plan.seed);
    match authoring::start_tasks_run(config, &planned, Launch::Detached { jobs, controller })
        .map_err(|e| clean_line(&e.to_string()))?
    {
        Started::Detached(detached) => Ok((detached, drawn)),
        _ => Err("the run was not started as a detached job".into()),
    }
}

/// The most of a validation's error output a failure quotes.
const ERROR_TAIL: usize = 600;

/// The tasks `tasks` (as `COLLECTION:ID`) validated by `splinter tasks
/// validate` run as `controller`'s program in the project `root`, the
/// result read whole. It runs as a process of its own, whose output is read
/// from pipes: the attempts it makes on the execution worker write to their
/// standard error, which must never reach the workbench's screen.
pub(super) fn validate(
    controller: &ControllerCommand,
    root: &Path,
    tasks: &[String],
) -> Result<Outcome, String> {
    let output = std::process::Command::new(&controller.program)
        .args(&controller.flags)
        .args(["--json", "tasks", "validate"])
        .args(tasks)
        .current_dir(root)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("{}: {e}", controller.program.display()))?;
    let parsed: Option<Validated> = serde_json::from_slice::<serde_json::Value>(&output.stdout)
        .ok()
        .and_then(|value| {
            Some(Validated {
                validations: serde_json::from_value(value.get("validations")?.clone()).ok()?,
                runs: serde_json::from_value(value.get("runs")?.clone()).ok()?,
                seed: value.get("seed").and_then(serde_json::Value::as_u64),
            })
        });
    let Some(validated) = parsed else {
        let error = String::from_utf8_lossy(&output.stderr);
        let tail: String = error
            .chars()
            .rev()
            .take(ERROR_TAIL)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        return Err(clean_line(&format!(
            "`splinter tasks validate` ended {}: {}",
            output.status,
            tail.trim()
        )));
    };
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

        // Run: every problem of the request at once, else its plan.
        let mut config = Config::from_vars(|_| None, &dir.path().join(".home"));
        config.working_dir = root.to_path_buf();
        let (problems, _) = run_check(&config, "tasks: one\nattempts: x\ncolour: red\n");
        assert_eq!(problems.len(), 4, "{problems:?}");
        let starter = run_starter(&[format!("{collection}:{id}")]);
        let (problems, preview) =
            run_check(&config, &starter.replace("attempts: 1", "attempts: 2"));
        assert_eq!(problems, Vec::<String>::new());
        assert!(preview[0].contains("train/001-hello"), "{preview:?}");
        assert!(
            preview.iter().any(|l| l.contains("attempt.collect")),
            "{preview:?}"
        );
    }
}
