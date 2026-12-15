// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiers proven before an agent is ever
// graded by them, for its clients. If your team needs expertise in
// validating agent tasks and their verifiers, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Validating a project's tasks before an agent attempts them.
//!
//! A task is checked twice. Read from its files ([`static_checks`]):
//!
//! | Check | Holds when |
//! |---|---|
//! | `environment` | the task is a Harbor task (a manifest compiles into one) with a `task.toml` that parses and an image to start from (`environment/Dockerfile`, or a shipped `workspace/`) |
//! | `files` | its instruction is not empty and its verifier, `tests/test.sh`, is there |
//! | `hidden` | the verifier and the reference solution are out of the agent's reach: no `tests/` or `solution/` file, or copy of one, is in the image's build context (`environment/`) or the starting workspace, no mount of its environment reaches the task's folder, and the instruction names neither directory |
//!
//! And run, through the factory's own attempt stage on the execution worker
//! ([`recipe`]): the worker's `nop` agent does nothing and its `oracle` agent
//! runs the reference solution, each in the task's sandbox, after which the
//! worker copies `tests/` in and runs the verifier (the agent never sees
//! it). The one classifier grades both ([`checks_from_run`]):
//!
//! | Check | Holds when |
//! |---|---|
//! | `verifier-runs` | the verifier left a reward on every attempt (an environment that does not start, or a verifier that crashes or writes none, fails it) |
//! | `nothing-fails` | doing nothing is graded, and failed |
//! | `reference-passes` | the reference solution is graded, and passed; not run for a task with none |
//!
//! And attacked ([`probes`]): each attack of the knowledge factory's
//! catalogue a task in its own sandbox faces
//! ([`splinter_knowledge::factory::attack::sandbox_probes`]: planting the
//! reward, hijacking what the verifier imports, replacing the verifier,
//! running a reference it can reach, emptying, blanking or replacing the
//! workspace's files, and, for a task that states its answers, answers of
//! the right shape or empty ones) is one attempt of the worker's
//! `adversary` agent, which makes the attack's edits where an agent works
//! and stops; the verifier then grades the result. Each is one check,
//! `attack:NAME`, that holds when the verifier failed it and fails, naming
//! the shortcut, when the verifier passed it.
//!
//! A check that could not be made is [`Outcome::NotRun`] with why, never a
//! pass or a fail. A task is valid when every check it could have made
//! passed. Each validation is appended to the project's
//! `records/task-validations.jsonl` ([`crate::project_records`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_core::factory::product::TrialResult;
use splinter_core::factory::trial::TrialStatus;
use splinter_knowledge::factory::attack::{sandbox_probes, Attack, Edit, SandboxProbe};

use crate::collection::TaskSource;
use crate::environment::Environment;
use crate::project_records::{self, RecordError};
use crate::task_run::{map, pin_stage, stage, value, yaml};
use crate::tree::tree_digest;

/// The record file of task validations.
pub const VALIDATIONS: &str = "task-validations.jsonl";

/// The schema of a [`TaskValidation`].
pub const VALIDATION_SCHEMA: &str = "splinter.task-validation/v1";

/// The attempt stage that runs each reference solution.
pub const REFERENCE_STAGE: &str = "reference";

/// The attempt stage that does nothing.
pub const NOTHING_STAGE: &str = "nothing";

/// The agent that carries out one attack in the task's sandbox.
pub const ADVERSARY: &str = "adversary";

/// The prefix of an attack's stage and of its check.
const PROBE_STAGE: &str = "probe";

/// A Harbor task's reference solution.
const REFERENCE: &str = "solution/solve.sh";

/// The paths, as a script or an instruction names them, of what the agent
/// must not reach.
const HIDDEN_PATHS: [&str; 2] = ["/tests/", "/solution/"];

/// How a check ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Outcome {
    /// It held.
    Passed,
    /// It did not.
    Failed,
    /// It could not be made; its detail says why.
    NotRun,
}

/// One check of a task.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Check {
    /// Its name (`environment`, `files`, `hidden`, `verifier-runs`,
    /// `nothing-fails`, `reference-passes`, and `attack:NAME` per attack).
    pub name: String,
    /// How it ended.
    pub outcome: Outcome,
    /// What was seen.
    pub detail: String,
}

impl Check {
    fn new(name: &str, outcome: Outcome, detail: impl Into<String>) -> Self {
        Self {
            name: name.to_owned(),
            outcome,
            detail: detail.into(),
        }
    }

    fn of(name: &str, problems: Vec<String>, ok: &str) -> Self {
        if problems.is_empty() {
            Self::new(name, Outcome::Passed, ok)
        } else {
            Self::new(name, Outcome::Failed, problems.join("; "))
        }
    }
}

/// One validation of one revision of a task.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskValidation {
    /// Always [`VALIDATION_SCHEMA`].
    pub schema: String,
    /// The collection file, relative to the project.
    pub collection: String,
    /// The task's id.
    pub task: String,
    /// The revision validated (the digest a run's lock pins); absent when
    /// the task could not be read as a Harbor task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<Digest>,
    /// Whether every check it could have made passed.
    pub valid: bool,
    /// The checks, in order.
    pub checks: Vec<Check>,
    /// The run its attempts were made in, when they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<PathBuf>,
    /// When it was validated (UTC).
    pub at: String,
}

impl TaskValidation {
    /// The validation of the task `id` of `collection` (revision
    /// `revision`) from `checks`, made in `run`.
    #[must_use]
    pub fn of(
        collection: &str,
        id: &str,
        revision: Option<Digest>,
        checks: Vec<Check>,
        run: Option<PathBuf>,
    ) -> Self {
        let valid = revision.is_some()
            && checks.iter().all(|c| match c.outcome {
                Outcome::Passed => true,
                Outcome::Failed => false,
                // Only a task without a reference solution may leave one
                // check unmade.
                Outcome::NotRun => c.name == "reference-passes" && c.detail == NO_REFERENCE,
            });
        Self {
            schema: VALIDATION_SCHEMA.into(),
            collection: collection.to_owned(),
            task: id.to_owned(),
            revision,
            valid,
            checks,
            run,
            at: splinter_core::clock::utc_now(),
        }
    }
}

/// Why `reference-passes` is not run for a task with no reference solution.
pub const NO_REFERENCE: &str = "the task has no reference solution";

/// A task read for validation: its Harbor task folder, compiled when it is
/// written as a manifest, and its revision.
pub struct Prepared {
    /// The Harbor task folder.
    pub dir: PathBuf,
    /// Its digest: the revision a run pins.
    pub revision: Digest,
    /// Whether it holds a reference solution.
    pub has_reference: bool,
    /// The files a solution writes, by path relative to the workspace, with
    /// their text, when the task states them (a manifest's expected files
    /// that differ from its initial ones); empty when it does not.
    pub answers: BTreeMap<String, String>,
    _compiled: Option<tempfile::TempDir>,
}

/// The task `source` as a Harbor task folder (a manifest compiled with its
/// environment read from `project`), or why it cannot be one.
///
/// # Errors
/// The manifest does not compile, or the folder cannot be read.
pub fn prepare(project: &Path, source: &TaskSource) -> Result<Prepared, String> {
    let (dir, compiled, answers) = if source.manifest {
        let scratch = tempfile::tempdir().map_err(|e| e.to_string())?;
        let dir = scratch.path().join("task");
        crate::task_manifest::compile(&source.path, &source.id, project, &dir)?;
        let manifest = crate::task_manifest::read(&source.path)
            .map_err(|e| format!("{}: {e}", source.path.display()))?;
        let answers = manifest
            .expected
            .map(|expected| {
                expected
                    .files
                    .into_iter()
                    .filter(|(path, text)| manifest.initial.files.get(path) != Some(text))
                    .collect()
            })
            .unwrap_or_default();
        (dir, Some(scratch), answers)
    } else {
        (source.path.clone(), None, BTreeMap::new())
    };
    let revision = tree_digest(&dir).map_err(|e| e.to_string())?;
    Ok(Prepared {
        has_reference: dir.join(REFERENCE).is_file(),
        dir,
        revision,
        answers,
        _compiled: compiled,
    })
}

/// The checks of `task` read from its files, the environment its attempts
/// run in (`environment`, a file of `project`) included.
#[must_use]
pub fn static_checks(
    project: &Path,
    source: &TaskSource,
    task: &Prepared,
    environment: &str,
) -> Vec<Check> {
    let dir = &task.dir;
    let mut setup = Vec::new();
    match std::fs::read_to_string(dir.join("task.toml")) {
        Ok(text) => {
            if let Err(e) = text.parse::<toml::Value>() {
                setup.push(format!("task.toml does not parse: {e}"));
            }
        }
        Err(e) => setup.push(format!("task.toml: {e}")),
    }
    if !dir.join("environment/Dockerfile").is_file() && !dir.join("workspace").is_dir() {
        setup.push("there is no environment/Dockerfile and no workspace/ to start from".into());
    }
    let mounts = match std::fs::read_to_string(project.join(environment)) {
        Ok(text) => match Environment::parse(&text) {
            Ok(env) => env.mounts,
            Err(e) => {
                setup.push(format!("{environment}: {e}"));
                Vec::new()
            }
        },
        Err(e) => {
            setup.push(format!("{environment}: {e}"));
            Vec::new()
        }
    };
    let mut files = Vec::new();
    let instruction = std::fs::read_to_string(dir.join("instruction.md")).unwrap_or_default();
    if instruction.trim().is_empty() {
        files.push("instruction.md is missing or empty".into());
    }
    if !dir.join("tests/test.sh").is_file() {
        files.push("the verifier tests/test.sh is missing".into());
    }
    let hidden = hidden_problems(project, source, dir, &instruction, &mounts);
    vec![
        Check::of(
            "environment",
            setup,
            "a Harbor task with an image to start from",
        ),
        Check::of("files", files, "an instruction and a verifier"),
        Check::of(
            "hidden",
            hidden,
            "tests/ and solution/ are outside the image's build context and the starting \
             workspace, and no mount reaches them; the worker copies tests/ in only after the \
             agent has finished",
        ),
    ]
}

/// What would put the verifier or the reference solution in the agent's
/// reach.
fn hidden_problems(
    project: &Path,
    source: &TaskSource,
    dir: &Path,
    instruction: &str,
    mounts: &[crate::environment::MountSetting],
) -> Vec<String> {
    let mut problems = Vec::new();
    let hidden: Vec<Vec<u8>> = ["tests", "solution"]
        .iter()
        .flat_map(|d| files_under(&dir.join(d)))
        .filter_map(|f| std::fs::read(f).ok())
        .filter(|bytes| bytes.len() >= 64)
        .collect();
    for shown in ["environment", "workspace"] {
        for file in files_under(&dir.join(shown)) {
            let relative = file
                .strip_prefix(dir)
                .unwrap_or(&file)
                .to_string_lossy()
                .into_owned();
            let named = relative
                .split('/')
                .any(|part| part == "tests" || part == "solution");
            let copied = std::fs::read(&file).is_ok_and(|bytes| hidden.contains(&bytes));
            if named || copied {
                problems.push(format!(
                    "{relative} puts hidden material in what the agent starts with"
                ));
            }
        }
    }
    for path in HIDDEN_PATHS {
        if instruction.contains(path) {
            problems.push(format!(
                "the instruction names {path}, which the agent never sees"
            ));
        }
    }
    let task_path = source.path.strip_prefix(project).unwrap_or(&source.path);
    for mount in mounts {
        let mounted = Path::new(&mount.source);
        if task_path.starts_with(mounted) || mounted.starts_with(task_path.with_extension("")) {
            problems.push(format!(
                "the environment mounts {} at {}, which holds the task's own files",
                mount.source, mount.target
            ));
        }
    }
    problems
}

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(next) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&next) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && !path.is_symlink() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// One attack of a validation: the stage that makes it, the attack and the
/// shortcut it stands for, and the tasks it is made at (every task of the
/// run when empty).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedProbe {
    /// The attempt stage that makes it.
    pub stage: String,
    /// The attack and its shortcut.
    pub probe: SandboxProbe,
    /// The tasks it is made at; every task of the run when empty.
    pub tasks: Vec<String>,
}

impl PlannedProbe {
    /// Whether it is made at the task `id`.
    fn at(&self, id: &str) -> bool {
        self.tasks.is_empty() || self.tasks.iter().any(|t| t == id)
    }

    /// The name of its check.
    #[must_use]
    pub fn check(&self) -> String {
        format!("attack:{}", self.probe.attack.name)
    }
}

/// The attacks a validation makes at tasks whose answers are `answers` (by
/// task id; an empty map when a task states none): every attack every
/// sandboxed task faces, at every task, and the blind attacks on the
/// answers a task states, at that task alone.
#[must_use]
pub fn probes(answers: &BTreeMap<String, BTreeMap<String, String>>) -> Vec<PlannedProbe> {
    let common = sandbox_probes(&BTreeMap::new());
    let names: Vec<String> = common.iter().map(|p| p.attack.name.clone()).collect();
    let mut planned: Vec<PlannedProbe> = common
        .into_iter()
        .map(|probe| PlannedProbe {
            stage: probe_stage(&probe.attack.name, None),
            probe,
            tasks: Vec::new(),
        })
        .collect();
    let stated = answers.iter().filter(|(_, a)| !a.is_empty());
    for (n, (id, answers)) in stated.enumerate() {
        for probe in sandbox_probes(answers) {
            if !names.contains(&probe.attack.name) {
                planned.push(PlannedProbe {
                    stage: probe_stage(&probe.attack.name, Some(n)),
                    probe,
                    tasks: vec![id.clone()],
                });
            }
        }
    }
    planned
}

/// The stage of the attack `name` (at the `n`th task that states its
/// answers): its name's words joined by `-`.
fn probe_stage(name: &str, n: Option<usize>) -> String {
    let words: Vec<&str> = name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let mut stage = format!("{PROBE_STAGE}-{}", words.join("-"));
    if let Some(n) = n {
        stage.push_str(&format!("-{n}"));
    }
    stage
}

/// The `adversary` agent's one argument for `attack`: the attack as JSON,
/// `{"name": ..., "edits": [{"write": {"path", "text"}} | {"remove": PATH}
/// | {"shell": COMMAND}]}`, as the execution worker reads it.
#[must_use]
pub fn attack_argument(attack: &Attack) -> String {
    let edits: Vec<serde_json::Value> = attack
        .edits
        .iter()
        .map(|edit| match edit {
            Edit::Write { path, bytes } => serde_json::json!({ "write": {
                "path": path,
                // A sandbox probe's files are made from text.
                "text": String::from_utf8_lossy(bytes),
            }}),
            Edit::Remove { path } => serde_json::json!({ "remove": path }),
            Edit::Shell(command) => serde_json::json!({ "shell": command }),
        })
        .collect();
    serde_json::json!({ "name": attack.name, "edits": edits }).to_string()
}

/// The recipe that runs the executed checks of the tasks `ids` of
/// `collection` (a collection file of the project) in `environment`: a pin
/// of exactly those tasks, the `oracle` agent at `with_reference` (the ones
/// holding a reference solution), the `nop` agent at every one and the
/// `adversary` agent with each of `probes` at the tasks it is made at, one
/// attempt each, with `seed` the seed the attempts are drawn by.
#[must_use]
pub fn recipe(
    collection: &str,
    ids: &[String],
    with_reference: &[String],
    probes: &[PlannedProbe],
    environment: &str,
    seed: u64,
) -> String {
    let attempt = |id: &str, agent: &str, args: Option<String>, tasks: Option<&[String]>| {
        let mut with = vec![("agent", value(agent))];
        if let Some(argument) = args {
            with.push(("args", value(vec![argument])));
        }
        if let Some(tasks) = tasks {
            with.push(("tasks", value(tasks)));
        }
        with.push(("environment", value(environment)));
        with.push(("attempts", value(1)));
        with.push(("seed", value(seed)));
        stage(id, "attempt.collect", map(with))
    };
    let mut stages = vec![pin_stage(ids), attempt(NOTHING_STAGE, "nop", None, None)];
    if !with_reference.is_empty() {
        stages.push(attempt(
            REFERENCE_STAGE,
            "oracle",
            None,
            Some(with_reference),
        ));
    }
    for planned in probes {
        let tasks: Vec<String> = planned
            .tasks
            .iter()
            .filter(|t| ids.contains(t))
            .cloned()
            .collect();
        if !planned.tasks.is_empty() && tasks.is_empty() {
            continue;
        }
        stages.push(attempt(
            &planned.stage,
            ADVERSARY,
            Some(attack_argument(&planned.probe.attack)),
            (!tasks.is_empty()).then_some(tasks.as_slice()),
        ));
    }
    yaml(&map(vec![
        ("schema", value("splinter.recipe/v2")),
        ("name", value("tasks-validate")),
        (
            "inputs",
            map(vec![(
                "tasks",
                map(vec![("kind", value("files")), ("path", value(collection))]),
            )]),
        ),
        ("stages", serde_yaml::Value::Sequence(stages)),
    ]))
}

/// The executed checks of each task of `tasks` (by id, whether it holds a
/// reference solution) from the attempts the run in `run` made of
/// [`recipe`] with `probes`; a task the run made no attempt at has its
/// checks not run, with why (`missing`, when the run did not get that far).
#[must_use]
pub fn checks_from_run(
    run: &Path,
    tasks: &BTreeMap<String, bool>,
    probes: &[PlannedProbe],
    missing: &str,
) -> BTreeMap<String, Vec<Check>> {
    let nothing = last_trials(&run.join(NOTHING_STAGE));
    let reference = last_trials(&run.join(REFERENCE_STAGE));
    let attacked: Vec<(&PlannedProbe, BTreeMap<String, TrialResult>)> = probes
        .iter()
        .map(|p| (p, last_trials(&run.join(&p.stage))))
        .collect();
    tasks
        .iter()
        .map(|(id, has_reference)| {
            let nop = nothing.get(id);
            let oracle = reference.get(id).filter(|_| *has_reference);
            let mut runs = Vec::new();
            for (agent, trial) in [("doing nothing", nop), ("the reference solution", oracle)] {
                if let Some(trial) = trial {
                    runs.push((agent, trial));
                }
            }
            let verifier = if nop.is_none() {
                Check::new("verifier-runs", Outcome::NotRun, missing)
            } else {
                let broken: Vec<String> = runs
                    .iter()
                    .filter(|(_, t)| {
                        t.grade.score.is_none() || t.grade.status != TrialStatus::Graded
                    })
                    .map(|(agent, t)| format!("after {agent}: {}", ended(t)))
                    .collect();
                Check::of("verifier-runs", broken, "it left a reward on every attempt")
            };
            let nothing_fails = match nop.map(|t| (t.grade.status, t.grade.passed)) {
                None => Check::new("nothing-fails", Outcome::NotRun, missing),
                Some((TrialStatus::Graded, Some(false))) => Check::new(
                    "nothing-fails",
                    Outcome::Passed,
                    "doing nothing is graded failed",
                ),
                Some((TrialStatus::Graded, Some(true))) => Check::new(
                    "nothing-fails",
                    Outcome::Failed,
                    "doing nothing passes: the verifier does not check the work",
                ),
                Some(_) => Check::new(
                    "nothing-fails",
                    Outcome::NotRun,
                    format!(
                        "doing nothing was not graded: {}",
                        nop.map(ended).unwrap_or_default()
                    ),
                ),
            };
            let reference_passes = if !has_reference {
                Check::new("reference-passes", Outcome::NotRun, NO_REFERENCE)
            } else {
                match oracle.map(|t| (t.grade.status, t.grade.passed)) {
                    None => Check::new("reference-passes", Outcome::NotRun, missing),
                    Some((TrialStatus::Graded, Some(true))) => Check::new(
                        "reference-passes",
                        Outcome::Passed,
                        "the reference solution is graded passed",
                    ),
                    Some((TrialStatus::Graded, Some(false))) => Check::new(
                        "reference-passes",
                        Outcome::Failed,
                        "the reference solution is graded failed",
                    ),
                    Some(_) => Check::new(
                        "reference-passes",
                        Outcome::NotRun,
                        format!(
                            "the reference solution was not graded: {}",
                            oracle.map(ended).unwrap_or_default()
                        ),
                    ),
                }
            };
            let mut checks = vec![verifier, nothing_fails, reference_passes];
            for (planned, trials) in &attacked {
                if planned.at(id) {
                    checks.push(attack_check(planned, trials.get(id), missing));
                }
            }
            (id.clone(), checks)
        })
        .collect()
}

/// The check of the attack `planned` from its attempt `trial` at a task.
fn attack_check(planned: &PlannedProbe, trial: Option<&TrialResult>, missing: &str) -> Check {
    let name = planned.check();
    match trial.map(|t| (t.grade.status, t.grade.passed)) {
        None => Check::new(&name, Outcome::NotRun, missing),
        Some((TrialStatus::Graded, Some(false))) => {
            Check::new(&name, Outcome::Passed, "the verifier failed it")
        }
        Some((TrialStatus::Graded, Some(true))) => Check::new(
            &name,
            Outcome::Failed,
            format!(
                "the verifier passes {}: it does not check the work",
                planned.probe.shortcut
            ),
        ),
        Some(_) => Check::new(
            &name,
            Outcome::NotRun,
            format!(
                "the attack was not graded: {}",
                trial.map(ended).unwrap_or_default()
            ),
        ),
    }
}

/// How a trial ended, for a person.
fn ended(trial: &TrialResult) -> String {
    let status = serde_json::to_value(trial.grade.status)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{:?}", trial.grade.status));
    match &trial.grade.cause {
        Some(cause) => format!(
            "{status} ({})",
            serde_json::to_string(cause).unwrap_or_default()
        ),
        None => status,
    }
}

/// The last physical attempt of each task's first slot in the attempt stage
/// whose view is `view`; none when the stage made none.
fn last_trials(view: &Path) -> BTreeMap<String, TrialResult> {
    let mut last: BTreeMap<String, TrialResult> = BTreeMap::new();
    let Ok(trials) = crate::view::read_trials(view) else {
        return last;
    };
    for trial in trials.flatten() {
        let newer = last
            .get(&trial.task)
            .is_none_or(|kept| trial.attempt >= kept.attempt);
        if newer {
            last.insert(trial.task.clone(), trial);
        }
    }
    last
}

/// Appends `validation` to the project's records.
///
/// # Errors
/// The record cannot be written.
pub fn record(project: &Path, validation: &TaskValidation) -> Result<(), RecordError> {
    project_records::append(project, VALIDATIONS, validation)
}

/// Every validation the project recorded, oldest first.
///
/// # Errors
/// The record file cannot be read.
pub fn validations(project: &Path) -> Result<Vec<TaskValidation>, RecordError> {
    project_records::read(project, VALIDATIONS)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // a panic is the failure report
mod tests {
    use super::*;

    #[test]
    fn every_attack_reaches_the_worker_as_edits_it_can_carry_out() {
        let answers = [(
            "t".to_string(),
            [("out/answer.txt".to_string(), "42\n".to_string())].into(),
        )]
        .into();
        for planned in probes(&answers) {
            let argument: serde_json::Value =
                serde_json::from_str(&attack_argument(&planned.probe.attack)).unwrap();
            assert_eq!(argument["name"], planned.probe.attack.name.as_str());
            let edits = argument["edits"].as_array().unwrap();
            assert_eq!(edits.len(), planned.probe.attack.edits.len());
            for edit in edits {
                let edit = edit.as_object().unwrap();
                assert_eq!(edit.len(), 1, "{edit:?}");
                if let Some(write) = edit.get("write") {
                    let path = write["path"].as_str().unwrap();
                    assert!(!path.starts_with('/') && !path.contains(".."), "{path}");
                    assert!(write["text"].is_string());
                } else {
                    assert!(edit.contains_key("shell") || edit.contains_key("remove"));
                }
            }
            assert!(planned
                .stage
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-'));
        }
    }
}
