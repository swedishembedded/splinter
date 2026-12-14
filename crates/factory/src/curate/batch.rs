// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A policy applied to a selection of trajectories: a factory run with one
//! `curation.grade` or `curation.propose` stage whose items are the
//! trajectories, as many asked at once as the request allows.
//!
//! Each trajectory becomes an item file named by its trace; the policy and
//! the examples are copied beside the items, so the batch's inputs live in
//! the project under `curation/batches/ID/`, named by what they hold. A
//! trajectory already decided under the same policy, examples and input
//! (the same proposal identity; for a grade, the same policy and input) is
//! left out of the run. The run commits each item as it completes; its
//! results are appended to the project's records ([`import_batch`]) when
//! the run ends, however it ends. Run again, a stopped batch resumes the
//! same run (nothing was imported) or plans a smaller one (the rest was),
//! and in neither case asks about a trajectory twice. A batch killed before
//! its run's results were all stored leaves the run named among its inputs
//! (`unstored-run.json`); the next batch planned in the project stores them
//! first.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_yaml::Value as Yaml;
use splinter_core::digest::{digest_of, Digest};

use super::{curation_policy, grading_policy, in_project, item_of, CurateError};
use crate::curation::examples::{self, ExampleInput};
use crate::curation::grading::{self, Grade, Grader};
use crate::curation::item::{CurationItem, GradeSummary};
use crate::curation::proposal::{self, Proposal};
use crate::curation::{file, EXAMPLES_FILE, GRADES_FILE, PROPOSALS_FILE};
use crate::curation_ops::{GRADE, PROPOSE, TRAJECTORY_PORT};
use crate::refine::TrialName;
use crate::resolve::Resolved;
use crate::task_run::{map, value, yaml};

/// The directory of a project its batches' inputs are kept in.
pub const BATCHES_DIR: &str = "curation/batches";
/// How many trajectories a batch asks about at once unless it says.
pub const DEFAULT_CONCURRENCY: usize = 4;
/// The directory of a project its batches' runs go in unless a batch says.
pub const BATCH_RUNS_DIR: &str = "runs/curation";
/// The crash point after each record a batch stores into the project.
const RECORD_STORED: &str = "curation batch: record stored";
/// The file among a batch's inputs that names its run while the run's
/// results are not all stored in the project's records.
const UNSTORED_FILE: &str = "unstored-run.json";

/// What a batch asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchKind {
    /// Grades under a grading policy.
    Grade,
    /// Proposals under a curation policy.
    Propose,
}

impl BatchKind {
    pub(super) fn stage(self) -> &'static str {
        match self {
            Self::Grade => "grade",
            Self::Propose => "propose",
        }
    }
}

/// A batch to run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRequest {
    /// What it asks.
    pub kind: BatchKind,
    /// The policy, by name (`policies/NAME.yaml`) or path.
    pub policy: String,
    /// The trajectories; a trace named twice is asked about once.
    pub selection: Vec<TrialName>,
    /// The model reference the policy's role is bound to
    /// (`brain:Qwen/Qwen3-4B`).
    pub model: String,
    /// How many trajectories are asked about at once.
    pub concurrency: usize,
    /// The run directory, relative to the project; under `runs/curation/`
    /// by the batch's identity when `None`.
    #[serde(default)]
    pub out: Option<PathBuf>,
}

/// A batch planned: what it asks, and what was decided before.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BatchPlan {
    /// Its identity: what it asks, under which policy and examples.
    pub id: Digest,
    /// Its inputs' directory in the project.
    pub inputs: PathBuf,
    /// Its run directory.
    pub run: PathBuf,
    /// The recipe the run carries out; empty when nothing is asked.
    pub recipe: String,
    /// The trajectories asked about.
    pub pending: Vec<TrialName>,
    /// The trajectories already decided under the same identity, by trace.
    pub decided: Vec<Digest>,
}

/// A batch run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BatchReport {
    /// Its plan.
    pub plan: BatchPlan,
    /// The records its run added to the project.
    pub stored: usize,
}

/// Plans the batch `request` asks of `project`: its items, policy and
/// examples written under `curation/batches/ID/`, and the recipe of the run
/// that asks about every trajectory not decided before.
///
/// # Errors
/// The policy, a trial or a record cannot be read; the selection is empty;
/// the concurrency is 0; the inputs cannot be written.
pub fn plan_batch(project: &Path, request: &BatchRequest) -> Result<BatchPlan, CurateError> {
    plan(project, request, true)
}

/// The batch `request` asks of `project` as [`plan_batch`] plans it, with
/// nothing written: what a form shows before the batch starts.
///
/// # Errors
/// As [`plan_batch`], but for writing.
pub fn preview_batch(project: &Path, request: &BatchRequest) -> Result<BatchPlan, CurateError> {
    plan(project, request, false)
}

fn plan(project: &Path, request: &BatchRequest, write: bool) -> Result<BatchPlan, CurateError> {
    if write {
        store_left_over(project)?;
    }
    if request.selection.is_empty() {
        return Err(CurateError::one("a batch selects at least one trajectory"));
    }
    if request.concurrency == 0 {
        return Err(CurateError::one(
            "a batch asks about at least one trajectory at once",
        ));
    }
    let (role, policy_text, policy_digest, grading_name) = match request.kind {
        BatchKind::Grade => {
            let (policy, text) = grading_policy(project, &request.policy)?;
            let role = policy.model.clone().ok_or_else(|| {
                CurateError::one(format!(
                    "policy {} names no model role: grade it by code",
                    policy.name
                ))
            })?;
            (role, text, policy.digest(), None)
        }
        BatchKind::Propose => {
            let (policy, text) = curation_policy(project, &request.policy)?;
            let grading = policy.grading.as_ref().map(|g| g.policy.clone());
            (policy.model.clone(), text, policy.digest(), grading)
        }
    };
    let grades = grading::read(&file(project, GRADES_FILE))?;
    let shown = match request.kind {
        BatchKind::Propose => example_inputs(project, &request.policy)?,
        BatchKind::Grade => Vec::new(),
    };
    let examples_digest = examples::digest(&shown);
    let mut seen = BTreeSet::new();
    let mut items = Vec::new();
    for trial in &request.selection {
        let mut item = item_of(project, trial)?;
        if !seen.insert(item.trace.clone()) {
            continue;
        }
        item.model = Some(request.model.clone());
        if let Some(name) = &grading_name {
            item.grade = summary(project, &grades, name, &item.trace)?;
        }
        items.push((trial.clone(), item));
    }
    let decided_ids: BTreeSet<Digest> = match request.kind {
        BatchKind::Propose => proposal::read(&file(project, PROPOSALS_FILE))?
            .into_iter()
            .map(|p| p.id)
            .collect(),
        BatchKind::Grade => grades
            .iter()
            .filter(|g| matches!(g.grader, Grader::Model { .. }))
            .map(|g| grade_identity(&g.policy.digest, &g.input))
            .collect(),
    };
    let identity = |item: &CurationItem| match request.kind {
        BatchKind::Propose => Proposal::identity(&policy_digest, &examples_digest, &item.digest()),
        BatchKind::Grade => grade_identity(&policy_digest, &item.digest()),
    };
    let (decided, pending): (Vec<_>, Vec<_>) = items
        .into_iter()
        .partition(|(_, item)| decided_ids.contains(&identity(item)));
    let pending_ids: BTreeSet<Digest> = pending.iter().map(|(_, i)| identity(i)).collect();
    let id = digest_of(&(request.kind, &policy_digest, &examples_digest, &pending_ids));
    let short = &id.hex()[..16];
    let inputs = PathBuf::from(BATCHES_DIR).join(short);
    let run = match &request.out {
        Some(out) => project.join(out),
        None => project.join(BATCH_RUNS_DIR).join(short),
    };
    let recipe = if pending.is_empty() {
        String::new()
    } else {
        if write {
            write_inputs(project, &inputs, &policy_text, &shown, &pending)?;
        }
        batch_recipe(request, &role, &inputs)
    };
    Ok(BatchPlan {
        id,
        inputs,
        run,
        recipe,
        pending: pending.into_iter().map(|(t, _)| t).collect(),
        decided: decided.into_iter().map(|(_, i)| i.trace).collect(),
    })
}

/// What identifies a model grade: the policy and the input.
fn grade_identity(policy: &Digest, input: &Digest) -> Digest {
    digest_of(&(policy, input))
}

/// The latest code or model grades of `trace` under the grading policy
/// `name`, as a decision is given them.
fn summary(
    project: &Path,
    grades: &[Grade],
    name: &str,
    trace: &Digest,
) -> Result<Option<GradeSummary>, CurateError> {
    let (policy, _) = grading_policy(project, name)?;
    Ok(
        grading::latest(grades, trace, &policy.name, false).map(|g| GradeSummary {
            policy: name.to_owned(),
            digest: g.policy.digest.clone(),
            scores: g.scores.iter().map(|(k, s)| (k.clone(), s.value)).collect(),
        }),
    )
}

/// The examples the curation policy `policy` of `project` shows its model,
/// each with its trajectory as the model reads it.
pub(crate) fn example_inputs(
    project: &Path,
    policy: &str,
) -> Result<Vec<ExampleInput>, CurateError> {
    let (policy, _) = curation_policy(project, policy)?;
    let all = examples::read(&file(project, EXAMPLES_FILE))?;
    examples::select(&all, policy.examples)
        .into_iter()
        .map(|e| {
            let item = item_of(project, &in_project(project, &e.trial))?;
            Ok(ExampleInput {
                example: e.id.clone(),
                trace: e.trace.clone(),
                view: item.view(),
                decision: e.decision.clone(),
            })
        })
        .collect()
}

fn write(path: &Path, text: &str) -> Result<(), CurateError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| CurateError::one(format!("{}: {e}", parent.display())))?;
    }
    std::fs::write(path, text).map_err(|e| CurateError::one(format!("{}: {e}", path.display())))
}

/// The batch's inputs, written once: they are named by what they hold.
fn write_inputs(
    project: &Path,
    inputs: &Path,
    policy: &str,
    shown: &[ExampleInput],
    pending: &[(TrialName, CurationItem)],
) -> Result<(), CurateError> {
    let dir = project.join(inputs);
    if dir.join("items").is_dir() {
        return Ok(());
    }
    let staging = project.join(BATCHES_DIR).join(format!(
        ".{}-{}",
        inputs
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("batch"),
        std::process::id()
    ));
    write(&staging.join("policy.yaml"), policy)?;
    let mut lines = String::new();
    for example in shown {
        lines.push_str(
            &serde_json::to_string(example).map_err(|e| CurateError::one(e.to_string()))?,
        );
        lines.push('\n');
    }
    write(&staging.join("examples.jsonl"), &lines)?;
    for (_, item) in pending {
        let text = serde_json::to_string(item).map_err(|e| CurateError::one(e.to_string()))?;
        write(
            &staging
                .join("items")
                .join(format!("{}.json", &item.trace.hex()[..16])),
            &text,
        )?;
    }
    std::fs::rename(&staging, &dir).map_err(|e| CurateError::one(format!("{}: {e}", dir.display())))
}

/// The recipe of the batch's run.
fn batch_recipe(request: &BatchRequest, role: &str, inputs: &Path) -> String {
    let at = |name: &str| inputs.join(name).to_string_lossy().into_owned();
    let mut with = vec![("policy", value(at("policy.yaml")))];
    if request.kind == BatchKind::Propose {
        with.push(("examples", value(at("examples.jsonl"))));
    }
    with.push(("model", value(role)));
    let stage = map(vec![
        ("id", value(request.kind.stage())),
        (
            "uses",
            value(match request.kind {
                BatchKind::Grade => GRADE,
                BatchKind::Propose => PROPOSE,
            }),
        ),
        ("foreach", value("$inputs.items")),
        ("concurrency", value(request.concurrency)),
        ("inputs", map(vec![(TRAJECTORY_PORT, value("$item"))])),
        ("with", map(with)),
    ]);
    yaml(&map(vec![
        ("schema", value("splinter.recipe/v2")),
        ("name", value(format!("curation-{}", request.kind.stage()))),
        (
            "inputs",
            map(vec![(
                "items",
                map(vec![("kind", value("files")), ("path", value(at("items")))]),
            )]),
        ),
        ("models", map(vec![(role, value(&request.model))])),
        ("stages", Yaml::Sequence(vec![stage])),
    ]))
}

/// Runs the batch `request` asks of `project`: planned, resolved by
/// `resolve` (the task repository and the recipe text), carried out by
/// `execute` in its run directory, and every item its run committed
/// appended to the project's records, however the run ended.
///
/// # Errors
/// The batch cannot be planned or resolved; the run stopped (what it
/// committed is stored, and the same request continues it).
pub fn run_batch(
    project: &Path,
    request: &BatchRequest,
    resolve: impl Fn(&Path, &str) -> Result<Resolved, String>,
    execute: impl Fn(&Resolved, &Path) -> Result<(), String>,
) -> Result<BatchReport, CurateError> {
    let plan = plan_batch(project, request)?;
    if plan.pending.is_empty() {
        return Ok(BatchReport { plan, stored: 0 });
    }
    let resolved = resolve(project, &plan.recipe).map_err(CurateError::one)?;
    let unstored = project.join(&plan.inputs).join(UNSTORED_FILE);
    mark_unstored(&unstored, project, &plan.run, request.kind)?;
    let executed = execute(&resolved, &plan.run);
    let stored = import_batch(project, &plan.run, request.kind)?;
    remove_marker(&unstored)?;
    match executed {
        Ok(()) => Ok(BatchReport { plan, stored }),
        Err(why) => Err(CurateError::one(format!(
            "the batch stopped after storing {stored} new records: {why}; run it again to continue"
        ))),
    }
}

/// A batch run whose results are not all stored in the project's records.
#[derive(Serialize, Deserialize)]
struct Unstored {
    /// Its directory, relative to the project when inside it.
    run: PathBuf,
    /// What it asks.
    kind: BatchKind,
}

/// Records, at `marker`, that the results of the batch run `run` of
/// `project` are not all stored yet: written whole before the run starts
/// and removed once they are, so a batch killed before it stored them all
/// leaves the run named for the next one to store ([`store_left_over`]).
fn mark_unstored(
    marker: &Path,
    project: &Path,
    run: &Path,
    kind: BatchKind,
) -> Result<(), CurateError> {
    let record = Unstored {
        run: run.strip_prefix(project).unwrap_or(run).to_path_buf(),
        kind,
    };
    let text = serde_json::to_string(&record).map_err(|e| CurateError::one(e.to_string()))?;
    let partial = marker.with_extension("json.partial");
    write(&partial, &text)?;
    std::fs::rename(&partial, marker)
        .map_err(|e| CurateError::one(format!("{}: {e}", marker.display())))
}

fn remove_marker(marker: &Path) -> Result<(), CurateError> {
    match std::fs::remove_file(marker) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(CurateError::one(format!("{}: {e}", marker.display()))),
    }
}

/// Stores the results of every batch run of `project` that a batch killed
/// before storing them all left named: what such a run committed was
/// decided, and is never asked about again.
///
/// # Errors
/// A marker or a committed result cannot be read, or a record cannot be
/// written.
fn store_left_over(project: &Path) -> Result<(), CurateError> {
    let Ok(batches) = std::fs::read_dir(project.join(BATCHES_DIR)) else {
        return Ok(());
    };
    for batch in batches.flatten() {
        let marker = batch.path().join(UNSTORED_FILE);
        let text = match std::fs::read_to_string(&marker) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(CurateError::one(format!("{}: {e}", marker.display()))),
        };
        let unstored: Unstored = serde_json::from_str(&text)
            .map_err(|e| CurateError::one(format!("{}: {e}", marker.display())))?;
        import_batch(project, &project.join(&unstored.run), unstored.kind)?;
        remove_marker(&marker)?;
    }
    Ok(())
}

/// Appends every result the batch run `run` committed and the project does
/// not hold yet to its records; how many were added. A run that stopped
/// holds the items it committed before it stopped.
///
/// # Errors
/// A committed item cannot be read, or a record cannot be written.
pub fn import_batch(project: &Path, run: &Path, kind: BatchKind) -> Result<usize, CurateError> {
    let items = run.join("_items").join(kind.stage());
    let Ok(entries) = std::fs::read_dir(&items) else {
        return Ok(0);
    };
    let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    dirs.sort();
    let mut stored = 0;
    match kind {
        BatchKind::Propose => {
            let target = file(project, PROPOSALS_FILE);
            let mut known: BTreeSet<Digest> =
                proposal::read(&target)?.into_iter().map(|p| p.id).collect();
            for dir in dirs {
                let Some(found) = read_product::<Proposal>(&dir, "proposal.json")? else {
                    continue;
                };
                if known.insert(found.id.clone()) {
                    proposal::append(&target, &found)?;
                    splinter_store::faults::crash_point(RECORD_STORED);
                    stored += 1;
                }
            }
        }
        BatchKind::Grade => {
            let target = file(project, GRADES_FILE);
            let mut known: BTreeSet<Digest> = grading::read(&target)?
                .iter()
                .filter(|g| matches!(g.grader, Grader::Model { .. }))
                .map(|g| grade_identity(&g.policy.digest, &g.input))
                .collect();
            for dir in dirs {
                let Some(found) = read_product::<Grade>(&dir, "grade.json")? else {
                    continue;
                };
                if known.insert(grade_identity(&found.policy.digest, &found.input)) {
                    grading::append(&target, &found)?;
                    splinter_store::faults::crash_point(RECORD_STORED);
                    stored += 1;
                }
            }
        }
    }
    Ok(stored)
}

/// Appends what every batch run under the project's `runs/curation/`
/// committed and the project does not hold yet (a batch started detached,
/// finished or still running); how many records were added.
///
/// # Errors
/// As [`import_batch`].
pub fn import_batches(project: &Path) -> Result<usize, CurateError> {
    let Ok(entries) = std::fs::read_dir(project.join(BATCH_RUNS_DIR)) else {
        return Ok(0);
    };
    let mut runs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("_items").is_dir())
        .collect();
    runs.sort();
    let mut stored = 0;
    for run in runs {
        for kind in [BatchKind::Propose, BatchKind::Grade] {
            stored += import_batch(project, &run, kind)?;
        }
    }
    Ok(stored)
}

/// The record `name` an item product `dir` holds; none for a rejected or
/// unfinished item.
fn read_product<T: serde::de::DeserializeOwned>(
    dir: &Path,
    name: &str,
) -> Result<Option<T>, CurateError> {
    let path = dir.join("out").join(name);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CurateError::one(format!("{}: {e}", path.display()))),
    };
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| CurateError::one(format!("{}: {e}", path.display())))
}
