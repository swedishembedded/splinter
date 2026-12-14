// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data curation in which every
// derived trajectory leads back to the trial it came from, for its clients.
// If your team needs expertise in curating agent trajectories for training,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What is derived from a run's trials, through the factory's own
//! mechanisms; the trials and their run are never changed.
//!
//! - [`review_trial`]: a person's approval or rejection of a trial, naming
//!   its trace's digest ([`crate::review::append_trial`]): a rejected trial
//!   is left out of every later dataset that reads the project's review file
//!   (its `reviews` parameter), and the person's decision is what curation
//!   reads as the trial's label.
//! - [`corrections`]: chosen failed trials continued from where they went
//!   wrong. A fork correction exists only as recipe stages (an
//!   `attempts.failures` stage, an `agent` stage that locates each fork
//!   point, an attempt stage given `continue_from`), so the run is forked
//!   with those stages added, parameterised to the chosen trials' tasks, and
//!   carried out; with a counterfactual, a `dataset.project` stage writes the
//!   continuations as what should have happened (`continued:
//!   counterfactual`). The derived run names what it was derived from in
//!   [`DERIVATION_FILE`].

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_yaml::{Mapping, Value as Yaml};
use splinter_core::digest::digest_of;

use crate::query::{self, Page, QueryError};
use crate::review::{self, Decision, Review, PROJECT_REVIEWS};

/// A trial a derivation starts from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TrialRef {
    /// Its run directory.
    pub run: PathBuf,
    /// Its attempt stage.
    pub stage: String,
    /// Its slot (`pass/task/index`).
    pub slot: String,
    /// Its task.
    pub task: String,
    /// The attempt that finished its slot.
    pub attempt: u32,
    /// The digest of its trace.
    pub trace: String,
}

/// A person's decision about a trial, appended to the project's review file.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrialReview {
    /// The decision's own identity: the digest of the review line.
    pub id: String,
    /// The review file the decision was appended to.
    pub review: PathBuf,
    /// The review target it names (`trial:STAGE:TASK#INDEX.ATTEMPT`).
    pub target: String,
    /// What was decided: `approved` or `rejected`.
    pub decision: &'static str,
    /// The trial it decides.
    pub trial: TrialRef,
    /// The review line written.
    pub line: serde_json::Value,
}

/// Why a derivation is refused.
#[derive(Debug, thiserror::Error)]
pub enum DeriveError {
    /// The trial cannot be read (sealed, outside the run, not there).
    #[error(transparent)]
    Query(#[from] QueryError),
    /// The request cannot be carried out.
    #[error("{0}")]
    Refused(String),
}

/// The trial of `slot` of the attempt stage `stage` of `run`, as a
/// derivation names it.
///
/// # Errors
/// The stage is sealed, outside the run or holds no such slot; the trial
/// has no trace (it made no record to derive from).
pub fn trial_ref(run: &Path, stage: &str, slot: &str) -> Result<TrialRef, DeriveError> {
    let detail = query::trial(run, stage, slot, None, Page::new(0, 1)?)?;
    let trial = detail.row.trial;
    let trace = trial.trace.as_ref().ok_or_else(|| {
        DeriveError::Refused(format!("{stage} {slot} has no trace: it makes no record"))
    })?;
    Ok(TrialRef {
        run: run.to_path_buf(),
        stage: stage.to_owned(),
        slot: slot.to_owned(),
        task: trial.task.clone(),
        attempt: trial.attempt,
        trace: trace.digest.to_string(),
    })
}

/// Appends a person's decision about the trial of `slot` of the attempt
/// stage `stage` of `run` to the review file of the task repository
/// `project` (`reviews/decisions.jsonl`): `decision` by `reviewer`, naming
/// the trial's trace, with `note`. A rejection leaves the trial out of every
/// later dataset that reads the file; a later approval of the same target
/// admits it again. The run and its datasets are unchanged.
///
/// # Errors
/// The trial cannot be read or has no trace; the decision is a note, which
/// decides nothing about a trial; the review file cannot be written.
pub fn review_trial(
    project: &Path,
    run: &Path,
    stage: &str,
    slot: &str,
    decision: Decision,
    note: &str,
    reviewer: &str,
) -> Result<TrialReview, DeriveError> {
    if decision == Decision::Note {
        return Err(DeriveError::Refused(
            "a trial is approved or rejected; a note decides nothing".into(),
        ));
    }
    let trial = trial_ref(run, stage, slot)?;
    let index = slot
        .rsplit('/')
        .next()
        .and_then(|i| i.parse().ok())
        .unwrap_or_default();
    let target = review::trial_target(stage, &trial.task, index, trial.attempt);
    let file = project.join(PROJECT_REVIEWS);
    let line = review::append_trial(
        &file,
        &Review {
            run: run.file_name().map(|n| n.to_string_lossy().into_owned()),
            target: target.clone(),
            decision,
            note: note.to_owned(),
            reviewer: reviewer.to_owned(),
        },
        &trial.trace,
    )
    .map_err(DeriveError::Refused)?;
    Ok(TrialReview {
        id: digest_of(&line).to_string(),
        review: file,
        target,
        decision: decision.as_str(),
        trial,
        line,
    })
}

/// The file of a derived run that names what it was derived from.
pub const DERIVATION_FILE: &str = "derivation.json";

/// A counterfactual of corrected continuations: the dataset that writes
/// each as what should have happened.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Counterfactual {
    /// The model role the records are for.
    pub target: String,
    /// The attempt stages of the recipe that ran each continued task's later
    /// steps alone (a dataset trusts a continuation only where they solved
    /// it).
    pub solved_alone: Vec<String>,
    /// The dataset's seed.
    pub seed: u64,
}

/// Which trials to continue, and how.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CorrectionRequest {
    /// The attempt stage of the trials.
    pub stage: String,
    /// The trials, by slot: each the last failed attempt of its task in the
    /// stage, the attempt a fork correction continues.
    pub slots: Vec<String>,
    /// The model role that locates where each attempt went wrong.
    pub teacher: String,
    /// The locating instruction, a file of the task repository.
    pub instruction: String,
    /// The JSON Schema of a fork point (`keep_through`, `guidance`), a file of
    /// the task repository.
    pub output_schema: String,
    /// The model role that continues; the stage's own when `None`.
    pub model: Option<String>,
    /// The continuation stage's seed.
    pub seed: u64,
    /// Also write the continuations as what should have happened.
    pub counterfactual: Option<Counterfactual>,
}

/// Corrected continuations derived from a run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Corrections {
    /// Always `corrections`.
    pub kind: String,
    /// The derived run.
    pub run: PathBuf,
    /// The run it was forked from.
    pub source: PathBuf,
    /// The trials continued.
    pub trials: Vec<TrialRef>,
    /// The attempt stage of the continuations.
    pub stage: String,
    /// Every stage added to the recipe, in order.
    pub stages: Vec<String>,
    /// The counterfactual dataset stage, when one was asked for.
    pub dataset: Option<String>,
    /// The derived run's recipe.
    pub recipe: String,
}

/// What an attempt stage's `with` the continuation keeps: how the agent
/// runs (its profile too), never which tasks, how many attempts, or its
/// seed.
pub(crate) const KEPT: &[&str] = &[
    "agent",
    "profile",
    "args",
    "sampling",
    "thinking",
    "files",
    "system_prompt",
    "environment_variables",
    "environment",
    "budget",
    "timeout_policy",
    "retries",
    "concurrency",
    "harness",
    "live",
];

fn refused(why: impl Into<String>) -> DeriveError {
    DeriveError::Refused(why.into())
}

/// A stage id not yet in `taken`: `base`, else `base-2`, `base-3`, ...
pub(crate) fn fresh(base: &str, taken: &[String]) -> String {
    (1..)
        .map(|n| {
            if n == 1 {
                base.to_owned()
            } else {
                format!("{base}-{n}")
            }
        })
        .find(|id| !taken.contains(id))
        .unwrap_or_else(|| base.to_owned())
}

/// The stages `value` (a stage's inputs or ordering) names: every
/// `$stages.ID.PORT` reference and every bare id of an `after` list.
fn named_stages(value: &Yaml, into: &mut Vec<String>) {
    match value {
        Yaml::String(text) => {
            if let Some(id) = text
                .strip_prefix("$stages.")
                .and_then(|r| r.split('.').next())
            {
                into.push(id.to_owned());
            }
        }
        Yaml::Sequence(items) => items.iter().for_each(|v| named_stages(v, into)),
        Yaml::Mapping(map) => map.values().for_each(|v| named_stages(v, into)),
        _ => {}
    }
}

/// `stages` cut to `roots` and the stages they need, transitively (what
/// their inputs and orderings name): a derived run of them neither trains
/// nor evaluates what nothing of them needs.
pub(crate) fn keep_needed(stages: &mut Vec<Yaml>, roots: &[String]) {
    let id_of = |s: &Yaml| s.get("id").and_then(Yaml::as_str).map(str::to_owned);
    let mut needed = roots.to_vec();
    let mut at = 0;
    while let Some(wanted) = needed.get(at).cloned() {
        at += 1;
        let Some(stage) = stages.iter().find(|s| id_of(s).as_deref() == Some(&wanted)) else {
            continue;
        };
        let mut names = Vec::new();
        for key in ["inputs", "after"] {
            if let Some(value) = stage.get(key) {
                named_stages(value, &mut names);
            }
        }
        for name in names {
            if !needed.contains(&name) {
                needed.push(name);
            }
        }
    }
    stages.retain(|s| id_of(s).is_some_and(|i| needed.contains(&i)));
}

fn yaml(text: &str) -> Yaml {
    serde_yaml::from_str(text).unwrap_or(Yaml::Null)
}

/// The recipe `text` with the fork-correction stages of `request` added,
/// continuing the tasks `tasks` (and, when `alone`, only the stages they
/// need kept); the ids of the stages added, the continuation's first, and
/// the counterfactual dataset's.
fn corrected(
    text: &str,
    request: &CorrectionRequest,
    tasks: &[String],
    alone: bool,
) -> Result<(String, Vec<String>, Option<String>), DeriveError> {
    let mut doc: Yaml = serde_yaml::from_str(text).map_err(|e| refused(e.to_string()))?;
    let stages = doc
        .get_mut("stages")
        .and_then(Yaml::as_sequence_mut)
        .ok_or_else(|| refused("the run's recipe has no stages"))?;
    let ids: Vec<String> = stages
        .iter()
        .filter_map(|s| s.get("id").and_then(Yaml::as_str).map(str::to_owned))
        .collect();
    let id_of = |s: &Yaml| s.get("id").and_then(Yaml::as_str).map(str::to_owned);
    let source = stages
        .iter()
        .find(|s| id_of(s).as_deref() == Some(request.stage.as_str()))
        .cloned()
        .ok_or_else(|| refused(format!("the run's recipe has no stage {}", request.stage)))?;
    if source.get("uses").and_then(Yaml::as_str) != Some("attempt.collect") {
        return Err(refused(format!(
            "{} is not an attempt stage",
            request.stage
        )));
    }
    let task_binding = source
        .get("inputs")
        .and_then(|i| i.get("tasks"))
        .cloned()
        .ok_or_else(|| refused(format!("{} takes no tasks input", request.stage)))?;
    let with = source
        .get("with")
        .and_then(Yaml::as_mapping)
        .cloned()
        .unwrap_or_default();
    if let Some(counterfactual) = &request.counterfactual {
        if counterfactual.solved_alone.is_empty() {
            return Err(refused(
                "a counterfactual needs the attempt stages that ran the continued tasks' later steps alone (solved_alone)",
            ));
        }
        for alone in &counterfactual.solved_alone {
            if !ids.contains(alone) {
                return Err(refused(format!("the run's recipe has no stage {alone}")));
            }
        }
    }
    let base = format!("{}-corrected", request.stage);
    let mut taken = ids.clone();
    let mut next = |suffix: &str| {
        let id = fresh(&format!("{base}{suffix}"), &taken);
        taken.push(id.clone());
        id
    };
    let (forked, failures, located) = (next(""), next("-failures"), next("-located"));
    let mut continued = Mapping::new();
    for key in KEPT {
        if let Some(value) = with.get(*key) {
            continued.insert(Yaml::from(*key), value.clone());
        }
    }
    // An agent that brings its own model (its stage names none) continues
    // on it.
    if let Some(model) = request
        .model
        .clone()
        .or_else(|| with.get("model").and_then(Yaml::as_str).map(str::to_owned))
    {
        continued.insert("model".into(), model.into());
    }
    continued.insert("attempts".into(), 1.into());
    continued.insert("seed".into(), request.seed.into());
    let chosen_tasks = Yaml::Sequence(tasks.iter().map(|t| Yaml::from(t.as_str())).collect());
    continued.insert("tasks".into(), chosen_tasks.clone());
    let attempts = format!("$stages.{}.attempts", request.stage);
    let mut added = vec![
        yaml(&format!("{{ id: {failures}, uses: attempts.failures }}")),
        yaml(&format!(
            "{{ id: {located}, uses: agent, foreach: $stages.{failures}.failures, inputs: {{ input: $item }} }}"
        )),
        yaml(&format!("{{ id: {forked}, uses: attempt.collect }}")),
    ];
    let mut find = Mapping::new();
    find.insert("include_solved".into(), true.into());
    find.insert("tasks".into(), chosen_tasks.clone());
    added[0]["with"] = Yaml::Mapping(find);
    added[0]["inputs"] = yaml("{}");
    added[0]["inputs"]["tasks"] = task_binding.clone();
    added[0]["inputs"]["attempts"] = Yaml::Sequence(vec![attempts.clone().into()]);
    let mut locate = Mapping::new();
    locate.insert("instruction".into(), request.instruction.clone().into());
    locate.insert("output_schema".into(), request.output_schema.clone().into());
    locate.insert("model".into(), request.teacher.clone().into());
    added[1]["with"] = Yaml::Mapping(locate);
    added[2]["inputs"] = yaml("{}");
    added[2]["inputs"]["tasks"] = task_binding;
    added[2]["inputs"]["continue_from"] = attempts.into();
    added[2]["inputs"]["briefs"] = format!("$stages.{located}.output").into();
    added[2]["with"] = Yaml::Mapping(continued);
    let mut dataset = None;
    if let Some(counterfactual) = &request.counterfactual {
        let id = next("-sft");
        let mut stage = yaml(&format!("{{ id: {id}, uses: dataset.project }}"));
        stage["inputs"] = yaml("{}");
        stage["inputs"]["attempts"] =
            Yaml::Sequence(vec![format!("$stages.{forked}.attempts").into()]);
        stage["inputs"]["solved_alone"] = Yaml::Sequence(
            counterfactual
                .solved_alone
                .iter()
                .map(|s| format!("$stages.{s}.attempts").into())
                .collect(),
        );
        let mut params = Mapping::new();
        params.insert("target".into(), counterfactual.target.clone().into());
        params.insert("continued".into(), "counterfactual".into());
        params.insert("seed".into(), counterfactual.seed.into());
        stage["with"] = Yaml::Mapping(params);
        added.push(stage);
        dataset = Some(id);
    }
    stages.extend(added);
    let mut ids = vec![forked, failures, located];
    ids.extend(dataset.clone());
    if alone {
        keep_needed(stages, &ids);
    }
    let text = serde_yaml::to_string(&doc).map_err(|e| refused(e.to_string()))?;
    Ok((text, ids, dataset))
}

/// Continues the chosen failed trials of `request.stage` of the run `run`
/// in a fork of it at `out`: the run's recipe with the fork-correction
/// stages added for those trials' tasks (and a counterfactual dataset when
/// asked), resolved by `resolve`, forked from the run so every stage it
/// holds is reused, its provenance written to [`DERIVATION_FILE`], then
/// carried out by `execute`. The run itself is not changed.
///
/// # Errors
/// A slot is not a failed trial with a trace, or not the last failed
/// attempt of its task (the one a fork correction continues); the recipe
/// cannot take the stages, or a counterfactual names nothing that solved
/// the later steps alone; resolving, forking or carrying out fails.
pub fn corrections<R>(
    run: &Path,
    out: &Path,
    request: &CorrectionRequest,
    resolve: impl FnOnce(&Path, &str, &crate::external_input::BoundInputs) -> Result<R, String>,
    execute: impl FnOnce(&R, &Path) -> Result<(), String>,
) -> Result<Corrections, DeriveError> {
    corrections_of(run, out, request, false, resolve, execute)
}

/// [`corrections`] of a fork that keeps only the stages the continuation
/// needs (`alone`), so it builds no dataset and trains and evaluates
/// nothing: the run of one counterfactual.
///
/// # Errors
/// As [`corrections`].
pub(crate) fn corrections_of<R>(
    run: &Path,
    out: &Path,
    request: &CorrectionRequest,
    alone: bool,
    resolve: impl FnOnce(&Path, &str, &crate::external_input::BoundInputs) -> Result<R, String>,
    execute: impl FnOnce(&R, &Path) -> Result<(), String>,
) -> Result<Corrections, DeriveError> {
    if request.slots.is_empty() {
        return Err(refused("name at least one trial to continue"));
    }
    // The attempt a fork correction continues: each task's last failed one.
    let mut last_failed = std::collections::BTreeMap::new();
    let mut page = Some(0);
    while let Some(offset) = page {
        let read = query::trials(
            run,
            &request.stage,
            Page::new(offset, query::MAX_PAGE_SIZE)?,
            &query::TrialFilter::default(),
        )?;
        for row in read.items {
            if !row.trial.verified_success() && row.trial.trace.is_some() {
                last_failed.insert(row.trial.task.clone(), row.trial.slot.to_string());
            }
        }
        page = read.next;
    }
    let mut trials = Vec::new();
    for slot in &request.slots {
        let trial = trial_ref(run, &request.stage, slot)?;
        match last_failed.get(&trial.task) {
            Some(last) if last == slot => {}
            Some(last) => {
                return Err(refused(format!(
                "{slot} is not the last failed attempt of {}; a fork correction continues {last}",
                trial.task
            )))
            }
            None => return Err(refused(format!("{slot} is not a failed attempt"))),
        }
        if trials.iter().any(|t: &TrialRef| t.task == trial.task) {
            return Err(refused(format!("{} is named twice", trial.task)));
        }
        trials.push(trial);
    }
    let started = crate::run::started_with(run).map_err(|e| refused(e.to_string()))?;
    let tasks: Vec<String> = trials.iter().map(|t| t.task.clone()).collect();
    let (recipe, stages, dataset) = corrected(&started.recipe, request, &tasks, alone)?;
    let resolved = resolve(&started.repository, &recipe, &started.bound).map_err(refused)?;
    crate::run::fork(run, out).map_err(|e| refused(e.to_string()))?;
    let made = Corrections {
        kind: "corrections".into(),
        run: out.to_path_buf(),
        source: run.to_path_buf(),
        trials,
        stage: stages[0].clone(),
        stages,
        dataset,
        recipe,
    };
    let record = serde_json::to_vec_pretty(&made).map_err(|e| refused(e.to_string()))?;
    let path = out.join(DERIVATION_FILE);
    std::fs::write(&path, record).map_err(|e| refused(format!("{}: {e}", path.display())))?;
    execute(&resolved, out).map_err(refused)?;
    Ok(made)
}
