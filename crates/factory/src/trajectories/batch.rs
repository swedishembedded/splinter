// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories made in
// batches over many recorded trajectories, resumed where they stopped, for
// its clients. If your team needs expertise in turning agent failures and
// detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Counterfactuals over a selection of trajectories: a factory run with one
//! `counterfactual.propose` or `counterfactual.apply` stage whose items are
//! the trajectories, as many at once as the request allows.
//!
//! Each trajectory becomes an item file named by its trace, kept in the
//! project under `trajectories/batches/ID/`. A trajectory already done (a
//! proposal by the same model about the same input, or the same
//! counterfactual already made) is left out of the run, and one the
//! transformation cannot apply to is refused with the reason before
//! anything runs. The run commits each item as it completes; what it
//! committed is stored in the project when the run ends, however it ends,
//! and before every batch is planned (a batch killed before it stored its
//! results leaves them in its run). Run again, a stopped batch resumes the
//! same run (nothing was stored) or plans a smaller one (the rest was), and
//! in neither case does a trajectory twice.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_yaml::Value as Yaml;
use splinter_core::digest::{digest_of, Digest};

use super::{annotation_file, item_of, read_log, RefineError, TrialName};
use crate::counterfactual_ops::{Made, APPLY, PROPOSE};
use crate::curation::item::CurationItem;
use crate::curation_ops::TRAJECTORY_PORT;
use crate::refine::annotations::{self, Annotation, AnnotationEvent};
use crate::refine::derived::{DerivedTrajectory, SourceTrial};
use crate::refine::{Arity, TransformationKind};
use crate::resolve::Resolved;
use crate::task_run::{map, value, yaml};
use crate::transform_proposal::{self, TransformationProposal, PROPOSALS_FILE};

/// The directory of a project its batches' inputs are kept in.
pub const BATCHES_DIR: &str = "trajectories/batches";
/// The directory of a project its batches' runs go in unless a batch says.
pub const BATCH_RUNS_DIR: &str = "runs/counterfactuals";
/// How many trajectories a batch does at once unless it says.
pub const DEFAULT_CONCURRENCY: usize = 4;
/// The model role a proposing batch's recipe names.
const PROPOSER: &str = "proposer";

/// What a batch does to each trajectory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum BatchMode {
    /// A model proposes transformations, kept as proposals until a person
    /// accepts them.
    Propose {
        /// The model reference the proposing role is bound to
        /// (`brain:Qwen/Qwen3-4B`).
        model: String,
    },
    /// A transformation that names no message, applied to each.
    Apply {
        /// The transformation.
        transformation: TransformationKind,
        /// Why, recorded with each counterfactual.
        reason: String,
    },
}

/// A batch to run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRequest {
    /// What it does.
    pub mode: BatchMode,
    /// The trajectories; a trace named twice is done once.
    pub selection: Vec<TrialName>,
    /// How many trajectories are done at once.
    pub concurrency: usize,
    /// Who asks for it.
    pub author: String,
    /// The run directory, relative to the project; under
    /// `runs/counterfactuals/` by the batch's identity when `None`.
    #[serde(default)]
    pub out: Option<PathBuf>,
}

/// A batch planned: what it does, and what was done before.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BatchPlan {
    /// Its identity: what it does, to which inputs.
    pub id: Digest,
    /// Its inputs' directory in the project.
    pub inputs: PathBuf,
    /// Its run directory.
    pub run: PathBuf,
    /// The recipe the run carries out; empty when nothing is left to do.
    pub recipe: String,
    /// The trajectories it does.
    pub pending: Vec<TrialName>,
    /// The trajectories done before, by trace.
    pub done: Vec<Digest>,
    /// The trajectories the transformation cannot apply to, with why.
    pub refused: Vec<(TrialName, String)>,
}

/// A batch run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BatchReport {
    /// Its plan.
    pub plan: BatchPlan,
    /// The proposals and counterfactuals its run added to the project.
    pub stored: usize,
}

fn refused(why: impl Into<String>) -> RefineError {
    RefineError::one(why)
}

fn stage_of(mode: &BatchMode) -> &'static str {
    match mode {
        BatchMode::Propose { .. } => "propose",
        BatchMode::Apply { .. } => "apply",
    }
}

fn source_of(item: &CurationItem) -> SourceTrial {
    SourceTrial {
        run: item.trial.run.to_string_lossy().into_owned(),
        stage: item.trial.stage.clone(),
        slot: item.trial.slot.clone(),
        task: item.task.clone(),
        trace: item.trace.clone(),
    }
}

/// The counterfactuals the project's annotation file names.
fn made(project: &Path) -> Result<BTreeSet<Digest>, RefineError> {
    Ok(read_log(project)?
        .events
        .into_iter()
        .filter_map(|e| match e.annotation {
            Annotation::Counterfactual { derived, .. } => Some(derived),
            _ => None,
        })
        .collect())
}

fn proposal_ids(project: &Path) -> Result<BTreeSet<Digest>, RefineError> {
    Ok(transform_proposal::read(&project.join(PROPOSALS_FILE))
        .map_err(|e| refused(e.to_string()))?
        .into_iter()
        .map(|p| p.id)
        .collect())
}

/// Plans the batch `request` asks of `project`: what earlier batch runs
/// committed stored first, its items written under
/// `trajectories/batches/ID/`, and the recipe of the run that does every
/// trajectory not done before.
///
/// # Errors
/// The selection is empty; the concurrency is 0; an applied transformation
/// names messages or states no reason; a trial or a record cannot be read;
/// the inputs cannot be written.
pub fn plan_batch(project: &Path, request: &BatchRequest) -> Result<BatchPlan, RefineError> {
    import_batches(project)?;
    plan(project, request, true)
}

/// The batch `request` asks of `project` as [`plan_batch`] plans it, with
/// nothing written.
///
/// # Errors
/// As [`plan_batch`], but for writing.
pub fn preview_batch(project: &Path, request: &BatchRequest) -> Result<BatchPlan, RefineError> {
    plan(project, request, false)
}

fn plan(project: &Path, request: &BatchRequest, write: bool) -> Result<BatchPlan, RefineError> {
    if request.selection.is_empty() {
        return Err(refused("a batch selects at least one trajectory"));
    }
    if request.concurrency == 0 {
        return Err(refused("a batch does at least one trajectory at once"));
    }
    if let BatchMode::Apply {
        transformation,
        reason,
    } = &request.mode
    {
        if transformation.arity() != Arity::None {
            return Err(refused(format!(
                "{transformation} names messages, which differ by trajectory: propose it with a \
                 model, then accept the proposals"
            )));
        }
        if reason.trim().is_empty() {
            return Err(refused("say why: the reason is recorded with each"));
        }
    }
    let (proposed, counterfactuals) = (proposal_ids(project)?, made(project)?);
    let mut seen = BTreeSet::new();
    let (mut pending, mut done, mut rejected) = (Vec::new(), Vec::new(), Vec::new());
    let mut identities = BTreeSet::new();
    for trial in &request.selection {
        let mut item = item_of(project, trial).map_err(|e| refused(e.to_string()))?;
        if !seen.insert(item.trace.clone()) {
            continue;
        }
        let identity = match &request.mode {
            BatchMode::Propose { model } => {
                item.model = Some(model.clone());
                let id = TransformationProposal::identity(model, &item.digest());
                (proposed.contains(&id), id)
            }
            BatchMode::Apply {
                transformation,
                reason,
            } => {
                let made = transformation.at(&[]).map_err(refused).and_then(|t| {
                    DerivedTrajectory::counterfactual(
                        source_of(&item),
                        t,
                        reason,
                        None,
                        &item.trajectory,
                    )
                    .map_err(RefineError::Refused)
                });
                match made {
                    Ok(derived) => {
                        let id = derived.id();
                        (counterfactuals.contains(&id), id)
                    }
                    Err(why) => {
                        rejected.push((trial.clone(), why.to_string()));
                        continue;
                    }
                }
            }
        };
        match identity {
            (true, _) => done.push(item.trace.clone()),
            (false, id) => {
                identities.insert(id);
                pending.push((trial.clone(), item));
            }
        }
    }
    let id = digest_of(&(&request.mode, &identities));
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
            write_items(project, &inputs, &pending)?;
        }
        recipe_of(request, &inputs)
    };
    Ok(BatchPlan {
        id,
        inputs,
        run,
        recipe,
        pending: pending.into_iter().map(|(t, _)| t).collect(),
        done,
        refused: rejected,
    })
}

/// The batch's items, written once: they are named by what they hold.
fn write_items(
    project: &Path,
    inputs: &Path,
    pending: &[(TrialName, CurationItem)],
) -> Result<(), RefineError> {
    let dir = project.join(inputs);
    if dir.join("items").is_dir() {
        return Ok(());
    }
    let staging = project
        .join(BATCHES_DIR)
        .join(format!(".staging-{}", std::process::id()));
    let items = staging.join("items");
    std::fs::create_dir_all(&items).map_err(|e| refused(format!("{}: {e}", items.display())))?;
    for (_, item) in pending {
        let path = items.join(format!("{}.json", &item.trace.hex()[..16]));
        let text = serde_json::to_string(item).map_err(|e| refused(e.to_string()))?;
        std::fs::write(&path, text).map_err(|e| refused(format!("{}: {e}", path.display())))?;
    }
    std::fs::rename(&staging, &dir).map_err(|e| refused(format!("{}: {e}", dir.display())))
}

/// The recipe of the batch's run.
fn recipe_of(request: &BatchRequest, inputs: &Path) -> String {
    let items = inputs.join("items").to_string_lossy().into_owned();
    let (uses, with, models) = match &request.mode {
        BatchMode::Propose { model } => (
            PROPOSE,
            map(vec![("model", value(PROPOSER))]),
            map(vec![(PROPOSER, value(model))]),
        ),
        BatchMode::Apply {
            transformation,
            reason,
        } => (
            APPLY,
            map(vec![
                ("transformation", value(transformation)),
                ("reason", value(reason)),
                ("author", value(&request.author)),
            ]),
            map(Vec::new()),
        ),
    };
    let stage = map(vec![
        ("id", value(stage_of(&request.mode))),
        ("uses", value(uses)),
        ("foreach", value("$inputs.items")),
        ("concurrency", value(request.concurrency)),
        ("inputs", map(vec![(TRAJECTORY_PORT, value("$item"))])),
        ("with", with),
    ]);
    yaml(&map(vec![
        ("schema", value("splinter.recipe/v2")),
        (
            "name",
            value(format!("counterfactual-{}", stage_of(&request.mode))),
        ),
        (
            "inputs",
            map(vec![(
                "items",
                map(vec![("kind", value("files")), ("path", value(items))]),
            )]),
        ),
        ("models", models),
        ("stages", Yaml::Sequence(vec![stage])),
    ]))
}

/// Runs the batch `request` asks of `project`: planned, resolved by
/// `resolve` (the task repository and the recipe text), carried out by
/// `execute` in its run directory, and every item its run committed stored
/// in the project, however the run ended.
///
/// # Errors
/// The batch cannot be planned or resolved; the run stopped (what it
/// committed is stored, and the same request continues it).
pub fn run_batch(
    project: &Path,
    request: &BatchRequest,
    resolve: impl Fn(&Path, &str) -> Result<Resolved, String>,
    execute: impl Fn(&Resolved, &Path) -> Result<(), String>,
) -> Result<BatchReport, RefineError> {
    let plan = plan_batch(project, request)?;
    if plan.pending.is_empty() {
        return Ok(BatchReport { plan, stored: 0 });
    }
    let resolved = resolve(project, &plan.recipe).map_err(refused)?;
    let executed = execute(&resolved, &plan.run);
    let stored = import_batch(project, &plan.run)?;
    match executed {
        Ok(()) => Ok(BatchReport { plan, stored }),
        Err(why) => Err(refused(format!(
            "the batch stopped after storing {stored} new records: {why}; run it again to continue"
        ))),
    }
}

/// The JSON file `name` an item product `dir` holds; none for a rejected
/// or unfinished item.
fn product<T: serde::de::DeserializeOwned>(
    dir: &Path,
    name: &str,
) -> Result<Option<T>, RefineError> {
    let path = dir.join("out").join(name);
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| refused(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(refused(format!("{}: {e}", path.display()))),
    }
}

/// Stores every proposal and counterfactual the batch run `run` committed
/// and the project does not hold yet; how many were added.
///
/// # Errors
/// A committed item cannot be read, or a record cannot be written.
pub fn import_batch(project: &Path, run: &Path) -> Result<usize, RefineError> {
    let mut stored = 0;
    for stage in ["propose", "apply"] {
        let Ok(entries) = std::fs::read_dir(run.join("_items").join(stage)) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        let (mut proposed, mut counterfactuals) = (proposal_ids(project)?, made(project)?);
        for dir in dirs {
            if let Some(found) = product::<TransformationProposal>(&dir, "proposal.json")? {
                if proposed.insert(found.id.clone()) {
                    transform_proposal::append(&project.join(PROPOSALS_FILE), &found)
                        .map_err(|e| refused(e.to_string()))?;
                    stored += 1;
                }
            }
            let (Some(derived), Some(who)) = (
                product::<DerivedTrajectory>(&dir, "derived.json")?,
                product::<Made>(&dir, "made.json")?,
            ) else {
                continue;
            };
            let id = derived.store(project).map_err(refused)?;
            if counterfactuals.insert(id.clone()) {
                let made = derived.counterfactual.as_ref();
                let event = AnnotationEvent::now(
                    derived.source.trace.clone(),
                    Annotation::Counterfactual {
                        derived: id,
                        transformation: made.map_or(TransformationKind::AlternativeSolution, |c| {
                            c.transformation.kind()
                        }),
                        branch_point: made.and_then(|c| c.branch_point),
                        reason: who.reason,
                    },
                    &who.author,
                );
                annotations::append(&annotation_file(project), &event).map_err(refused)?;
                stored += 1;
            }
        }
    }
    Ok(stored)
}

/// Stores what every batch run under the project's `runs/counterfactuals/`
/// committed and the project does not hold yet (a batch started detached,
/// finished, stopped or still running); how many records were added.
///
/// # Errors
/// As [`import_batch`].
pub fn import_batches(project: &Path) -> Result<usize, RefineError> {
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
        stored += import_batch(project, &run)?;
    }
    Ok(stored)
}
