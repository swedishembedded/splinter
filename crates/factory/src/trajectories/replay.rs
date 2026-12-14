// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Replaying a derived trajectory: a fork of its trial's run with one
//! attempt stage added that replays it (`replay:`), carried out, its trial
//! read back and recorded as a `replay` annotation event.
//!
//! A counterfactual is run the same way: its kept steps' tool calls run
//! again in the task's environment, the agent goes on (after the turn the
//! counterfactual adds, when it adds one), the task's verifier grades the
//! end. A generated correction is run as a fork correction instead
//! ([`crate::derive::corrections`] restricted to its trial): a teacher
//! writes the guidance at its branch point, held to that point by the
//! schema it answers, and the continuation goes on from there.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_yaml::{Mapping, Value as Yaml};
use splinter_core::digest::Digest;

use super::{annotation_file, RefineError};
use crate::derive::CorrectionRequest;
use crate::external_input::BoundInputs;
use crate::refine::annotations::{self, Annotation, AnnotationEvent};
use crate::refine::replay::{run_dir, ReplayOf, REPLAY_FILE};
use crate::refine::{DerivedTrajectory, Transformation};

/// The directory of a project the files a generated correction's teacher
/// is held by are kept in.
pub const CORRECTIONS_DIR: &str = "trajectories/corrections";

/// A replay to make.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, Serialize)]
pub struct ReplayRequest {
    /// The derived trajectory.
    pub derived: Digest,
    /// The replay's run directory.
    pub out: PathBuf,
    /// The model role that continues; the source stage's own when `None`.
    pub model: Option<String>,
    /// The replay attempt's seed.
    pub seed: u64,
    /// Who asked for it, as the annotation names them.
    pub author: String,
    /// The model role that writes a generated correction's guidance; only
    /// a generated correction takes one.
    #[serde(default)]
    pub teacher: Option<String>,
}

/// A replay made and recorded.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Replayed {
    /// The derived trajectory.
    pub derived: Digest,
    /// The replay's run.
    pub run: PathBuf,
    /// Its attempt stage.
    pub stage: String,
    /// The recipe the replay's run carried out.
    pub recipe: String,
    /// The replay's slot, when it made a trial.
    pub slot: Option<String>,
    /// Whether the task's verifier passed it.
    pub passed: bool,
    /// How it ended.
    pub detail: String,
    /// The annotation event that records it.
    pub event: AnnotationEvent,
}

fn refused(why: impl Into<String>) -> RefineError {
    RefineError::one(why)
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

/// The recipe `text` with the replay stage of `derived` (kept at `path` in
/// the task repository) added, and only the stages it needs kept: those
/// its tasks come from, transitively, so the replay neither trains nor
/// evaluates; the stage's id.
fn with_replay(
    text: &str,
    derived: &DerivedTrajectory,
    path: &str,
    request: &ReplayRequest,
) -> Result<(String, String), RefineError> {
    let mut doc: Yaml = serde_yaml::from_str(text).map_err(|e| refused(e.to_string()))?;
    let stages = doc
        .get_mut("stages")
        .and_then(Yaml::as_sequence_mut)
        .ok_or_else(|| refused("the run's recipe has no stages"))?;
    let id_of = |s: &Yaml| s.get("id").and_then(Yaml::as_str).map(str::to_owned);
    let ids: Vec<String> = stages.iter().filter_map(id_of).collect();
    let stage = &derived.source.stage;
    let source = stages
        .iter()
        .find(|s| id_of(s).as_deref() == Some(stage.as_str()))
        .cloned()
        .ok_or_else(|| refused(format!("the run's recipe has no stage {stage}")))?;
    if source.get("uses").and_then(Yaml::as_str) != Some("attempt.collect") {
        return Err(refused(format!("{stage} is not an attempt stage")));
    }
    let tasks = source
        .get("inputs")
        .and_then(|i| i.get("tasks"))
        .cloned()
        .ok_or_else(|| refused(format!("{stage} takes no tasks input")))?;
    let with = source
        .get("with")
        .and_then(Yaml::as_mapping)
        .cloned()
        .unwrap_or_default();
    let mut replayed = Mapping::new();
    for key in crate::derive::KEPT {
        if let Some(value) = with.get(*key) {
            replayed.insert(Yaml::from(*key), value.clone());
        }
    }
    // An agent that brings its own model (its stage names none) continues
    // on it.
    if let Some(model) = request
        .model
        .clone()
        .or_else(|| with.get("model").and_then(Yaml::as_str).map(str::to_owned))
    {
        replayed.insert("model".into(), model.into());
    }
    replayed.insert("attempts".into(), 1.into());
    replayed.insert("seed".into(), request.seed.into());
    replayed.insert(
        "tasks".into(),
        Yaml::Sequence(vec![derived.source.task.clone().into()]),
    );
    replayed.insert("replay".into(), path.into());
    let id = crate::derive::fresh(&format!("{stage}-replay"), &ids);
    let mut added: Yaml = serde_yaml::from_str(&format!("{{ id: {id}, uses: attempt.collect }}"))
        .map_err(|e| refused(e.to_string()))?;
    let mut inputs = Mapping::new();
    inputs.insert("tasks".into(), tasks);
    added["inputs"] = Yaml::Mapping(inputs);
    added["with"] = Yaml::Mapping(replayed);
    stages.push(added);
    let mut needed = vec![id.clone()];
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
    Ok((
        serde_yaml::to_string(&doc).map_err(|e| refused(e.to_string()))?,
        id,
    ))
}

/// How a planned run carries a derived trajectory on.
enum How {
    /// A replay stage added to the run's recipe.
    Replay { recipe: String, stage: String },
    /// A fork correction of its trial, the teacher's guidance held to the
    /// step `keep`.
    Correct { at: u64, keep: u64, teacher: String },
}

/// A replay checked and laid out: the derived trajectory, the run it
/// forks, and how the run carries it on.
struct Planned {
    derived: DerivedTrajectory,
    source: PathBuf,
    started: crate::run::Started,
    how: How,
}

/// What `replay` of `request` would carry out, every refusal it can know
/// before anything runs: the derived trajectory or its run cannot be read,
/// the run was started from another task repository, the recipe cannot
/// take the replay stage, nothing the refinement changed altered what ran
/// (its causal validation needs no replay), or a generated correction names
/// no teacher.
fn plan(project: &Path, request: &ReplayRequest) -> Result<Planned, RefineError> {
    let derived = DerivedTrajectory::load(project, &request.derived).map_err(refused)?;
    let source = run_dir(project, &derived.source.run);
    let started = crate::run::started_with(&source).map_err(|e| refused(e.to_string()))?;
    let same = |a: &Path, b: &Path| std::fs::canonicalize(a).ok() == std::fs::canonicalize(b).ok();
    if !same(&started.repository, project) {
        return Err(refused(format!(
            "{} was started from {}, and the derived trajectory is kept in {}: a replay reads it \
             from the run's task repository",
            source.display(),
            started.repository.display(),
            project.display()
        )));
    }
    let original = super::recorded(&super::TrialName {
        run: source.clone(),
        stage: derived.source.stage.clone(),
        slot: derived.source.slot.clone(),
    })?;
    if derived.counterfactual.is_none()
        && !crate::refine::causal::analyse(&original.trajectory, &derived.refinement)
            .replay_required
    {
        return Err(refused(format!(
            "{} needs no replay: nothing its refinement changed altered what ran, so its record is \
             the original recorded execution",
            request.derived
        )));
    }
    let correction = derived
        .counterfactual
        .as_ref()
        .and_then(|c| match c.transformation {
            Transformation::GenerateCorrection { at } => Some((at, c.branch_point.unwrap_or(at))),
            _ => None,
        });
    let how = match correction {
        Some((at, keep)) => How::Correct {
            at,
            keep,
            teacher: request.teacher.clone().ok_or_else(|| {
                refused(
                    "a generated correction is written by a teacher: name the model role that \
                     writes it",
                )
            })?,
        },
        None => {
            let path = DerivedTrajectory::path(Path::new(""), &request.derived)
                .to_string_lossy()
                .into_owned();
            let (recipe, stage) = with_replay(&started.recipe, &derived, &path, request)?;
            How::Replay { recipe, stage }
        }
    };
    Ok(Planned {
        derived,
        source,
        started,
        how,
    })
}

/// Whether `request` can be replayed, refused with every reason known
/// before anything runs (see [`replay`]); nothing is written.
///
/// # Errors
/// As [`replay`]'s refusals before it resolves the recipe.
pub fn check_replay(project: &Path, request: &ReplayRequest) -> Result<(), RefineError> {
    plan(project, request).map(|_| ())
}

/// Replays the derived trajectory `request.derived` of `project` in a fork
/// of its trial's run at `request.out`: the run's recipe with a replay
/// stage added, resolved by `resolve`, forked so every stage it holds is
/// reused, carried out by `execute`; the replay's trial is read back and
/// recorded as a `replay` event in the project's annotation file. A
/// generated correction is carried out as a fork correction of its trial
/// whose teacher (`request.teacher`) writes the guidance at its branch
/// point. The source run is not changed.
///
/// # Errors
/// The derived trajectory or its run cannot be read; the run's task
/// repository is not `project` (where the derived trajectory is kept); the
/// refinement changed nothing that ran, so it needs no replay; the recipe
/// cannot take the stage; a generated correction names no teacher, or its
/// trial is not the last failed attempt of its task; resolving, forking or
/// carrying out fails; the event cannot be written.
pub fn replay<R>(
    project: &Path,
    request: &ReplayRequest,
    resolve: impl FnOnce(&Path, &str, &BoundInputs) -> Result<R, String>,
    execute: impl FnOnce(&R, &Path) -> Result<(), String>,
) -> Result<Replayed, RefineError> {
    let Planned {
        derived,
        source,
        started,
        how,
    } = plan(project, request)?;
    let (recipe, stage) = match how {
        How::Replay { recipe, stage } => {
            let resolved =
                resolve(&started.repository, &recipe, &started.bound).map_err(refused)?;
            crate::run::fork(&source, &request.out).map_err(|e| refused(e.to_string()))?;
            write_replay_of(request, &derived, &stage)?;
            execute(&resolved, &request.out).map_err(refused)?;
            (recipe, stage)
        }
        How::Correct { at, keep, teacher } => {
            let (instruction, output_schema) = correction_files(project, request, at, keep)?;
            let made = crate::derive::corrections(
                &source,
                &request.out,
                &CorrectionRequest {
                    stage: derived.source.stage.clone(),
                    slots: vec![derived.source.slot.clone()],
                    teacher,
                    instruction,
                    output_schema,
                    model: request.model.clone(),
                    seed: request.seed,
                    counterfactual: None,
                },
                resolve,
                execute,
            )
            .map_err(|e| refused(e.to_string()))?;
            write_replay_of(request, &derived, &made.stage)?;
            (made.recipe, made.stage)
        }
    };
    record(project, request, &derived, recipe, stage)
}

/// Names, in the run at `request.out`, the derived trajectory its stage
/// `stage` carries on: what a dataset reads before it trusts the run.
fn write_replay_of(
    request: &ReplayRequest,
    derived: &DerivedTrajectory,
    stage: &str,
) -> Result<(), RefineError> {
    let of = ReplayOf {
        derived: request.derived.clone(),
        stage: stage.to_owned(),
        source: derived.source.run.clone(),
    };
    let record = request.out.join(REPLAY_FILE);
    let bytes = serde_json::to_vec_pretty(&of).map_err(|e| refused(e.to_string()))?;
    std::fs::write(&record, bytes).map_err(|e| refused(format!("{}: {e}", record.display())))
}

/// The instruction and the schema, files of `project`, that hold the
/// teacher of the generated correction `request` runs to its failed step
/// `at`: it keeps the steps through `keep` and writes the guidance that
/// follows them.
fn correction_files(
    project: &Path,
    request: &ReplayRequest,
    at: u64,
    keep: u64,
) -> Result<(String, String), RefineError> {
    let dir = Path::new(CORRECTIONS_DIR).join(&request.derived.hex()[..16]);
    let instruction = format!(
        "The attempt shown failed its task. It went wrong at step {at}. Keep every step through \
         step {keep}, and write the guidance a reviewer would give the agent at that point so \
         that it completes the task correctly from there: what to do instead, in one or two \
         sentences. Answer with keep_through {keep} and the guidance.\n"
    );
    let schema = serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["keep_through", "guidance"],
        "properties": {
            "keep_through": {"type": "integer", "const": keep},
            "guidance": {"type": "string", "minLength": 1},
        },
    });
    let write = |name: &str, text: &str| -> Result<String, RefineError> {
        let path = project.join(&dir).join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| refused(format!("{}: {e}", parent.display())))?;
        }
        std::fs::write(&path, text).map_err(|e| refused(format!("{}: {e}", path.display())))?;
        Ok(dir.join(name).to_string_lossy().into_owned())
    };
    Ok((
        write("locate.md", &instruction)?,
        write("fork.json", &format!("{schema:#}\n"))?,
    ))
}

/// The trial the run at `request.out` made in `stage` for the derived
/// trajectory's task, read back and recorded as a `replay` event.
fn record(
    project: &Path,
    request: &ReplayRequest,
    derived: &DerivedTrajectory,
    recipe: String,
    stage: String,
) -> Result<Replayed, RefineError> {
    let trial = crate::view::read_trials(&request.out.join(&stage))
        .map_err(|e| refused(e.to_string()))?
        .flatten()
        .find(|t| t.task == derived.source.task);
    let (slot, passed, replay_trace, detail) = match &trial {
        None => (None, false, None, "the replay made no trial".to_owned()),
        Some(t) => (
            Some(t.slot.to_string()),
            t.verified_success(),
            t.trace.as_ref().map(|f| f.digest.clone()),
            t.grade.cause.as_ref().map_or_else(
                || format!("score {:?}, counted {}", t.grade.score, t.grade.counted),
                |c| c.message.clone(),
            ),
        ),
    };
    let run = super::run_name(project, &request.out);
    let event = AnnotationEvent::now(
        derived.source.trace.clone(),
        Annotation::Replay {
            derived: request.derived.clone(),
            run: run.clone(),
            stage: stage.clone(),
            slot: slot.clone().unwrap_or_default(),
            replay_trace,
            passed,
            detail: detail.clone(),
        },
        &request.author,
    );
    annotations::append(&annotation_file(project), &event).map_err(refused)?;
    Ok(Replayed {
        derived: request.derived.clone(),
        run: request.out.clone(),
        stage,
        recipe,
        slot,
        passed,
        detail,
        event,
    })
}
