// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Refining the trajectories a project's runs recorded, message by message:
//! what `splinter trajectories` and the workbench's Trajectories view call.
//! The formats and the operations are the learning factory's
//! ([`splinter_factory::refine`], [`splinter_factory::trajectories`]); this
//! module adds what needs this machine: a preview's run resolved and its
//! tokens counted by the configured brain, and a replay carried out.
//!
//! - Every message of a recorded trajectory is a [`MessageId`]
//!   (`DIGEST#STEP`), the same on every read; [`message_ids`] names a
//!   trial's steps.
//! - [`annotate`] sets messages to a disposition (supervise, context only,
//!   omit, or restore), [`note`] writes a note, [`annotations`] reads a
//!   trajectory's back with its history, and [`refinement_status`] where
//!   every annotated trajectory of the project stands.
//! - [`commit`] makes a derived trajectory of a trajectory's dispositions
//!   and edits; [`derived`] reads one back.
//! - [`preview`] projects a trajectory through the dataset build's own
//!   projection, with its validation and evidence class.
//! - [`replay`] replays a derived trajectory and records the verifier's
//!   verdict; [`start_replay`] checks one and starts it as a detached job
//!   (`splinter trajectories replay` run by the job launcher), so it goes
//!   on when the caller ends.
//! - [`slot_of`] resolves a trial named as the trials table names it to the
//!   slot its run recorded, the one resolution every action on a chosen
//!   trial uses.
//! - [`list`] lists every recorded trajectory of the project's runs,
//!   filtered and paged: what the Trajectories view shows.

use std::path::Path;

pub use splinter_factory::query::{Page, Paged};
pub use splinter_factory::refine::annotations::{Annotation, AnnotationEvent, Marking};
pub use splinter_factory::refine::causal::{CausalFinding, CausalReport, FindingKind};
pub use splinter_factory::refine::{
    DerivedTrajectory, Disposition, Edit, EvidenceClass, MessageId, NewCall, NewMessage, Origin,
    Refinement, SourceTrial, ANNOTATIONS_FILE, ANNOTATION_SCHEMA, DERIVED_DIR, DERIVED_SCHEMA,
};
pub use splinter_factory::training::TokenCount;
pub use splinter_factory::trajectories::{
    annotate, annotation_file, annotations, check_replay, commit, message_ids, note,
    refinement_status, AnnotateRequest, CommitRequest, Committed, Preview, PreviewCall,
    PreviewError, PreviewMessage, PreviewRequest, PreviewSettings, RefineError, RefinementState,
    RefinementStatus, ReplayRequest, Replayed, Subject, TokenCounts, TrajectoryAnnotations,
    TrajectoryFilter, TrajectoryRow, TrialName, Validation, FILTER_KEYS,
};

pub use splinter_core::factory::execution::SlotKey;
use splinter_factory::recipe::ModelRef;
use splinter_factory::resolve::Resolved;
pub use splinter_factory::training::RenderedLine;
pub use splinter_model::served_train::{RenderedExample, RenderedSegment};

use crate::jobs::{JobSubmission, Jobs};
use crate::project::{discover, ControllerCommand, Project};
use crate::{Config, Error};

/// Every recorded trajectory of the runs of `project` (those under its run
/// roots) that `filter` keeps, by `page`, read as `config` reads runs.
///
/// # Errors
/// The annotation file does not read; a run's stages or trials do not.
pub fn list(
    config: &Config,
    project: &Project,
    filter: &TrajectoryFilter,
    page: Page,
) -> Result<Paged<TrajectoryRow>, Error> {
    list_runs(config, &project.dir, &discover(project), filter, page)
}

/// [`list`] over the runs `runs` of the project in `project`.
///
/// # Errors
/// As [`list`].
pub fn list_runs(
    config: &Config,
    project: &Path,
    runs: &[std::path::PathBuf],
    filter: &TrajectoryFilter,
    page: Page,
) -> Result<Paged<TrajectoryRow>, Error> {
    splinter_factory::trajectories::list(project, runs, &config.jobs.owner, filter, page)
        .map_err(refused)
}

/// The slot of the trial the attempt stage `stage` of `run` recorded for
/// `task`, at index `index` among the task's attempts in the pass `pass`, as
/// its attempt `attempt`. The pass is part of the name: a stage may hold
/// several, each with the same tasks and indexes, so the slot is never
/// assumed to be named after the stage.
///
/// # Errors
/// The stage cannot be read, or holds no such trial.
pub fn slot_of(
    run: &Path,
    stage: &str,
    pass: &str,
    task: &str,
    index: u32,
    attempt: u32,
) -> Result<SlotKey, Error> {
    use splinter_factory::query::{self, FilterError, TrialFilter};
    let filter: TrialFilter = format!("task={task}")
        .parse()
        .map_err(|e: FilterError| refused(e))?;
    let mut offset = 0;
    loop {
        let page = Page::new(offset, query::MAX_PAGE_SIZE).map_err(refused)?;
        let paged = query::trials(run, stage, page, &filter).map_err(refused)?;
        let found = paged
            .items
            .into_iter()
            .map(|row| row.trial)
            .find(|t| t.slot.pass == pass && t.slot.slot == index && t.attempt == attempt);
        match (found, paged.next) {
            (Some(trial), _) => return Ok(trial.slot),
            (None, Some(next)) => offset = next,
            (None, None) => {
                return Err(refused(format!(
                    "no trial {pass}/{task}#{index}.{attempt} in {stage}"
                )))
            }
        }
    }
}

/// The derived trajectory `id` of `project`, checked to be what its
/// identifier names.
///
/// # Errors
/// It is not there, does not parse, or was changed.
pub fn derived(
    project: &Path,
    id: &splinter_core::digest::Digest,
) -> Result<DerivedTrajectory, Error> {
    DerivedTrajectory::load(project, id).map_err(Error::Refused)
}

/// How a preview is configured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewDataset {
    /// The settings of a `dataset.project` stage of the trial's run.
    Stage(String),
    /// A dataset for a model role of the run (or a model reference) that
    /// names nothing else, with these changes.
    Target {
        /// The role or reference.
        target: String,
        /// The projection, when not `native-sft`.
        projection: Option<String>,
        /// `supervise: productive` instead of `all`.
        productive: bool,
        /// Whether the record keeps the target's reasoning.
        thinking: bool,
        /// The longest record kept, in the target's tokens.
        max_block: Option<u64>,
    },
}

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// The run `run` resolved again from the repository and recipe it started
/// with.
fn resolved_run(config: &Config, run: &Path) -> Result<Resolved, Error> {
    crate::factory::resolve_run(config, run).map_err(refused)
}

/// The settings `dataset` names for a preview of a trial of the run
/// `resolved`.
///
/// # Errors
/// The stage is not an SFT dataset of attempts, builds a control, or names
/// an unbound role; the target is neither a role of the run nor a model
/// reference.
pub fn preview_settings(
    resolved: &Resolved,
    dataset: &PreviewDataset,
) -> Result<PreviewSettings, Error> {
    match dataset {
        PreviewDataset::Stage(stage) => {
            PreviewSettings::of_dataset(resolved, stage).map_err(refused)
        }
        PreviewDataset::Target {
            target,
            projection,
            productive,
            thinking,
            max_block,
        } => {
            let model = match resolved.model(target) {
                Some(model) => model.clone(),
                None => target.parse::<ModelRef>().map_err(|e| {
                    refused(format!(
                        "{target} is neither a model role of the run nor a model reference: {e}"
                    ))
                })?,
            };
            let mut settings = PreviewSettings::new(model);
            if let Some(projection) = projection {
                settings.projection.clone_from(projection);
            }
            if *productive {
                settings.supervise = splinter_factory::ops::Supervise::Productive;
            }
            settings.thinking = *thinking;
            settings.max_block = *max_block;
            Ok(settings)
        }
    }
}

/// The preview of `subject` of the trial `trial` under `dataset`, through
/// the dataset build's own projection: the run resolved again, the project
/// the working directory of `config`, the record rendered by the configured
/// brain service with the target's chat template and its per-token loss mask
/// (absent, with why, when none is configured or it renders nothing: the
/// mask is then per message), and its tokens counted.
///
/// # Errors
/// The run does not resolve; the settings are refused; the trial, the
/// refinement or the projection fails ([`PreviewError`]).
pub fn preview(
    config: &Config,
    trial: &TrialName,
    subject: Subject,
    dataset: &PreviewDataset,
) -> Result<Preview, Error> {
    let resolved = resolved_run(config, &trial.run)?;
    let settings = preview_settings(&resolved, dataset)?;
    let trainer = crate::factory::trainer(config);
    splinter_factory::trajectories::preview(
        &resolved,
        &config.working_dir,
        &PreviewRequest {
            trial: trial.clone(),
            subject,
            settings,
        },
        trainer
            .as_ref()
            .map(|t| t as &dyn splinter_factory::training::Trainer),
    )
    .map_err(refused)
}

/// Replays the derived trajectory `request.derived` of the project of
/// `config` (its working directory) in a fork of its trial's run, carried
/// out in this process on this machine's worker, and records the
/// verifier's verdict.
///
/// # Errors
/// As [`splinter_factory::trajectories::replay`]; the replay's run stops
/// (`splinter resume DIR` continues it, and a replay is then recorded by
/// replaying again).
pub fn replay(config: &Config, request: &ReplayRequest) -> Result<Replayed, Error> {
    splinter_factory::trajectories::replay(
        &config.working_dir,
        request,
        |repository, text, bound| {
            crate::factory::resolve_text(config, repository, text, bound).map_err(|e| e.to_string())
        },
        |resolved, out| match crate::factory::carry_out(config, resolved, out) {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(e)) => Err(format!(
                "the replay's run stopped: {e}; `splinter resume {}` continues it",
                out.display()
            )),
            Err(e) => Err(e.to_string()),
        },
    )
    .map_err(refused)
}

/// The dataset a preview of a trial of the attempt stage `stage` of
/// `resolved` is made under when none is named: the run's first
/// `dataset.project` stage that previews (a supervised dataset of that
/// stage's attempts, no negative control), else a dataset for the model
/// role the stage's attempts were made with.
///
/// # Errors
/// No dataset of the run reads the stage and the stage names no model.
pub fn default_dataset(resolved: &Resolved, stage: &str) -> Result<PreviewDataset, Error> {
    let built = resolved.plan.stages.iter().find(|s| {
        s.operation == "dataset.project"
            && s.sources("attempts").contains(&stage)
            && PreviewSettings::of_dataset(resolved, &s.key).is_ok()
    });
    if let Some(dataset) = built {
        return Ok(PreviewDataset::Stage(dataset.key.clone()));
    }
    let model = resolved
        .plan
        .stage(stage)
        .and_then(|s| s.params.get("model"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            refused(format!(
                "no dataset of the run reads {stage}, and {stage} names no model to preview a \
                 record for"
            ))
        })?;
    Ok(PreviewDataset::Target {
        target: model.to_owned(),
        projection: None,
        productive: false,
        thinking: false,
        max_block: None,
    })
}

/// [`preview`] under the run's [`default_dataset`] for the trial's stage:
/// the dataset chosen, and the preview.
///
/// # Errors
/// As [`preview`] and [`default_dataset`].
pub fn preview_as_built(
    config: &Config,
    trial: &TrialName,
    subject: Subject,
) -> Result<(PreviewDataset, Preview), Error> {
    let resolved = resolved_run(config, &trial.run)?;
    let dataset = default_dataset(&resolved, &trial.stage)?;
    let settings = preview_settings(&resolved, &dataset)?;
    let trainer = crate::factory::trainer(config);
    let preview = splinter_factory::trajectories::preview(
        &resolved,
        &config.working_dir,
        &PreviewRequest {
            trial: trial.clone(),
            subject,
            settings,
        },
        trainer
            .as_ref()
            .map(|t| t as &dyn splinter_factory::training::Trainer),
    )
    .map_err(refused)?;
    Ok((dataset, preview))
}

/// The job that replays `request` in the project of `config` (its working
/// directory): `splinter trajectories replay` run by `controller`'s
/// program with the state and job roots of `config`, naming the project
/// and the replay's run by absolute path, as a job runs in its own
/// attempt directory.
#[must_use]
pub fn replay_job(
    config: &Config,
    controller: &ControllerCommand,
    request: &ReplayRequest,
) -> splinter_core::job::JobSpec {
    let rooted = controller.rooted(config);
    let absolute = |p: &Path| {
        let p = if p.is_absolute() {
            p.to_path_buf()
        } else {
            config.working_dir.join(p)
        };
        p.to_string_lossy().into_owned()
    };
    let mut command = vec![rooted.program.to_string_lossy().into_owned()];
    command.extend(rooted.flags);
    command.extend([
        "trajectories".to_owned(),
        "replay".to_owned(),
        request.derived.to_string(),
        "--out".to_owned(),
        absolute(&request.out),
        "--seed".to_owned(),
        request.seed.to_string(),
        "--author".to_owned(),
        request.author.clone(),
        "--project".to_owned(),
        absolute(&config.working_dir),
    ]);
    if let Some(model) = &request.model {
        command.extend(["--model".to_owned(), model.clone()]);
    }
    if let Some(teacher) = &request.teacher {
        command.extend(["--teacher".to_owned(), teacher.clone()]);
    }
    splinter_core::job::JobSpec::single(command)
}

/// Checks `request` as [`check_replay`] does and starts it as a detached
/// job of `controller` ([`replay_job`]): the replay goes on when the caller
/// ends, and its verdict is recorded as the annotation file's `replay`
/// event when it does.
///
/// # Errors
/// The replay is refused ([`check_replay`]), or the job cannot be
/// submitted.
pub fn start_replay(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    request: &ReplayRequest,
) -> Result<JobSubmission, Error> {
    check_replay(&config.working_dir, request).map_err(refused)?;
    jobs.submit(&replay_job(config, controller, request))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replay_job_names_the_project_and_its_run_absolutely() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::from_vars(|_| None, &dir.path().join("home"));
        config.working_dir = dir.path().to_path_buf();
        let controller = ControllerCommand {
            program: "/bin/splinter".into(),
            flags: vec!["--harbor-worker=/bin/worker".into()],
        };
        let request = ReplayRequest {
            derived: splinter_core::digest::Digest::of(b"derived"),
            out: "runs/vim-replay".into(),
            model: None,
            // seed: a stated seed is passed on as given.
            seed: 9,
            author: "reviewer".into(),
            teacher: Some("teacher".into()),
        };
        let command = replay_job(&config, &controller, &request).command;
        let after = |flag: &str| {
            let at = command.iter().position(|a| a == flag).unwrap();
            command[at + 1].clone()
        };
        assert_eq!(command[0], "/bin/splinter");
        assert!(command.contains(&"--harbor-worker=/bin/worker".to_owned()));
        assert_eq!(
            after("--project"),
            dir.path().to_string_lossy().into_owned()
        );
        assert_eq!(
            after("--out"),
            dir.path().join("runs/vim-replay").to_string_lossy()
        );
        assert_eq!(after("--seed"), "9");
        assert_eq!(after("--teacher"), "teacher");
        assert!(command.iter().any(|a| a.starts_with("--state=")));
    }
}
