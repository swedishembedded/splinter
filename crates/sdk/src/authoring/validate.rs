// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiers proven before an agent is ever
// graded by them, for its clients. If your team needs expertise in
// validating agent tasks and their verifiers, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Validating a project's tasks: each read from its files, then the ones
//! that hold run on this machine's execution worker (doing nothing, the
//! reference solution, and each attack of the catalogue in the task's own
//! sandbox), every result appended to the project's records
//! ([`splinter_factory::task_validation`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_factory::collection::{self, TaskSource};
use splinter_factory::external_input::BoundInputs;
use splinter_factory::task_validation::{self, Check, Outcome, TaskValidation};

use super::{locate, run_dir, DEFAULT_ENVIRONMENT};
use crate::{Config, Error};

pub use splinter_factory::task_validation::{validations, TaskValidation as Validation};

/// What to validate, and how.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValidateRequest {
    /// The tasks, by reference (`ID` or `COLLECTION:ID`); every task of
    /// every collection of the project when empty.
    pub tasks: Vec<String>,
    /// The environment file the attempts run in, relative to the project;
    /// [`DEFAULT_ENVIRONMENT`] when not given.
    pub environment: Option<String>,
    /// The seed the attempts are drawn by; drawn when not given.
    pub seed: Option<u64>,
    /// The run directory the attempts are made in; `runs/validate-HEX`
    /// (named by the recipe) when not given.
    pub out: Option<PathBuf>,
}

/// What [`validate_tasks`] found.
#[derive(Clone, Debug, Serialize)]
pub struct Validated {
    /// Each task's validation, as recorded.
    pub validations: Vec<TaskValidation>,
    /// The runs the attempts were made in, one per collection.
    pub runs: Vec<PathBuf>,
    /// The seed the attempts were drawn by, when any ran: given, or drawn
    /// (passing it again reproduces the run).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

impl Validated {
    /// Whether every task validated is valid.
    #[must_use]
    pub fn all_valid(&self) -> bool {
        self.validations.iter().all(|v| v.valid)
    }
}

/// Validates the tasks `request` names in the project of `config` (its
/// working directory) and appends each result to its records.
///
/// Each task is read from its files first ([`task_validation::static_checks`]);
/// the ones that hold are attempted by doing nothing and by their reference
/// solution, one run per collection, on the execution worker this machine
/// offers. A run that cannot start (no worker) or stops leaves those checks
/// not run, with why, and the task not valid.
///
/// # Errors
/// A reference names no task, or the records cannot be written.
pub fn validate_tasks(config: &Config, request: &ValidateRequest) -> Result<Validated, Error> {
    let project = config.working_dir.as_path();
    let environment = request
        .environment
        .clone()
        .unwrap_or_else(|| DEFAULT_ENVIRONMENT.to_owned());
    let targets = targets(project, &request.tasks)?;
    let mut validations = Vec::new();
    let mut runs = Vec::new();
    let mut seed = None;
    let mut by_collection: BTreeMap<String, Vec<(TaskSource, Pending)>> = BTreeMap::new();
    for (collection, source) in targets {
        match task_validation::prepare(project, &source) {
            Err(why) => validations.push(TaskValidation::of(
                &collection,
                &source.id,
                None,
                vec![failed("environment", why)],
                None,
            )),
            Ok(task) => {
                let checks = task_validation::static_checks(project, &source, &task, &environment);
                let pending = Pending {
                    revision: task.revision.clone(),
                    has_reference: task.has_reference,
                    answers: task.answers.clone(),
                    checks,
                };
                by_collection
                    .entry(collection)
                    .or_default()
                    .push((source, pending));
            }
        }
    }
    for (collection, tasks) in by_collection {
        let runnable: BTreeMap<String, bool> = tasks
            .iter()
            .filter(|(_, p)| p.checks.iter().all(|c| c.outcome == Outcome::Passed))
            .map(|(s, p)| (s.id.clone(), p.has_reference))
            .collect();
        let answers: BTreeMap<String, BTreeMap<String, String>> = tasks
            .iter()
            .filter(|(s, _)| runnable.contains_key(&s.id))
            .map(|(s, p)| (s.id.clone(), p.answers.clone()))
            .collect();
        let probes = task_validation::probes(&answers);
        let mut executed = BTreeMap::new();
        let mut run = None;
        if !runnable.is_empty() {
            let drawn = *seed.get_or_insert_with(|| {
                request
                    .seed
                    .unwrap_or_else(|| splinter_model::seed::draw().value())
            });
            let planned = Planned {
                collection: &collection,
                tasks: &runnable,
                probes: &probes,
                environment: &environment,
                seed: drawn,
            };
            let dir = attempt(config, &planned, request)?;
            executed = task_validation::checks_from_run(&dir.0, &runnable, &probes, &dir.1);
            runs.push(dir.0.clone());
            run = Some(dir.0);
        }
        for (source, pending) in tasks {
            let mut checks = pending.checks;
            if let Some(more) = executed.remove(&source.id) {
                checks.extend(more);
            }
            let ran = runnable
                .contains_key(&source.id)
                .then(|| run.clone())
                .flatten();
            validations.push(TaskValidation::of(
                &collection,
                &source.id,
                Some(pending.revision),
                checks,
                ran,
            ));
        }
    }
    for validation in &validations {
        task_validation::record(project, validation).map_err(|e| Error::Refused(e.to_string()))?;
    }
    Ok(Validated {
        validations,
        runs,
        seed,
    })
}

/// A task read and checked from its files, waiting for its attempts.
struct Pending {
    revision: splinter_core::digest::Digest,
    has_reference: bool,
    answers: BTreeMap<String, String>,
    checks: Vec<Check>,
}

/// The attempts of one collection's tasks: what [`attempt`] makes.
struct Planned<'a> {
    collection: &'a str,
    /// The tasks, by id, with whether each holds a reference solution.
    tasks: &'a BTreeMap<String, bool>,
    probes: &'a [task_validation::PlannedProbe],
    environment: &'a str,
    seed: u64,
}

fn failed(name: &str, why: String) -> Check {
    Check {
        name: name.to_owned(),
        outcome: Outcome::Failed,
        detail: why,
    }
}

/// Each task `references` names, with its collection; every task of every
/// collection when it names none.
fn targets(project: &Path, references: &[String]) -> Result<Vec<(String, TaskSource)>, Error> {
    let refuse = |e: collection::LoadError| Error::Refused(e.to_string());
    if references.is_empty() {
        let mut all = Vec::new();
        for file in super::collection_files(project).map_err(super::refused)? {
            for source in collection::task_sources(project, &file).map_err(refuse)? {
                all.push((file.clone(), source));
            }
        }
        if all.is_empty() {
            return Err(Error::Refused(
                "the project holds no task (`splinter tasks new` writes one)".into(),
            ));
        }
        return Ok(all);
    }
    references
        .iter()
        .map(|reference| {
            let (file, id) = locate(project, reference)?;
            let source = collection::task_sources(project, &file)
                .map_err(refuse)?
                .into_iter()
                .find(|s| s.id == id)
                .ok_or_else(|| Error::Refused(format!("{file} has no task {id}")))?;
            Ok((file, source))
        })
        .collect()
}

/// Makes the attempts `planned` says in a run: the run directory, and why
/// their checks were not made when the run did not get that far (empty
/// when it finished).
fn attempt(
    config: &Config,
    planned: &Planned<'_>,
    request: &ValidateRequest,
) -> Result<(PathBuf, String), Error> {
    let collection = planned.collection;
    let ids: Vec<String> = planned.tasks.keys().cloned().collect();
    let with_reference: Vec<String> = planned
        .tasks
        .iter()
        .filter(|(_, has)| **has)
        .map(|(id, _)| id.clone())
        .collect();
    let text = task_validation::recipe(
        collection,
        &ids,
        &with_reference,
        planned.probes,
        planned.environment,
        planned.seed,
    );
    let project = &config.working_dir;
    let resolved = crate::factory::resolve_text(config, project, &text, &BoundInputs::default())
        .map_err(|e| Error::Refused(e.to_string()))?;
    let dir = match &request.out {
        Some(out) => project.join(out).join(collection_stem(collection)),
        None => run_dir(project, "validate", &text),
    };
    let why = match crate::factory::carry_out(config, &resolved, &dir) {
        Err(e) => format!("the run did not start: {e}"),
        Ok(Err(e)) => format!("the run stopped: {e}"),
        Ok(Ok(_)) => "the run made no attempt at it".to_owned(),
    };
    Ok((dir, why))
}

/// The collection file's name without its directory and extension.
fn collection_stem(collection: &str) -> String {
    Path::new(collection).file_stem().map_or_else(
        || collection.to_owned(),
        |s| s.to_string_lossy().into_owned(),
    )
}
