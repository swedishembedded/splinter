// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where a capability stands, read from the project's runs: their
//! evaluations, their attempts and their training stages. A training loss is
//! never read.
//!
//! | Status | When |
//! |---|---|
//! | `not-measured` | no run measured a model on its evaluation collections |
//! | `baseline-measured` | an attempt stage or an evaluation measured a model on them, and no candidate improved |
//! | `in-development` | a candidate was trained on its task collections after the newest evaluation of one, and not evaluated on them yet |
//! | `improvement-measured` | the newest evaluated candidate improved on its evaluation collections (the evaluation's paired decision) |
//! | `acceptance-criteria-met` | and its pass rate and difference meet the acceptance criteria, and an evaluation on each retention requirement shows nothing lost |
//! | `regression-found` | an evaluation of the newest candidate shows it worse than its baseline: the per-task difference's interval wholly below zero, or a retention collection's pass rate down by more than `max_drop` |
//!
//! An evaluation belongs to the capability when every task it ran is a task
//! of one kind of its evaluation collections, by id, and is labelled with
//! that kind (`evaluation` for its held-out collections, `retention`,
//! `transfer`, `negative-control`, `efficiency`); the final collection's
//! examination, which names no tasks (its examiner holds them), when it ran
//! under the capability's final plan, by the plan's content, labelled
//! `final`; a training stage, when its
//! run pinned a task of the capability's task collections. An attempt stage
//! on its held-out or baseline collections is a baseline measurement, with
//! the configuration it ran under (models, agents, sandboxes), and each
//! candidate says whether one was measured under the configuration its
//! evaluation ran the baseline arm under, and what differs. Each status comes with its evidence: every
//! candidate with its evaluations and verdict, every baseline measurement,
//! every candidate still unevaluated, and every run that could not be read.
//!
//! The capability is compared across releases: each release stage of its
//! runs (or each release it names), oldest first, with the candidate it
//! promoted and what that candidate's evaluations on the capability show;
//! a release whose candidate was never evaluated on it says so, and has no
//! verdict.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_model::stats::Interval;

use crate::capability::acceptance::{
    self, Measured, RequirementEvidence, RequirementState, ON_EVALUATION,
};
use crate::capability::Capability;

mod configuration;

use crate::collection;
use crate::ops::names;
use crate::query::{self, Evaluation};
pub use configuration::{BaselineCheck, Configuration};

/// The label of the final collection's examination.
pub const ON_FINAL: &str = "final";

/// Where a capability stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Status {
    /// Nothing measured it.
    NotMeasured,
    /// A model was measured on it; no candidate improved.
    BaselineMeasured,
    /// A candidate was trained for it and not evaluated yet.
    InDevelopment,
    /// The newest evaluated candidate improved on it.
    ImprovementMeasured,
    /// And met the acceptance criteria and the retention requirements.
    AcceptanceCriteriaMet,
    /// The newest evaluated candidate is worse than its baseline.
    RegressionFound,
}

/// What an evaluation measured of a candidate on the capability.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EvaluationEvidence {
    /// The evaluation stage.
    pub stage: String,
    /// The kind of collection it ran on: `evaluation` (its held-out
    /// collections), `retention`, `transfer`, `negative-control`,
    /// `efficiency`, or `final` (the sealed final collection's signed
    /// examination).
    pub purpose: &'static str,
    /// How many tasks it ran.
    pub tasks: usize,
    /// Its paired decision (`improved`, `not_improved`, `inconclusive`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
    /// The baseline's pass rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_pass_rate: Option<f64>,
    /// The candidate's pass rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_pass_rate: Option<f64>,
    /// The candidate's pass rate minus the baseline's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub difference: Option<f64>,
    /// The interval of the mean per-task difference.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interval: Option<Interval>,
}

impl EvaluationEvidence {
    /// What a requirement reads of it.
    #[must_use]
    pub fn measured(&self) -> Measured {
        Measured {
            stage: self.stage.clone(),
            purpose: self.purpose,
            candidate_pass_rate: self.candidate_pass_rate,
            difference: self.difference,
        }
    }
}

/// A candidate evaluated on the capability, and what that shows.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CandidateEvidence {
    /// Its run.
    pub run: PathBuf,
    /// Its training stage.
    pub candidate: String,
    /// What its evaluations show.
    pub verdict: Status,
    /// Why, in words.
    pub why: String,
    /// When its newest evaluation finished (Unix seconds), when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
    /// Its evaluations on the capability.
    pub evaluations: Vec<EvaluationEvidence>,
    /// Each requirement of the capability, judged on those evaluations.
    pub requirements: Vec<RequirementEvidence>,
    /// Whether a baseline was measured under the configuration its
    /// evaluation ran the baseline arm under; none when that cannot be
    /// read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_configuration: Option<BaselineCheck>,
}

/// A model measured on the capability's evaluation collections by an
/// attempt stage.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BaselineEvidence {
    /// Its run.
    pub run: PathBuf,
    /// The attempt stage.
    pub stage: String,
    /// The models that made the attempts.
    pub models: Vec<String>,
    /// How many of the capability's tasks it attempted.
    pub tasks: usize,
    /// Its counted attempts.
    pub counted: usize,
    /// Of those, the passed.
    pub passed: usize,
    /// What it ran under.
    pub configuration: Configuration,
}

/// A candidate trained for the capability and not evaluated on it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrainingEvidence {
    /// Its run.
    pub run: PathBuf,
    /// Its training stage.
    pub candidate: String,
    /// When it finished (Unix seconds), when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
}

/// A release, and what its promoted candidate's evaluations on the
/// capability show.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReleaseEvidence {
    /// Its run.
    pub run: PathBuf,
    /// The release stage.
    pub release: String,
    /// The candidate it promoted; none when it promoted none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub promoted: Option<String>,
    /// What that candidate's evaluations on the capability show; none when
    /// nothing evaluated it there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict: Option<Status>,
    /// Why, in words.
    pub why: String,
    /// When the release stage finished (Unix seconds), when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
    /// Its candidate's evaluations on the capability.
    pub evaluations: Vec<EvaluationEvidence>,
}

/// Where a capability stands, with its evidence.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CapabilityStatus {
    /// The capability.
    pub capability: String,
    /// Where it stands.
    pub status: Status,
    /// Why, in words.
    pub reason: String,
    /// Every candidate evaluated on it, newest last.
    pub candidates: Vec<CandidateEvidence>,
    /// Every baseline measurement on its evaluation collections.
    pub baselines: Vec<BaselineEvidence>,
    /// Every candidate trained for it and not evaluated on it.
    pub in_development: Vec<TrainingEvidence>,
    /// Every release it is compared across, oldest first.
    pub releases: Vec<ReleaseEvidence>,
    /// Every run that could not be read, with why.
    pub unread: Vec<String>,
    /// The seed of the evaluations' bootstrap intervals.
    pub seed: u64,
}

/// The task ids of the collection files `files` of `project`.
fn ids_of(project: &Path, files: &[String]) -> BTreeSet<String> {
    files
        .iter()
        .filter_map(|f| collection::task_sources(project, f).ok())
        .flatten()
        .map(|s| s.id)
        .collect()
}

/// Where `capability` (of `project`) stands, read from `runs` (the
/// project's run directories; its `experiments` alone when it names them),
/// as a reader on `host` reads them; `seed` is the seed of the evaluations'
/// bootstrap intervals.
#[must_use]
pub fn status(
    project: &Path,
    capability: &Capability,
    runs: &[PathBuf],
    host: &str,
    seed: u64,
) -> CapabilityStatus {
    let file = &capability.file;
    let evaluation_ids = ids_of(project, &file.evaluations);
    let retention_ids = file
        .retention
        .as_ref()
        .map(|r| ids_of(project, &r.collections))
        .unwrap_or_default();
    // What an evaluation measured a candidate on, by the kind of the
    // collection holding every task it ran.
    let purposes: [(&'static str, BTreeSet<String>); 5] = [
        (ON_EVALUATION, evaluation_ids.clone()),
        (acceptance::ON_RETENTION, retention_ids),
        ("transfer", ids_of(project, &file.collections.transfer)),
        (
            "negative-control",
            ids_of(project, &file.collections.negative_control),
        ),
        ("efficiency", ids_of(project, &file.collections.efficiency)),
    ];
    // The final collection's examination is known by its plan.
    let final_plan = file
        .final_collection
        .as_ref()
        .and_then(|f| std::fs::read(project.join(&f.plan)).ok())
        .map(|bytes| splinter_core::digest::Digest::of(&bytes).to_string());
    let baseline_ids: BTreeSet<String> = evaluation_ids
        .iter()
        .cloned()
        .chain(ids_of(project, &file.collections.baseline))
        .collect();
    let task_ids = ids_of(project, &file.tasks);
    let mut runs: Vec<PathBuf> = if file.experiments.is_empty() {
        runs.to_vec()
    } else {
        file.experiments.iter().map(|r| project.join(r)).collect()
    };
    // The releases it names, by run and stage; their runs are read too.
    let named: BTreeSet<(PathBuf, String)> = file
        .releases
        .iter()
        .filter_map(|r| crate::capability::stage_reference(r))
        .map(|(run, stage)| (project.join(run), stage.to_owned()))
        .collect();
    for (run, _) in &named {
        if !runs.contains(run) {
            runs.push(run.clone());
        }
    }
    let mut releases = Vec::new();
    let mut candidates: BTreeMap<(PathBuf, String), CandidateEvidence> = BTreeMap::new();
    let mut baselines = Vec::new();
    let mut trainings = Vec::new();
    let mut unread = Vec::new();
    for run in &runs {
        let rows = match query::stages(run, host, None) {
            Ok(rows) => rows,
            Err(e) => {
                unread.push(format!("{}: {e}", run.display()));
                continue;
            }
        };
        let completed = |op: &'static str| {
            rows.iter()
                .filter(move |r| r.operation == op && r.state == "completed")
        };
        let finished: BTreeMap<&str, Option<u64>> = rows
            .iter()
            .map(|r| (r.key.as_str(), r.finished_at))
            .collect();
        let pins: BTreeMap<String, BTreeSet<String>> = completed(names::PIN)
            .filter_map(|r| {
                let view = crate::view::confined(run, &r.key).ok()?;
                let pinned = crate::view::tasks_of(&view).ok()?;
                Some((
                    r.key.clone(),
                    pinned.tasks.into_iter().map(|t| t.id).collect(),
                ))
            })
            .collect();
        let evaluations = match query::evaluations(run, seed) {
            Ok(evaluations) => evaluations,
            Err(e) => {
                unread.push(format!("{}: {e}", run.display()));
                Vec::new()
            }
        };
        for evaluation in &evaluations {
            let ids: BTreeSet<String> = evaluation
                .task_set
                .stage
                .as_ref()
                .and_then(|stage| pins.get(stage).cloned())
                .unwrap_or_else(|| evaluation.candidate_tasks.keys().cloned().collect());
            let examined = final_plan.is_some() && evaluation.plan == final_plan;
            let Some(purpose) = examined.then_some(ON_FINAL).or_else(|| {
                purposes
                    .iter()
                    .find(|(_, of)| !ids.is_empty() && ids.is_subset(of))
                    .map(|(purpose, _)| *purpose)
            }) else {
                continue;
            };
            let entry = candidates
                .entry((run.clone(), evaluation.candidate.clone()))
                .or_insert_with(|| CandidateEvidence {
                    run: run.clone(),
                    candidate: evaluation.candidate.clone(),
                    verdict: Status::BaselineMeasured,
                    why: String::new(),
                    finished_at: None,
                    evaluations: Vec::new(),
                    requirements: Vec::new(),
                    baseline_configuration: None,
                });
            let at = finished.get(evaluation.stage.as_str()).copied().flatten();
            entry.finished_at = entry.finished_at.max(at);
            entry
                .evaluations
                .push(evidence(evaluation, purpose, ids.len()));
        }
        for row in completed(names::ATTEMPTS) {
            if let Some(baseline) = baseline(run, &row.key, &baseline_ids) {
                baselines.push(baseline);
            }
        }
        for row in completed(names::PROMOTION) {
            let wanted = named.is_empty() || named.contains(&(run.clone(), row.key.clone()));
            if !wanted {
                continue;
            }
            match query::release(run, &row.key, host) {
                Ok(origin) => releases.push((origin, row.finished_at)),
                Err(e) => unread.push(format!("{}: {}: {e}", run.display(), row.key)),
            }
        }
        let trained_for_it = pins.values().any(|ids| !ids.is_disjoint(&task_ids));
        for row in completed(names::TRAIN).filter(|_| trained_for_it) {
            if !candidates.contains_key(&(run.clone(), row.key.clone())) {
                trainings.push(TrainingEvidence {
                    run: run.clone(),
                    candidate: row.key.clone(),
                    finished_at: row.finished_at,
                });
            }
        }
    }
    let mut candidates: Vec<CandidateEvidence> = candidates
        .into_values()
        .map(|mut c| {
            (c.verdict, c.why, c.requirements) = verdict(capability, &c.evaluations);
            c.baseline_configuration = baseline_check(&c, &baselines);
            c
        })
        .collect();
    candidates.sort_by_key(|c| c.finished_at);
    trainings.retain(|t| {
        !candidates
            .iter()
            .any(|c| c.run == t.run && c.candidate == t.candidate)
    });
    let (status, reason) = overall(&candidates, &trainings, &baselines);
    let mut releases: Vec<ReleaseEvidence> = releases
        .into_iter()
        .map(|(origin, finished_at)| compared(origin, finished_at, &candidates))
        .collect();
    releases.sort_by_key(|r| r.finished_at);
    CapabilityStatus {
        capability: capability.name.clone(),
        status,
        reason,
        candidates,
        baselines,
        in_development: trainings,
        releases,
        unread,
        seed,
    }
}

/// The release `origin` (finished at `finished_at`) as the evaluations of
/// the candidate it promoted, among `candidates`, show it.
fn compared(
    origin: query::ReleaseOrigin,
    finished_at: Option<u64>,
    candidates: &[CandidateEvidence],
) -> ReleaseEvidence {
    let evaluated = origin.promoted.as_ref().and_then(|promoted| {
        candidates
            .iter()
            .find(|c| c.run == origin.run && &c.candidate == promoted)
    });
    let (verdict, why, evaluations) = match (&origin.promoted, evaluated) {
        (None, _) => (None, "it promoted no candidate".to_owned(), Vec::new()),
        (Some(promoted), None) => (
            None,
            format!(
                "{promoted}, which it promoted, was not evaluated on the capability's collections"
            ),
            Vec::new(),
        ),
        (Some(_), Some(c)) => (Some(c.verdict), c.why.clone(), c.evaluations.clone()),
    };
    ReleaseEvidence {
        run: origin.run,
        release: origin.release,
        promoted: origin.promoted,
        verdict,
        why,
        finished_at,
        evaluations,
    }
}

fn evidence(evaluation: &Evaluation, purpose: &'static str, tasks: usize) -> EvaluationEvidence {
    EvaluationEvidence {
        stage: evaluation.stage.clone(),
        purpose,
        tasks,
        decision: evaluation.decision.clone(),
        baseline_pass_rate: evaluation.baseline.pass_rate.as_ref().map(|s| s.value),
        candidate_pass_rate: evaluation.candidate_arm.pass_rate.as_ref().map(|s| s.value),
        difference: evaluation.difference,
        interval: evaluation.interval,
    }
}

/// What the attempt stage `stage` of `run` measured on the tasks `ids`;
/// none when it attempted none of them.
fn baseline(run: &Path, stage: &str, ids: &BTreeSet<String>) -> Option<BaselineEvidence> {
    let view = crate::view::confined(run, stage).ok()?;
    let mut tasks = BTreeSet::new();
    let mut models = BTreeSet::new();
    let mut configuration = Configuration::default();
    let (mut counted, mut passed) = (0, 0);
    for trial in crate::view::read_trials(&view).ok()?.flatten() {
        if !ids.contains(&trial.task) || !trial.grade.counted {
            continue;
        }
        tasks.insert(trial.task.clone());
        models.extend(trial.model.clone());
        configuration.add(&trial);
        counted += 1;
        passed += usize::from(trial.grade.passed == Some(true));
    }
    (counted > 0).then(|| BaselineEvidence {
        run: run.to_path_buf(),
        stage: stage.to_owned(),
        models: models.into_iter().collect(),
        tasks: tasks.len(),
        counted,
        passed,
        configuration,
    })
}

/// How the candidate `c`'s first evaluation on its evaluation collections
/// ran its baseline arm, against the capability's baseline measurements;
/// none when it has no such evaluation, or its arm cannot be read.
fn baseline_check(c: &CandidateEvidence, baselines: &[BaselineEvidence]) -> Option<BaselineCheck> {
    let evaluation = c.evaluations.iter().find(|e| e.purpose == ON_EVALUATION)?;
    let evaluated = configuration::of_baseline_arm(&c.run, &evaluation.stage)?;
    let measured: Vec<(String, &Configuration)> = baselines
        .iter()
        .map(|b| (format!("{}#{}", b.run.display(), b.stage), &b.configuration))
        .collect();
    Some(configuration::compare(
        &evaluation.stage,
        &evaluated,
        &measured,
    ))
}

/// What a candidate's evaluations on the capability show, and each of its
/// requirements judged.
fn verdict(
    capability: &Capability,
    evaluations: &[EvaluationEvidence],
) -> (Status, String, Vec<RequirementEvidence>) {
    let measured: Vec<Measured> = evaluations
        .iter()
        .map(EvaluationEvidence::measured)
        .collect();
    let requirements = acceptance::judge(&capability.file, &measured);
    let below_zero = |e: &EvaluationEvidence| e.interval.as_ref().is_some_and(|i| i.high < 0.0);
    if let Some(e) = evaluations.iter().find(|e| below_zero(e)) {
        let why = format!(
            "{}: the per-task difference lies wholly below zero",
            e.stage
        );
        return (Status::RegressionFound, why, requirements);
    }
    let failed = |prefix: &str| {
        requirements
            .iter()
            .find(|r| r.requirement.starts_with(prefix) && r.state == RequirementState::Failed)
    };
    if let Some(lost) = failed("retention.") {
        let why = lost.why.clone();
        return (Status::RegressionFound, why, requirements);
    }
    let improved = evaluations
        .iter()
        .find(|e| e.purpose == ON_EVALUATION && e.decision.as_deref() == Some("improved"));
    let Some(improved) = improved else {
        let why = "evaluated on its collections, and not improved".to_owned();
        return (Status::BaselineMeasured, why, requirements);
    };
    let short = requirements
        .iter()
        .find(|r| r.requirement.starts_with("acceptance.") && !r.met());
    if let Some(short) = short {
        let why = format!(
            "{} improved, below the acceptance criteria: {} {}",
            improved.stage, short.requirement, short.why
        );
        return (Status::ImprovementMeasured, why, requirements);
    }
    let retention = requirements
        .iter()
        .find(|r| r.requirement.starts_with("retention."));
    if retention.is_some_and(|r| !r.met()) {
        let why = format!(
            "{} meets the acceptance criteria; retention is not measured",
            improved.stage
        );
        return (Status::ImprovementMeasured, why, requirements);
    }
    let why = format!(
        "{} improved and meets the acceptance criteria{}",
        improved.stage,
        if retention.is_some() {
            ", and retention holds"
        } else {
            ""
        }
    );
    (Status::AcceptanceCriteriaMet, why, requirements)
}

/// Where the capability stands from its newest candidate, a newer training
/// not yet evaluated, or its baselines.
fn overall(
    candidates: &[CandidateEvidence],
    trainings: &[TrainingEvidence],
    baselines: &[BaselineEvidence],
) -> (Status, String) {
    let newest_training = trainings.iter().max_by_key(|t| t.finished_at);
    match (candidates.last(), newest_training) {
        (Some(c), Some(t)) if t.finished_at > c.finished_at => (
            Status::InDevelopment,
            format!(
                "{} of {} is trained and not evaluated on its collections yet",
                t.candidate,
                t.run.display()
            ),
        ),
        (Some(c), _) => (
            c.verdict,
            format!(
                "newest candidate {} of {}: {}",
                c.candidate,
                c.run.display(),
                c.why
            ),
        ),
        (None, Some(t)) => (
            Status::InDevelopment,
            format!(
                "{} of {} is trained and not evaluated on its collections yet",
                t.candidate,
                t.run.display()
            ),
        ),
        (None, None) if !baselines.is_empty() => (
            Status::BaselineMeasured,
            format!(
                "{} attempt stage(s) measured a model on its evaluation collections",
                baselines.len()
            ),
        ),
        (None, None) => (
            Status::NotMeasured,
            "no run measured a model on its evaluation collections".into(),
        ),
    }
}
