// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment comparisons that refuse to put
// incomparable numbers side by side, for its clients. If your team needs
// expertise in sound evaluation of learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Two or more runs compared evaluation by evaluation.
//!
//! An evaluation is matched across runs by its stage id. Each run's side is
//! the evaluation as the observation reads it (both arms' Wilson intervals,
//! the sign test, the paired interval against its own baseline). Every pair
//! of runs is then held to what makes two evaluations' numbers comparable,
//! read from each evaluation's stage identity: the tasks it drew (their ids
//! and contents), its plan, its seed, the baseline model and connection, the
//! base the candidate was trained from, and its protocol (agent, arguments,
//! files, budget, comparisons, environment, sandbox, executor, temperature,
//! the worker that ran it). A pair that differs in any of them, or in which
//! one run has no such evaluation or no readable identity, is incomparable:
//! every difference is listed and no number is paired. A comparable pair is
//! paired per task: the candidates' pass rates and the paired bootstrap
//! interval of the mean per-task difference (right minus left) over the
//! tasks both candidates were measured on, as a probe pairs a probe with its
//! control. Nothing here computes a statistic the observation does not.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Serialize;
use serde_json::Value;
use splinter_core::digest::digest_of;
use splinter_eval::pilot::Share;
use splinter_model::stats::Interval;

use super::capability::{paired, Evaluation};
use super::records::RunRecords;
use super::{observe, ObserveError, Options};

/// What two evaluations must share for their numbers to be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Aspect {
    /// Whether the run has the evaluation at all.
    Evaluation,
    /// Whether the evaluation's stage identity could be read.
    Identity,
    /// The tasks it drew, by id and content digest (a protected plan's are
    /// the authority's and stand with the plan).
    TaskSet,
    /// The digest of its plan file.
    EvaluationPlan,
    /// The seed its plan states.
    Seed,
    /// The baseline model and the connection it is reached through.
    Baseline,
    /// The model the candidate was trained from.
    CandidateBase,
    /// The agent its arms ran.
    Agent,
    /// The agent's arguments.
    Arguments,
    /// The files the agent was given, with their digests.
    Files,
    /// The budget of an attempt.
    Budget,
    /// The comparisons the plan's level is divided among.
    Comparisons,
    /// The environment its arms ran in.
    Environment,
    /// The sandbox that environment provides.
    Sandbox,
    /// How its arms were carried out (on the worker, or in process).
    Executor,
    /// The sampling temperature of an in-process plan.
    Temperature,
    /// The worker (or in-process rollouts) that carried out its attempts.
    Worker,
}

/// One aspect in which two evaluations differ, with each side's value.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Difference {
    /// The aspect.
    pub aspect: Aspect,
    /// The left run's value (`null` where it has none).
    pub left: Value,
    /// The right run's value.
    pub right: Value,
}

/// One run's side of an evaluation.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Side {
    /// The run directory.
    pub run: PathBuf,
    /// The evaluation as the observation reads it; absent when the run has
    /// none of that id (or none a release reads).
    pub evaluation: Option<Evaluation>,
}

/// The candidates of a comparable pair, paired per task.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PairedCandidates {
    /// The left candidate's pass rate with its Wilson interval.
    pub left: Option<Share>,
    /// The right candidate's.
    pub right: Option<Share>,
    /// The paired bootstrap interval of the mean per-task difference in pass
    /// rate, right minus left; absent with fewer than two shared tasks.
    pub interval: Option<Interval>,
    /// The tasks both candidates were measured on.
    pub tasks: usize,
}

/// Two runs' sides of one evaluation, held to each other.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Pair {
    /// The left run, an index into the comparison's runs.
    pub left: usize,
    /// The right run.
    pub right: usize,
    /// Whether nothing makes their numbers incomparable.
    pub comparable: bool,
    /// Every aspect in which they differ; empty exactly when comparable.
    pub differences: Vec<Difference>,
    /// The candidates paired per task; only for a comparable pair.
    pub paired: Option<PairedCandidates>,
}

/// One evaluation across the runs.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EvaluationComparison {
    /// The evaluation stage.
    pub stage: String,
    /// Each run's side, in the order the runs were given.
    pub sides: Vec<Side>,
    /// Every pair of runs, left before right.
    pub pairs: Vec<Pair>,
}

/// Runs compared evaluation by evaluation.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunComparison {
    /// The seed of every interval.
    pub seed: u64,
    /// The runs, in the order given.
    pub runs: Vec<PathBuf>,
    /// Every evaluation any of them has, in the order first met.
    pub evaluations: Vec<EvaluationComparison>,
}

/// Why runs could not be compared.
#[derive(Debug, thiserror::Error)]
pub enum CompareError {
    /// Fewer than two runs were given.
    #[error("a comparison needs two runs or more, not {0}")]
    TooFew(usize),
    /// A run could not be observed.
    #[error(transparent)]
    Observe(#[from] ObserveError),
}

/// The aspects of the evaluation `stage` of a run, from its stage identity
/// (and its candidate's training stage's); `None` when it cannot be read.
fn aspects(records: &RunRecords, evaluation: &Evaluation) -> Option<BTreeMap<Aspect, Value>> {
    let identity: Value = records.product(&evaluation.stage)?.json("stage.json")?;
    let parameters = &identity["parameters"];
    let development = &parameters["development"];
    let candidate_base = records
        .product(&evaluation.candidate)
        .and_then(|p| p.json::<Value>("stage.json"))
        .map(|s| s["parameters"]["base"].clone())
        .unwrap_or(Value::Null);
    let worker = identity["implementation"]
        .as_str()
        .and_then(|i| i.split_once("; "))
        .map_or(Value::Null, |(_, worker)| Value::from(worker));
    let tasks = match &development["tasks"] {
        Value::Null => Value::Null,
        tasks => Value::from(digest_of(tasks).to_string()),
    };
    Some(BTreeMap::from([
        (Aspect::TaskSet, tasks),
        (Aspect::EvaluationPlan, parameters["plan"].clone()),
        (Aspect::Seed, identity["seed"].clone()),
        (Aspect::Baseline, parameters["baseline"].clone()),
        (Aspect::CandidateBase, candidate_base),
        (Aspect::Agent, parameters["agent"].clone()),
        (Aspect::Arguments, parameters["args"].clone()),
        (Aspect::Files, parameters["files"].clone()),
        (Aspect::Budget, parameters["budget"].clone()),
        (Aspect::Comparisons, parameters["comparisons"].clone()),
        (Aspect::Environment, development["environment"].clone()),
        (Aspect::Sandbox, development["sandbox"].clone()),
        (Aspect::Executor, parameters["executor"].clone()),
        (Aspect::Temperature, parameters["temperature"].clone()),
        (Aspect::Worker, worker),
    ]))
}

/// One run's side of an evaluation, with the aspects it was measured under.
struct Measured {
    evaluation: Option<Evaluation>,
    aspects: Option<BTreeMap<Aspect, Value>>,
}

fn pair(left: usize, right: usize, a: &Measured, b: &Measured, seed: u64) -> Pair {
    let presence = |m: &Measured| Value::from(m.evaluation.is_some());
    let readable = |m: &Measured| Value::from(m.aspects.is_some());
    let mut differences = Vec::new();
    if a.evaluation.is_none() || b.evaluation.is_none() {
        differences.push(Difference {
            aspect: Aspect::Evaluation,
            left: presence(a),
            right: presence(b),
        });
    } else {
        match (&a.aspects, &b.aspects) {
            (Some(x), Some(y)) => {
                for (aspect, value) in x {
                    let other = y.get(aspect).unwrap_or(&Value::Null);
                    if value != other {
                        differences.push(Difference {
                            aspect: *aspect,
                            left: value.clone(),
                            right: other.clone(),
                        });
                    }
                }
            }
            _ => differences.push(Difference {
                aspect: Aspect::Identity,
                left: readable(a),
                right: readable(b),
            }),
        }
    }
    let comparable = differences.is_empty();
    let paired = match (&a.evaluation, &b.evaluation) {
        (Some(x), Some(y)) if comparable => {
            let (interval, tasks) = paired(&x.candidate_tasks, &y.candidate_tasks, seed);
            Some(PairedCandidates {
                left: x.candidate_arm.pass_rate,
                right: y.candidate_arm.pass_rate,
                interval,
                tasks,
            })
        }
        _ => None,
    };
    Pair {
        left,
        right,
        comparable,
        differences,
        paired,
    }
}

/// The runs `runs` compared evaluation by evaluation, every interval
/// bootstrapped from `seed`. A protected evaluation's side is its signed
/// aggregate, as the observation reads it.
///
/// # Errors
/// Fewer than two runs, or a run that cannot be observed.
pub fn runs(runs: &[PathBuf], seed: u64) -> Result<RunComparison, CompareError> {
    if runs.len() < 2 {
        return Err(CompareError::TooFew(runs.len()));
    }
    let options = Options {
        seed,
        utilisation: None,
    };
    let mut observed = Vec::new();
    let mut stages: Vec<String> = Vec::new();
    for run in runs {
        let records = RunRecords::open(run)?;
        let mut evaluations: Vec<Evaluation> = Vec::new();
        for generation in observe(run, &options)?.generations {
            for evaluation in generation.evaluations {
                if !evaluations.iter().any(|e| e.stage == evaluation.stage) {
                    if !stages.contains(&evaluation.stage) {
                        stages.push(evaluation.stage.clone());
                    }
                    evaluations.push(evaluation);
                }
            }
        }
        observed.push((records, evaluations));
    }
    let evaluations = stages
        .into_iter()
        .map(|stage| {
            let measured: Vec<Measured> = observed
                .iter()
                .map(|(records, evaluations)| {
                    let evaluation = evaluations.iter().find(|e| e.stage == stage).cloned();
                    let aspects = evaluation.as_ref().and_then(|e| aspects(records, e));
                    Measured {
                        evaluation,
                        aspects,
                    }
                })
                .collect();
            let mut pairs = Vec::new();
            for left in 0..measured.len() {
                for right in left + 1..measured.len() {
                    pairs.push(pair(left, right, &measured[left], &measured[right], seed));
                }
            }
            EvaluationComparison {
                sides: runs
                    .iter()
                    .zip(measured)
                    .map(|(run, m)| Side {
                        run: run.clone(),
                        evaluation: m.evaluation,
                    })
                    .collect(),
                stage,
                pairs,
            }
        })
        .collect();
    Ok(RunComparison {
        seed,
        runs: runs.to_vec(),
        evaluations,
    })
}
