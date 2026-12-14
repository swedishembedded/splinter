// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations that cost the seconds a
// reply takes instead of a sandbox per attempt, for its clients. If your
// team needs expertise in fast, trustworthy evaluation of language models,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! An evaluation arm carried out in process: each attempt is one rollout of
//! the factory's own episodes against the served model (the in-process
//! rollouts online training uses), graded by the task's own check, instead
//! of one sandbox and one agent process on the execution worker.
//!
//! The arm is the worker arm's in everything downstream: a product of
//! `trials.jsonl` (one trial per slot), `attempts.jsonl` (every physical
//! attempt) and `selected-tasks.jsonl`, the same slots of the same tasks as
//! the other arm's, a failure of the infrastructure retried at most the
//! arm's `retries` more times and then kept as what it was, never as a
//! failed answer. Its operation is its own, so a product made in process
//! is never taken for one the worker made.

use std::collections::BTreeMap;

use splinter_core::digest::{digest_of, Digest};
use splinter_core::factory::execution::{ModelBinding, SlotKey};
use splinter_core::factory::group::{GroupKey, RolloutOutcome};
use splinter_core::factory::product::{AgentIdentity, TrialResult, TrialUsage, TRIAL_SCHEMA};
use splinter_core::factory::trial::{Cause, Grade, TrialStatus, FULL_CREDIT};
use splinter_store::factory::products::Staging;

use serde_json::json;

use crate::online::rollout::Sessions;
use crate::online::seams::{OnlineRollouts, RolloutRequest, RolloutsRequest};
use crate::online::window::drive;
use crate::run::models::serve;
use crate::run::rollout::{Arm, AttemptEntry, ATTEMPTS_FILE, SELECTED_FILE};
use crate::run::rollout_report::report;
use crate::run::{io, stage_error, write_lines, Factory, RunError};
use crate::view::{trials_of, TRIALS_FILE};

/// The operation of an arm carried out in process.
pub(super) const ANSWER_ARM: &str = "attempt.answer@1";

/// What an in-process arm is asked with.
pub(super) struct Answers<'a> {
    /// Runs the rollouts.
    pub rollouts: &'a dyn OnlineRollouts,
    /// The sampling temperature; 0 is greedy decoding.
    pub temperature: f32,
    /// The most tokens one reply may have (the plan's `max_output_tokens`); `None` caps none.
    pub max_output_tokens: Option<u32>,
}

/// Commit one arm run in process and return its trials and product digest.
pub(super) fn arm_trials(
    factory: &Factory<'_>,
    key: &str,
    arm: &Arm<'_>,
    inputs: Vec<(String, Digest)>,
    answers: &Answers<'_>,
) -> Result<(Vec<TrialResult>, Digest), RunError> {
    let tasks: Vec<_> = arm.tasks.iter().map(|t| json!([t.id, t.digest])).collect();
    let identity = factory.identity_of(
        ANSWER_ARM,
        &arm.key,
        json!({
            "model": arm.model, "temperature": answers.temperature, "tasks": tasks,
            "attempts": arm.pass.attempts, "retries": arm.pass.retries,
        }),
        inputs,
        &answers.rollouts.identity(),
        Some(arm.pass.seed),
    );
    let stage = identity.digest();
    let produce = |f: &Factory<'_>, staging: &Staging| run_arm(f, arm, answers, &stage, staging);
    let (manifest, _) = factory.commit(key, ANSWER_ARM, &identity, &produce)?;
    Ok((trials_of(&factory.view(key))?, manifest.digest()))
}

/// One slot of the arm: attempt `slot` of the task at `task` in the arm's
/// list.
struct Slot {
    task: usize,
    slot: u32,
}

/// How a slot's attempts have gone.
#[derive(Default)]
struct Progress {
    /// Attempts made.
    attempts: u32,
    /// Why the last attempt failed in the infrastructure, until one is graded.
    failure: Option<String>,
    /// What the attempt that finished the slot came to.
    outcome: Option<RolloutOutcome>,
}

/// The ids the rollouts name each of the arm's tasks by: one request per
/// task folder, whose single task is the one asked for.
fn executor_ids(
    arm: &Arm<'_>,
    answers: &Answers<'_>,
    base: &RolloutsRequest<'_>,
) -> Result<Vec<String>, RunError> {
    arm.tasks
        .iter()
        .map(|task| {
            let dir = arm.task_root.join(&task.id);
            let mut found = Vec::new();
            answers
                .rollouts
                .run(
                    &RolloutsRequest {
                        tasks: &dir,
                        ..base.clone()
                    },
                    &mut |_, ids| found = ids.to_vec(),
                )
                .map_err(|e| stage_error(&arm.key, format!("{}: {e}", task.id)))?;
            match found.as_slice() {
                [id] => Ok(id.clone()),
                other => Err(stage_error(
                    &arm.key,
                    format!(
                        "{} is {} tasks to the rollouts, not one",
                        task.id,
                        other.len()
                    ),
                )),
            }
        })
        .collect()
}

fn run_arm(
    factory: &Factory<'_>,
    arm: &Arm<'_>,
    answers: &Answers<'_>,
    stage: &Digest,
    staging: &Staging,
) -> Result<(), RunError> {
    let binding = arm
        .model
        .as_ref()
        .ok_or_else(|| stage_error(&arm.key, "an arm run in process asks a model"))?;
    // A champion is asked as the trainer serves it.
    let model = &serve(factory, &arm.key, binding, arm.champion.as_ref())?;
    let work = factory.work(&arm.key);
    std::fs::create_dir_all(&work).map_err(io(&work))?;
    let request = RolloutsRequest {
        tasks: &arm.task_root,
        policy: &model.model,
        temperature: answers.temperature,
        top_logprobs: None,
        max_output_tokens: answers.max_output_tokens.map(u64::from),
        seed: arm.pass.seed,
        scratch: &work,
        sessions: Sessions::PerCall,
        grade_only: true,
    };
    let ids = executor_ids(arm, answers, &request)?;
    let slots: Vec<Slot> = (0..arm.tasks.len())
        .flat_map(|task| (0..arm.pass.attempts).map(move |slot| Slot { task, slot }))
        .collect();
    let mut progress: Vec<Progress> = slots.iter().map(|_| Progress::default()).collect();
    // The groups are named by the arm's identity: an arm run again after an
    // interruption asks for the episodes it already ran, and is given them.
    let namespace = format!("ans-{}", &stage.hex()[..12]);
    let mut entries = Vec::new();
    let mut failed = None;
    // A slot whose attempt failed in the infrastructure is attempted again,
    // as another rollout of its group, until its retries are spent.
    for round in 0..=arm.pass.retries {
        let open: Vec<usize> = (0..slots.len())
            .filter(|&i| progress[i].outcome.is_none())
            .collect();
        if open.is_empty() {
            break;
        }
        factory.cancelled()?;
        let mut ran = BTreeMap::new();
        let driven = answers.rollouts.run(&request, &mut |executor, _| {
            let requests = open.iter().filter_map(|&i| {
                Some(RolloutRequest {
                    group: GroupKey::numbered(&namespace, u64::try_from(i).ok()?).ok()?,
                    task: ids[slots[i].task].clone(),
                    index: round,
                    policy: None,
                })
            });
            let stopped = || factory.cancelled().is_err();
            let result = drive(
                executor,
                requests,
                usize::try_from(arm.pass.concurrency).unwrap_or(1),
                &stopped,
                &mut |end| {
                    let at = end
                        .group
                        .as_str()
                        .rsplit(':')
                        .next()
                        .and_then(|seq| seq.parse::<usize>().ok());
                    if let Some(at) = at {
                        ran.insert(at, end.result);
                    }
                },
            );
            failed = result.err();
        });
        factory.cancelled()?;
        driven.map_err(|e| stage_error(&arm.key, e))?;
        if let Some(why) = failed.take() {
            return Err(stage_error(&arm.key, why));
        }
        for (i, result) in ran {
            let mine = &mut progress[i];
            mine.attempts += 1;
            match result {
                Ok(done) => {
                    mine.failure = None;
                    mine.outcome = Some(done.outcome);
                }
                Err(why) => mine.failure = Some(why),
            }
        }
        for &i in &open {
            let mine = &progress[i];
            // The slot's last attempt, graded or not, finishes it once its
            // retries are spent; every attempt is kept.
            let finished = mine.outcome.is_some() || round == arm.pass.retries;
            entries.push(AttemptEntry {
                batch: u64::from(round),
                finished_slot: finished,
                trial: trial(arm, answers, model, &slots[i], mine),
            });
        }
    }
    write_product(arm, staging, &entries)
}

/// The trial of `slot` as `progress` leaves it.
fn trial(
    arm: &Arm<'_>,
    answers: &Answers<'_>,
    model: &ModelBinding,
    slot: &Slot,
    progress: &Progress,
) -> TrialResult {
    let task = arm.tasks[slot.task];
    TrialResult {
        schema: TRIAL_SCHEMA.into(),
        slot: SlotKey::new(&arm.name, &task.id, slot.slot),
        attempt: progress.attempts.saturating_sub(1),
        task: task.id.clone(),
        task_digest: task.digest.clone(),
        agent: AgentIdentity {
            name: arm.pass.agent.clone(),
            version: None,
            invocation: digest_of(&(answers.rollouts.identity(), answers.temperature.to_bits())),
        },
        model: Some(model.reference()),
        grade: grade(progress),
        trace: None,
        native_dir: String::new(),
        native: Vec::new(),
        started_at: None,
        finished_at: None,
        usage: TrialUsage {
            completion_tokens: progress
                .outcome
                .as_ref()
                .map(|o| o.tokens)
                .filter(|tokens| *tokens > 0),
            ..TrialUsage::default()
        },
        guided: false,
        sandbox: None,
        live: None,
        imported: None,
    }
}

/// How a slot ended: graded by the task's check, ended by a limit (a failure
/// with its cause), left ungraded by it, or never run to an end by the
/// infrastructure, which is not the model's failure.
fn grade(progress: &Progress) -> Grade {
    let mut grade = Grade {
        status: TrialStatus::Graded,
        cause: None,
        counted: false,
        score: None,
        passed: None,
        metrics: BTreeMap::new(),
        vetoes: Vec::new(),
    };
    let Some(outcome) = &progress.outcome else {
        grade.status = TrialStatus::EnvironmentError;
        grade.cause = Some(Cause {
            code: "rollout_failed".into(),
            message: progress
                .failure
                .clone()
                .unwrap_or_else(|| "the rollout never ran".into()),
            policy: None,
        });
        return grade;
    };
    match outcome.reward {
        Some(reward) => {
            grade.counted = true;
            grade.score = Some(reward);
            grade.passed = Some(reward >= FULL_CREDIT);
            grade.cause = outcome.truncation.map(|t| Cause {
                code: t.as_str().into(),
                message: "a limit ended the rollout: scored as a failure".into(),
                policy: None,
            });
        }
        None => {
            // The task's own rules gave it no grade: left out of the rates.
            grade.status = TrialStatus::Timeout;
            grade.cause = Some(Cause {
                code: "ungraded".into(),
                message: "the check gave the attempt no grade".into(),
                policy: None,
            });
        }
    }
    grade
}

fn write_product(
    arm: &Arm<'_>,
    staging: &Staging,
    entries: &[AttemptEntry],
) -> Result<(), RunError> {
    let mut trials: Vec<TrialResult> = entries
        .iter()
        .filter(|e| e.finished_slot)
        .map(|e| e.trial.clone())
        .collect();
    trials.sort_by(|a, b| a.slot.cmp(&b.slot));
    write_lines(&staging.path().join(TRIALS_FILE), &trials)?;
    write_lines(&staging.path().join(ATTEMPTS_FILE), entries)?;
    let selected: Vec<serde_json::Value> = arm
        .tasks
        .iter()
        .map(|t| json!({ "id": t.id, "digest": t.digest }))
        .collect();
    write_lines(&staging.path().join(SELECTED_FILE), &selected)?;
    let path = staging.path().join("report.md");
    std::fs::write(&path, report(&arm.name, &trials, entries)).map_err(io(&path))
}
