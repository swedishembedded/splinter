// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pre-registered model evaluations whose
// decision rule is fixed before a candidate is seen, for its clients. If
// your team needs expertise in trustworthy model evaluation, you can procure
// our services by sending an email to info@swedishembedded.com.

//! An evaluation stage: one candidate against the baseline, under the plan.
//!
//! **Development plans.** The plan's tasks are pinned once (`eval/_tasks`).
//! The baseline arm (the base model) and the candidate arm (the base with
//! the candidate served by the trainer) run the same agent, arguments,
//! environment, tasks, attempts and seeds, so their trials pair slot by
//! slot. Each arm is a product of its own under `eval/_arms/`; the baseline's
//! is shared by every
//! candidate: it is run once per plan and tasks. The decision is the exact one-sided
//! paired sign test over the slots both arms counted, at the plan's alpha
//! divided among the comparisons it makes (the plan's `comparisons`, or the
//! recipe's candidates): `improved` below it with the pass-rate difference at
//! least `min_difference`, `not_improved` when the candidate did not do
//! better, `inconclusive` otherwise.
//!
//! **In-process plans** (`executor: in-process`) run the arms' attempts as
//! rollouts of the factory's own episodes against the served models (the
//! baseline's base model, the candidate as the trainer serves it), at the
//! stage's sampling (greedy unless it says otherwise): the same arms, slots,
//! decision and products, for tasks answered in one reply, without a
//! sandbox or an agent process per attempt.
//!
//! **Protected plans** name an evaluation authority instead of tasks: the
//! authority runs the sealed tasks and signs the verdict; this stage hands
//! it the candidate and keeps what it answers, checking its signature with
//! the plan's public key.
//!
//! Re-evaluating a committed candidate under an unchanged plan reuses the
//! product: sealed tasks are not consumed again.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde_json::json;
use splinter_core::digest::{digest_of, Digest};
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{ArmResult, Decision, EvalResult, TrialResult, EVAL_SCHEMA};
use splinter_core::factory::task::TaskRef;
use splinter_core::factory::trial::RunBudget;
use splinter_eval::promotion::{verify, Outcome, Pair, PublicKey, Role};
use splinter_model::stats::one_sided_p;
use splinter_store::factory::products::Staging;

use super::pass::{RolloutPass, TaskSelector};
use super::rollout::{run_arm, sandbox_of, Arm};
use super::training::{candidate_of, served_from};
use super::{io, read_json, stage_error, write_json, Factory, RunError};
use crate::eval_plan::{EvalPlan, Executor};
use crate::ops::{names, EvaluationParams, TrainParams};
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::tree::link_tree;
use crate::view::trials_of;

mod in_process;
pub(crate) mod plan;
pub(super) mod report;
mod reruns;

/// The operation of an evaluation's pinned tasks.
const EVAL_TASKS: &str = "tasks.pin@1";
/// The operation of an evaluation's arms.
mod protected;

pub(crate) const EVAL_ARM: &str = "attempt.collect@1";

/// The evaluation result in an eval product.
pub const RESULT_FILE: &str = "result.json";

/// An `evaluation` stage with its baseline resolved and its candidate named.
pub(crate) struct Evaluation {
    /// The evaluation plan's path.
    plan: String,
    agent: String,
    args: Vec<String>,
    files: Vec<String>,
    /// The agent configuration made of its typed settings, as an attempt pass's.
    made_config: Option<super::pass::MadeConfig>,
    system_prompt: Option<String>,
    budget: Option<RunBudget>,
    baseline: ModelRef,
    comparisons: Option<u32>,
    /// The temperature the stage's sampling asks, when it asks one: what an
    /// in-process arm samples at (greedy otherwise).
    temperature: Option<f64>,
    /// The `model.train` stage whose candidate it evaluates.
    pub(crate) candidate: String,
    /// The `tasks.pin` stage its tasks are from, when the plan names no
    /// collection of its own.
    tasks_from: Option<String>,
}

fn section<'r>(
    factory: &'r Factory<'_>,
    stage: &PlannedStage,
) -> Result<(Evaluation, &'r EvalPlan), RunError> {
    let params: EvaluationParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let baseline = factory
        .resolved
        .model(&params.baseline)
        .cloned()
        .ok_or_else(|| {
            stage_error(
                &stage.key,
                format!("model role {} is not bound", params.baseline),
            )
        })?;
    let (plan, _) = factory
        .resolved
        .eval_plans
        .get(&params.plan)
        .ok_or_else(|| stage_error(&stage.key, format!("{} is not resolved", params.plan)))?;
    let candidate = stage
        .source("candidate")
        .ok_or_else(|| stage_error(&stage.key, "evaluates no candidate"))?
        .to_owned();
    let super::pass::AgentSetup {
        args,
        files,
        made_config,
    } = super::pass::configured(
        factory,
        &stage.key,
        super::pass::AgentRequest {
            agent: &params.agent,
            args: params.args,
            files: params.files,
            thinking: params.thinking,
            model: Some(&baseline),
            budget: params.budget.as_ref(),
        },
    )?;
    Ok((
        Evaluation {
            plan: params.plan,
            args: crate::sampling::args(&params.agent, args, params.sampling.as_ref())
                .map_err(|e| stage_error(&stage.key, e))?,
            agent: params.agent,
            files,
            made_config,
            system_prompt: params.system_prompt,
            budget: params.budget,
            baseline,
            comparisons: params.comparisons,
            temperature: params.sampling.as_ref().and_then(|s| s.temperature),
            candidate,
            tasks_from: stage.source("tasks").map(str::to_owned),
        },
        plan,
    ))
}

/// The comparisons the plan's level is divided among: the plan's own
/// setting, else the stage's, else one.
fn comparisons(section: &Evaluation, plan: &EvalPlan) -> u32 {
    plan.decision
        .comparisons
        .or(section.comparisons)
        .unwrap_or(1)
        .max(1)
}

fn plan_digest(factory: &Factory<'_>, section: &Evaluation) -> Result<Digest, RunError> {
    factory
        .resolved
        .lock
        .files
        .get(&section.plan)
        .cloned()
        .ok_or_else(|| {
            stage_error(
                "eval",
                format!("{} is not pinned in the lock", section.plan),
            )
        })
}

/// The files the arms' agents are given, with their digests.
fn pinned_files(
    factory: &Factory<'_>,
    section: &Evaluation,
) -> Result<Vec<(String, Digest)>, RunError> {
    section
        .files
        .iter()
        .chain(section.system_prompt.iter())
        .map(|file| {
            factory
                .resolved
                .lock
                .files
                .get(file)
                .map(|digest| (file.clone(), digest.clone()))
                .ok_or_else(|| stage_error("eval", format!("{file} is not pinned in the lock")))
        })
        .collect()
}

fn tasks<'r>(
    factory: &'r Factory<'_>,
    section: &Evaluation,
    plan: &EvalPlan,
) -> Result<Vec<&'r TaskRef>, RunError> {
    Ok(collection(factory, section)?.split(plan.split.as_deref()))
}

/// The collection a development evaluation draws its tasks from: the
/// pinned tasks it is given, else its plan's own collection.
fn collection<'r>(
    factory: &'r Factory<'_>,
    section: &Evaluation,
) -> Result<&'r crate::collection::LoadedCollection, RunError> {
    match &section.tasks_from {
        Some(pin) => factory
            .collection(pin)
            .ok_or_else(|| stage_error(pin, "pins no tasks")),
        None => factory
            .resolved
            .eval_plans
            .get(&section.plan)
            .and_then(|(_, loaded)| loaded.as_ref())
            .ok_or_else(|| stage_error("eval", "a development plan names a collection")),
    }
}

/// The settings every arm of the evaluation runs under.
fn arm_pass(section: &Evaluation, plan: &EvalPlan, name: &str) -> RolloutPass {
    RolloutPass {
        name: name.to_owned(),
        agent: section.agent.clone(),
        args: section.args.clone(),
        files: section.files.clone(),
        model: None,
        system_prompt: section.system_prompt.clone(),
        environment_variables: BTreeMap::new(),
        // An in-process plan names none: its arms run in no sandbox.
        environment: plan.environment.clone().unwrap_or_default(),
        tasks: TaskSelector::default(),
        attempts: plan.attempts,
        concurrency: plan.concurrency,
        budget: section.budget,
        timeout_policy: splinter_core::factory::trial::TimeoutPolicy::Graded,
        retries: 2,
        seed: plan.seed,
        interactive: false,
        // A measurement is never steered: nobody corrects an evaluated attempt.
        live: false,
        hint: None,
        harness: None,
        made_harness: None,
        made_config: section.made_config.clone(),
    }
}

/// Refuses, before the run spends anything, an evaluation whose plan runs in
/// process when the run has no in-process rollouts to run it with.
pub(crate) fn check_services(
    resolved: &crate::resolve::Resolved,
    services: &super::Services<'_>,
) -> Result<(), RunError> {
    for stage in resolved.plan.of_operation(names::EVALUATION) {
        let params: EvaluationParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
        let in_process = resolved
            .eval_plans
            .get(&params.plan)
            .is_some_and(|(plan, _)| plan.executor == Executor::InProcess);
        if in_process && services.online.is_none() {
            return Err(stage_error(
                &stage.key,
                "its plan runs in process, and this run has no in-process rollouts",
            ));
        }
    }
    Ok(())
}

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(plan::check),
    describe: Some(plan::describe),
    identity,
    produce,
    records_revisions: true,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let (section, plan) = section(factory, stage)?;
    let training = section.candidate.clone();
    let inputs = vec![(training.clone(), factory.product(&training)?.1.digest())];
    let comparisons = comparisons(&section, plan);
    // A development plan's arms run its tasks in its environment: their
    // contents are what the stage is computed from, as much as the plan's
    // file is, so a changed task, verifier or environment computes the
    // evaluation again. A protected plan's are the authority's.
    let development = if plan.protected() {
        serde_json::Value::Null
    } else {
        let tasks: Vec<_> = tasks(factory, &section, plan)?
            .iter()
            .map(|t| json!([t.id, t.digest]))
            .collect();
        match plan.environment.as_deref() {
            Some(environment) => {
                let (sandbox, environment) = sandbox_of(factory, &stage.key, environment)?;
                json!({ "tasks": tasks, "environment": environment, "sandbox": sandbox })
            }
            None if plan.executor == Executor::InProcess => json!({ "tasks": tasks }),
            None => {
                return Err(stage_error(
                    &stage.key,
                    "a development plan names its environment",
                ))
            }
        }
    };
    let mut parameters = json!({
        "plan": plan_digest(factory, &section)?, "agent": section.agent, "args": section.args,
        "files": pinned_files(factory, &section)?, "budget": section.budget,
        "baseline": super::models::binding_of(factory, &stage.key, &section.baseline)?.0, "comparisons": comparisons,
        "development": development,
    });
    // Only an in-process evaluation names them: the identity of one run on the
    // worker is what it was before the executor was a choice.
    if plan.executor == Executor::InProcess {
        parameters["executor"] = json!(plan.executor.name());
        parameters["temperature"] = json!(section.temperature);
    }
    let backend = if plan.protected() {
        String::new()
    } else {
        match runner(factory, &stage.key, plan, section.temperature)? {
            Runner::Worker => factory.services.backend.identity(),
            Runner::InProcess(answers) => answers.rollouts.identity(),
        }
    };
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &stage.key,
        parameters,
        inputs,
        &backend,
        Some(plan.seed),
    ))
}

/// Commit the plan's pinned tasks and return their view.
fn pinned_tasks(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    section: &Evaluation,
    plan: &EvalPlan,
) -> Result<std::path::PathBuf, RunError> {
    let loaded = collection(factory, section)?;
    let selected = tasks(factory, section, plan)?;
    let identity = factory.identity_of(
        EVAL_TASKS,
        "eval",
        json!({ "plan": plan_digest(factory, section)?, "tasks": selected.iter().map(|t| json!([t.id, t.digest])).collect::<Vec<_>>() }),
        Vec::new(),
        "",
        None,
    );
    let produce = |_: &Factory<'_>, staging: &Staging| -> Result<(), RunError> {
        for task in &selected {
            link_tree(&loaded.dir(&task.id), &staging.path().join(&task.id))?;
        }
        write_json(&staging.path().join("tasks.json"), &selected)
    };
    let key = format!("{}/_tasks", stage.key);
    factory.commit(&key, EVAL_TASKS, &identity, &produce)?;
    Ok(factory.view(&key))
}

/// How an evaluation's arms are carried out, as its plan says.
enum Runner<'a> {
    /// On the execution worker.
    Worker,
    /// In this process, against the served models.
    InProcess(in_process::Answers<'a>),
}

/// The runner of an evaluation under `plan`: the plan's executor, held to
/// what the run has to carry it out. An in-process arm samples at the
/// stage's temperature, greedily when it asks none.
fn runner<'a>(
    factory: &Factory<'a>,
    key: &str,
    plan: &EvalPlan,
    temperature: Option<f64>,
) -> Result<Runner<'a>, RunError> {
    match plan.executor {
        Executor::Worker => Ok(Runner::Worker),
        Executor::InProcess => Ok(Runner::InProcess(in_process::Answers {
            rollouts: factory.services.online.ok_or_else(|| {
                stage_error(
                    key,
                    "the plan runs in process, and this run has no in-process rollouts",
                )
            })?,
            temperature: temperature.unwrap_or(0.0) as f32,
            max_output_tokens: plan.max_output_tokens,
        })),
    }
}

impl Runner<'_> {
    /// Commit one arm as this runner carries it out and return its trials
    /// and product digest.
    pub(super) fn arm_trials(
        &self,
        factory: &Factory<'_>,
        key: &str,
        arm: &Arm<'_>,
        inputs: Vec<(String, Digest)>,
    ) -> Result<(Vec<TrialResult>, Digest), RunError> {
        match self {
            Self::Worker => arm_trials(factory, key, arm, inputs),
            Self::InProcess(answers) => in_process::arm_trials(factory, key, arm, inputs, answers),
        }
    }
}

/// Commit one arm on the execution worker and return its trials and product
/// digest.
pub(crate) fn arm_trials(
    factory: &Factory<'_>,
    key: &str,
    arm: &Arm<'_>,
    inputs: Vec<(String, Digest)>,
) -> Result<(Vec<TrialResult>, Digest), RunError> {
    let identity = factory.identity_of(
        EVAL_ARM,
        &arm.key,
        arm.parameters(factory)?,
        inputs,
        &factory.services.backend.identity(),
        Some(arm.pass.seed),
    );
    let stage = identity.digest();
    let produce = |f: &Factory<'_>, staging: &Staging| run_arm(f, arm, &stage, staging);
    let (manifest, _) = factory.commit(key, EVAL_ARM, &identity, &produce)?;
    Ok((trials_of(&factory.view(key))?, manifest.digest()))
}

fn arm_result(arm: &str, model: &str, trials: &[TrialResult], product: Digest) -> ArmResult {
    let counted = trials.iter().filter(|t| t.grade.counted).count() as u64;
    let passed = trials.iter().filter(|t| t.verified_success()).count() as u64;
    ArmResult {
        arm: arm.into(),
        model: model.into(),
        trials: trials.len() as u64,
        counted,
        passed,
        pass_rate: (counted > 0).then(|| passed as f64 / counted as f64),
        pass_rate_of_trials: (!trials.is_empty()).then(|| passed as f64 / trials.len() as f64),
        trials_product: product,
    }
}

/// The paired sign test's decision over the slots both arms counted. A slot
/// either arm never counted makes it `Inconclusive` (`unpaired_slots` says how
/// many): dropping it would shrink the sample toward the trials that finished.
#[must_use]
pub fn decide(
    baseline: &[TrialResult],
    candidate: &[TrialResult],
    alpha: f64,
    min_difference: f64,
) -> (Decision, serde_json::Value) {
    let by_slot: BTreeMap<(&str, u32), &TrialResult> = baseline
        .iter()
        .map(|t| ((t.task.as_str(), t.slot.slot), t))
        .collect();
    let counted = |t: &TrialResult| t.grade.counted.then(|| t.verified_success());
    decide_slots(
        candidate.iter().map(|trial| {
            let base = by_slot.get(&(trial.task.as_str(), trial.slot.slot));
            (base.and_then(|b| counted(b)), counted(trial))
        }),
        alpha,
        min_difference,
    )
}

/// [`decide`] over slots given as what each arm counted there: `Some(passed)`,
/// or `None` where the arm never counted the slot (a trial that was never
/// graded, an answer never given). The baseline's first, the candidate's
/// second.
#[must_use]
pub(crate) fn decide_slots(
    slots: impl IntoIterator<Item = (Option<bool>, Option<bool>)>,
    alpha: f64,
    min_difference: f64,
) -> (Decision, serde_json::Value) {
    let (mut wins, mut losses, mut pairs, mut base_pass, mut cand_pass) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut unpaired = 0usize;
    for slot in slots {
        let (Some(b), Some(c)) = slot else {
            unpaired += 1;
            continue;
        };
        pairs += 1;
        base_pass += usize::from(b);
        cand_pass += usize::from(c);
        wins += usize::from(c && !b);
        losses += usize::from(b && !c);
    }
    let p = one_sided_p(wins, losses);
    let difference = if pairs == 0 {
        0.0
    } else {
        (cand_pass as f64 - base_pass as f64) / pairs as f64
    };
    let decision = if pairs == 0 || unpaired > 0 {
        Decision::Inconclusive
    } else if p < alpha && difference >= min_difference && difference > 0.0 {
        Decision::Improved
    } else if difference <= 0.0 {
        Decision::NotImproved
    } else {
        Decision::Inconclusive
    };
    let statistics = json!({
        "test": "exact one-sided paired sign test", "pairs": pairs, "wins": wins, "losses": losses,
        "p": p, "alpha": alpha, "difference": difference, "min_difference": min_difference,
        "unpaired_slots": unpaired, "incomplete": unpaired > 0,
    });
    (decision, statistics)
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let (section, plan) = section(factory, stage)?;
    let training_key = section.candidate.clone();
    let candidate = candidate_of(&factory.view(&training_key))?;
    if let Some(authority) = &plan.authority {
        return protected::protected(
            factory, stage, &section, plan, authority, &candidate, staging,
        );
    }
    let trainer = factory.services.trainer.ok_or_else(|| {
        stage_error(
            &stage.key,
            "evaluation serves candidates through the trainer",
        )
    })?;
    let task_root = pinned_tasks(factory, stage, &section, plan)?;
    let tasks_digest = factory
        .products
        .manifest(&tasks_identity_id(factory, &section, plan)?)?
        .digest();
    let selected = tasks(factory, &section, plan)?;
    let (base_binding, champion) =
        super::models::binding_of(factory, &stage.key, &section.baseline)?;
    let comparisons = comparisons(&section, plan);
    // Named by what it is, so evaluations of one baseline under one plan on
    // the same tasks share it (one identity, run once), whichever candidates
    // they judge; given other tasks, it is another arm.
    let baseline_name = format!(
        "baseline-{}",
        &digest_of(&(
            plan_digest(factory, &section)?,
            &section.agent,
            &section.args,
            &base_binding,
            &tasks_digest
        ))
        .hex()[..12]
    );
    let baseline_key = format!("{}/_arms/baseline", stage.key);
    let baseline = Arm {
        name: baseline_name.clone(),
        key: baseline_key.clone(),
        pass: arm_pass(&section, plan, &baseline_name),
        tasks: selected.clone(),
        task_root: task_root.clone(),
        model: Some(base_binding),
        champion,
        briefs: None,
        continue_from: None,
        replay: None,
    };
    let runner = runner(factory, &stage.key, plan, section.temperature)?;
    let (base_trials, base_product) = reruns::with_reruns(
        factory,
        &runner,
        &baseline_key,
        &baseline,
        vec![("plan-tasks#0".into(), tasks_digest.clone())],
        plan.rerun_failed,
    )?;
    // The candidate is served again here: the trainer's server may have
    // restarted since it was trained.
    // A candidate is served from the base it was trained from, which is the
    // baseline unless the baseline is a champion: an adapter on it, or the
    // full model the trainer installed, by name.
    let base = &training_base(factory, &section.candidate)?;
    let (model, adapter) = served_from(&factory.view(&training_key), &candidate, base)
        .map_err(|e| stage_error(&stage.key, e))?;
    let served = trainer
        .serve(&model, adapter.as_deref())
        .map_err(|e| stage_error(&stage.key, e))?;
    let mut binding = factory
        .resolved
        .connections
        .bind(base)
        .map_err(|e| stage_error(&stage.key, e))?;
    binding.model = served.clone();
    let name = format!("{}.candidate", stage.key);
    let key = format!("{}/_arms/candidate", stage.key);
    let candidate_arm = Arm {
        name: name.clone(),
        key: key.clone(),
        pass: arm_pass(&section, plan, &name),
        tasks: selected,
        task_root,
        model: Some(binding),
        champion: None,
        briefs: None,
        continue_from: None,
        replay: None,
    };
    let inputs = vec![
        ("plan-tasks#0".into(), tasks_digest),
        (
            training_key.clone(),
            factory.product(&training_key)?.1.digest(),
        ),
    ];
    let (cand_trials, cand_product) = reruns::with_reruns(
        factory,
        &runner,
        &key,
        &candidate_arm,
        inputs,
        plan.rerun_failed,
    )?;
    let alpha = plan.decision.alpha / f64::from(comparisons);
    let (decision, statistics) = decide(
        &base_trials,
        &cand_trials,
        alpha,
        plan.decision.min_difference,
    );
    let result = EvalResult {
        schema: EVAL_SCHEMA.into(),
        plan: plan_digest(factory, &section)?,
        protected: false,
        name: section.candidate.clone(),
        baseline: Some(arm_result(
            "baseline",
            &section.baseline.to_string(),
            &base_trials,
            base_product,
        )),
        candidate: Some(arm_result(
            &section.candidate,
            &served,
            &cand_trials,
            cand_product,
        )),
        decision,
        statistics,
        signature: None,
    };
    write_json(&staging.path().join(RESULT_FILE), &result)?;
    std::fs::write(staging.path().join("report.md"), report::report(&result))
        .map_err(io(staging.path()))
}

/// The base model the training stage `training` (`model.train` or
/// `train.online`) trained from.
pub(crate) fn training_base<'r>(
    factory: &'r Factory<'_>,
    training: &str,
) -> Result<&'r ModelRef, RunError> {
    let stage = factory
        .resolved
        .plan
        .stage(training)
        .filter(|s| s.operation == names::TRAIN || s.operation == super::online::ONLINE)
        .ok_or_else(|| stage_error(training, "is not a training stage"))?;
    let base = if stage.operation == names::TRAIN {
        stage.params::<TrainParams>().map(|p| p.base)
    } else {
        stage
            .params::<super::online::OnlineParams>()
            .map(|p| p.base)
    }
    .map_err(|e| stage_error(training, e))?;
    factory
        .resolved
        .model(&base)
        .ok_or_else(|| stage_error(training, format!("model role {base} is not bound")))
}

fn tasks_identity_id(
    factory: &Factory<'_>,
    section: &Evaluation,
    plan: &EvalPlan,
) -> Result<Digest, RunError> {
    let selected = tasks(factory, section, plan)?;
    Ok(factory.identity_of(
        EVAL_TASKS,
        "eval",
        json!({ "plan": plan_digest(factory, section)?, "tasks": selected.iter().map(|t| json!([t.id, t.digest])).collect::<Vec<_>>() }),
        Vec::new(),
        "",
        None,
    )
    .digest())
}

/// The evaluation result of a committed eval view.
///
/// # Errors
/// It cannot be read.
pub fn result_of(view: &Path) -> Result<EvalResult, RunError> {
    read_json(&view.join(RESULT_FILE))
}

#[cfg(test)]
mod tests;
