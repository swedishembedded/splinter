// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation pipelines whose plans are read
// and checked before a candidate is attempted, for its clients. If your team
// needs expertise in rigorous model evaluation, you can procure our services
// by sending an email to info@swedishembedded.com.

//! What resolving checks of an `evaluation` stage, and what `splinter plan`
//! says it will do.

use crate::collection::LoadedCollection;
use crate::describe::Describing;
use crate::eval_plan::EvalPlan;
use crate::eval_plan::Executor;
use crate::ops::names;
use crate::ops::EvaluationParams;
use crate::plan::Plan;
use crate::plan::PlannedStage;
use crate::recipe::RecipeError;
use crate::registry::Registry;
use crate::resolve::StageCheck;
use splinter_knowledge::tasks::workspace::HarborTask;
use std::collections::BTreeMap;

/// The agent's arguments, configuration, files and prompt, and the
/// evaluation plan with its environment and collection, read once per
/// resolution, its task source matching what the stage is given.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let stage = c.stage;
    let Ok(params) = stage.params::<EvaluationParams>() else {
        return;
    };
    if let Err(why) =
        crate::sampling::args(&params.agent, params.args.clone(), params.sampling.as_ref())
    {
        c.problem(&why);
    }
    let repository = c.repository().to_path_buf();
    let read = |path: &str| crate::stdlib::read_file(&repository, path);
    if let Err(why) = crate::agent_config::configure(
        &params.agent,
        params.args.clone(),
        params.files.clone(),
        params.thinking,
        None,
        params.budget.as_ref(),
        &read,
    ) {
        c.problem(&why);
    }
    for file in params.files.iter().chain(params.system_prompt.iter()) {
        c.read(file);
    }
    let given_tasks = stage.source("tasks").is_some();
    let known = c
        .eval_plan(&params.plan)
        .map(|plan| task_source_problem(plan, &params.plan, given_tasks));
    if let Some(why) = known {
        if let Some(why) = why {
            c.problem(&why);
        }
        return;
    }
    let Some(text) = c.read(&params.plan) else {
        return;
    };
    match EvalPlan::parse(&text) {
        Ok(plan) => {
            if let Some(why) = task_source_problem(&plan, &params.plan, given_tasks) {
                c.problem(&why);
            }
            if let Some(env) = &plan.environment {
                c.environment(env);
            }
            let tasks = plan.collection.as_ref().and_then(|file| c.collection(file));
            c.keep_eval_plan(&params.plan, plan, tasks);
        }
        Err(RecipeError(problems)) => c.file_problems(&params.plan, problems),
    }
}

/// Which candidate it evaluates against which baseline, under which plan.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<EvaluationParams>().map_or_else(
        |_| String::new(),
        |p| {
            format!(
                "{} against {} under {}",
                stage.source("candidate").unwrap_or("?"),
                d.model(&p.baseline),
                p.plan
            ) + &format!(" ({})", p.purpose.name())
        },
    )
}

/// Why an evaluation under `plan` (at `path`) has no one source of tasks:
/// its plan's collection, the stage's pinned tasks, or its examiner's.
pub(crate) fn task_source_problem(plan: &EvalPlan, path: &str, given: bool) -> Option<String> {
    match (&plan.collection, &plan.authority, given) {
        (Some(_), _, true) => Some(format!(
            "{path} names its collection, and the stage gives tasks too"
        )),
        (None, None, false) => Some(format!(
            "{path} names no collection: bind the stage's tasks"
        )),
        (None, Some(_), true) => Some(format!("{path} is protected: its examiner holds its tasks")),
        _ => None,
    }
}

/// Why an evaluation stage cannot run its arms in process: they ask the
/// served model for one reply and run no agent process, so nothing that
/// configures one is honoured, and the reply is drawn from the whole
/// distribution.
pub(crate) fn in_process_refusals(params: &EvaluationParams) -> Vec<String> {
    const NONE: &str = "an in-process evaluation runs no agent process: it takes no";
    let mut out = Vec::new();
    if params.agent != "sven" {
        out.push(format!(
            "an in-process evaluation asks the model through sven's solver: its agent is sven, not {}",
            params.agent
        ));
    }
    for (given, name) in [
        (!params.args.is_empty(), "args"),
        (!params.files.is_empty(), "files"),
        (params.system_prompt.is_some(), "system_prompt"),
        (params.thinking.is_some(), "thinking"),
        (params.budget.is_some(), "budget"),
    ] {
        if given {
            out.push(format!("{NONE} {name}"));
        }
    }
    if let Some(sampling) = &params.sampling {
        if sampling.top_k.is_some() || sampling.top_p.is_some_and(|p| p < 1.0) {
            out.push(
                "an in-process evaluation samples the whole distribution: it takes no sampling.top_k and no sampling.top_p below 1"
                    .to_owned(),
            );
        }
    }
    out
}

/// Why the tasks of `split` of `tasks` are not all answered in one reply
/// (`[agent] answer_file`), as an in-process evaluation needs: the ones that
/// are not, named.
pub(crate) fn single_reply_problems(tasks: &LoadedCollection, split: Option<&str>) -> Vec<String> {
    let mut not_answered = Vec::new();
    let mut out = Vec::new();
    for task in tasks.split(split) {
        match HarborTask::read(&tasks.dir(&task.id)) {
            Ok(folder) if folder.answer_file.is_some() => {}
            Ok(_) => not_answered.push(task.id.as_str()),
            Err(e) => out.push(format!("{}: {e}", task.id)),
        }
    }
    if !not_answered.is_empty() {
        const SHOWN: usize = 5;
        let more = not_answered.len().saturating_sub(SHOWN);
        out.push(format!(
            "an in-process evaluation runs tasks answered in one reply ([agent] answer_file in task.toml); not answered in one reply: {}{}",
            not_answered[..not_answered.len().min(SHOWN)].join(", "),
            if more > 0 { format!(" and {more} more") } else { String::new() }
        ));
    }
    out
}

/// Why the evaluation stages cannot examine: an authority that is an
/// operator the repository does not have, and, of a stage whose plan runs in
/// process, what its parameters and its tasks ask of an executor that runs
/// one reply per attempt.
pub(crate) fn evaluation_problems(
    plan: &Plan,
    plans: &BTreeMap<String, (EvalPlan, Option<LoadedCollection>)>,
    collections: &BTreeMap<String, LoadedCollection>,
    registry: &Registry,
) -> Vec<String> {
    let mut out = authority_problems(plans, registry);
    for stage in plan.of_operation(names::EVALUATION) {
        let Ok(params) = stage.params::<EvaluationParams>() else {
            continue;
        };
        let Some((eval, own)) = plans.get(&params.plan) else {
            continue;
        };
        if eval.executor != Executor::InProcess {
            continue;
        }
        let tasks = match stage.source("tasks") {
            Some(pin) => collections.get(pin),
            None => own.as_ref(),
        };
        let found = in_process_refusals(&params).into_iter().chain(
            tasks
                .into_iter()
                .flat_map(|t| single_reply_problems(t, eval.split.as_deref())),
        );
        out.extend(found.map(|why| format!("stage {}: {why}", stage.key)));
    }
    out
}

/// Why the evaluation plans' authorities cannot examine: an authority that
/// is an operator the repository does not have.
fn authority_problems(
    plans: &BTreeMap<String, (EvalPlan, Option<LoadedCollection>)>,
    registry: &Registry,
) -> Vec<String> {
    plans
        .iter()
        .filter_map(|(path, (plan, _))| {
            let name = plan.authority.as_ref()?.operator.as_ref()?;
            registry
                .get(name)
                .and_then(|o| o.executor())
                .is_none()
                .then(|| {
                    format!("{path}: its authority is the operator {name}, which the repository does not have")
                })
        })
        .collect()
}
