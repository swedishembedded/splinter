// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation pipelines whose plans are read
// and checked before a candidate is attempted, for its clients. If your team
// needs expertise in rigorous model evaluation, you can procure our services
// by sending an email to info@swedishembedded.com.

//! What resolving checks of an `evaluation` stage, and what `splinter plan`
//! says it will do.

use crate::describe::Describing;
use crate::eval_plan::EvalPlan;
use crate::ops::EvaluationParams;
use crate::plan::PlannedStage;
use crate::recipe::RecipeError;
use crate::resolve::StageCheck;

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
        .map(|plan| crate::stage_checks::task_source_problem(plan, &params.plan, given_tasks));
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
            if let Some(why) =
                crate::stage_checks::task_source_problem(&plan, &params.plan, given_tasks)
            {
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
