// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data pipelines that refuse a
// dataset before it is built when its sources cannot make it, for its
// clients. If your team needs expertise in curating fine-tuning datasets,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What resolving checks of a `dataset.project` stage, and what
//! `splinter plan` says it will do.

use crate::collection::LoadedCollection;
use crate::describe::Describing;
use crate::eval_plan::EvalPlan;
use crate::graph::CompiledPlan;
use crate::ops::ProjectParams;
use crate::ops::{names, AttemptParams};
use crate::plan::Plan;
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::resolve::StageCheck;
use splinter_core::factory::task::TaskRef;
use std::collections::{BTreeMap, BTreeSet};

/// The projection, objective and sources it names, checked together.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<ProjectParams>() else {
        return;
    };
    for text in projection_problems(stage, &params, compiled) {
        c.problem(&text);
    }
    if let Some(reviews) = &params.reviews {
        if params.objective != "sft" {
            c.problem("reviews is read only by an sft dataset");
        }
        // Pinned into the run: a decision added later is a changed input.
        c.read(reviews);
    }
    if let Some(annotations) = &params.annotations {
        if params.objective != "sft" {
            c.problem("annotations is read only by an sft dataset");
        }
        // Pinned into the run: an annotation added later is a changed input.
        c.read(annotations);
    }
    if let Some(admit) = &params.admit {
        if admit.is_empty() {
            c.problem("admit names no evidence class: the dataset would admit nothing");
        }
        if admit.contains(&crate::refine::EvidenceClass::Invalid) {
            c.problem("admit names invalid: a structurally unsound record never trains");
        }
    }
}

/// Which records of which attempts it makes, for which model.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<ProjectParams>().map_or_else(
        |_| String::new(),
        |p| {
            if p.objective == "sft" {
                format!(
                    "{} {} records of {} attempts for {}",
                    p.projection,
                    p.objective,
                    p.admission,
                    d.model(&p.target)
                )
            } else {
                format!(
                    "{} records of verified attempts for {}",
                    p.objective,
                    d.model(&p.target)
                )
            }
        },
    )
}

/// What is wrong with a `dataset.project` stage: its sources, its split,
/// and its objective's parameters and sources.
pub(crate) fn projection_problems(
    stage: &PlannedStage,
    params: &ProjectParams,
    compiled: &CompiledPlan,
) -> Vec<String> {
    let mut out = Vec::new();
    let answers = !stage.sources("answers").is_empty();
    if stage.sources("attempts").is_empty() && !answers {
        out.push("projects no attempts and no answers".to_owned());
    }
    if answers && params.objective == "sft" && !stage.sources("attempts").is_empty() {
        out.push(
            "an SFT dataset projects attempts or answers, not both: an attempt is learned action by action, an answer as its final reply"
                .to_owned(),
        );
    }
    if params.min_strength != crate::ops::MinStrength::Formal && !answers {
        out.push(
            "min_strength admits the verdict of a judge, which only answers carry: bind answers"
                .to_owned(),
        );
    }
    let continues = |source: &&str| {
        compiled
            .stages
            .iter()
            .any(|s| s.id == *source && s.inputs.contains_key("continue_from"))
    };
    let alone = !stage.sources("solved_alone").is_empty();
    if params.continued == crate::ops::Continued::Counterfactual {
        if !stage.sources("attempts").iter().any(continues) {
            out.push(
                "continued: counterfactual writes continued attempts, and none of its attempts continues another (continue_from)"
                    .to_owned(),
            );
        }
        if !alone {
            out.push(
                "continued: counterfactual leaves the failed attempt out, so it needs `solved_alone`: the attempts that ran each task's later steps on their own"
                    .to_owned(),
            );
        }
    } else if alone {
        out.push("solved_alone is read only with continued: counterfactual".to_owned());
    }
    if params.validation.as_ref().is_some_and(|v| v.percent >= 100) {
        out.push("holds out every record for validation".to_owned());
    }
    if !crate::ops::OBJECTIVES.contains(&params.objective.as_str()) {
        out.push(format!(
            "objective {} is not one of {:?}",
            params.objective,
            crate::ops::OBJECTIVES
        ));
    }
    if params.preference.is_some() && params.objective != "preference" {
        out.push("gives preference options to another objective".to_owned());
    }
    if let Some(reward) = &params.reward {
        if params.objective != "policy-gradient" {
            out.push("gives reward options to another objective than policy-gradient".to_owned());
        }
        for (name, percent) in &reward.penalties_percent {
            if name != "loop" && name != "repeat_after_error" {
                out.push(format!(
                    "penalises {name}, which is not a behaviour metric (loop, repeat_after_error)"
                ));
            }
            if *percent == 0 || *percent > 300 {
                out.push(format!(
                    "the penalty of {name} is {percent} percent, not in 1..=300"
                ));
            }
        }
    }
    if params.objective != "sft" {
        // The views pair and weigh attempts as they were made: a
        // hinted or continued one would teach what the hint showed.
        let defaults = crate::registry::params::<ProjectParams>(&serde_json::json!({
            "target": params.target, "seed": params.seed
        }))
        .ok();
        if defaults
            .is_some_and(|d| d.projection != params.projection || d.admission != params.admission)
        {
            out.push(format!(
                    "projection and admission are an SFT dataset's; a {} dataset is projected by its own view",
                    params.objective
                ),
            );
        }
        for source in stage.sources("attempts") {
            let attempts = compiled
                .stages
                .iter()
                .find(|s| s.id == source && s.operation == names::ATTEMPTS);
            let shown = attempts.is_some_and(|s| {
                s.inputs.contains_key("continue_from")
                    || crate::registry::params::<AttemptParams>(&s.params)
                        .is_ok_and(|p| p.hint.is_some() || p.harness.is_some())
            });
            if shown {
                out.push(format!("{source} is hinted, continued or runs a harness; a {} dataset is projected only from attempts made as the target will be asked", params.objective),
                );
            }
        }
    }
    if params.objective == "sft" && params.projection == "native-sft" {
        for source in stage.sources("attempts") {
            let harnessed = compiled
                .stages
                .iter()
                .find(|s| s.id == source && s.operation == names::ATTEMPTS)
                .and_then(|s| crate::registry::params::<AttemptParams>(&s.params).ok())
                .is_some_and(|p| p.harness.is_some());
            if harnessed {
                out.push(format!("{source} runs a harness, which records no model requests to project natively; use projection: portable-sft"),
                );
            }
        }
    }
    if params.per_task.is_some() || params.prefer.is_some() {
        if params.objective != "sft" {
            out.push(format!(
                "per_task and prefer are an SFT dataset's; a {} dataset is projected by its own view",
                params.objective
            ));
        } else if params.per_task.is_none() {
            out.push("prefer chooses the trials a per_task limit keeps; name per_task".to_owned());
        } else if params.per_task == Some(0) {
            out.push("per_task: 0 keeps no trial; name at least 1".to_owned());
        }
    }
    if stage.source("tasks").is_some() && (params.objective != "sft" || answers) {
        out.push(
            "tasks filters the attempts of an SFT dataset; another objective or answers take none"
                .to_owned(),
        );
    }
    if params.control.is_some() && params.objective != "sft" {
        out.push(format!(
            "control is an SFT dataset's; a {} dataset is projected by its own view",
            params.objective
        ));
    }
    if params.sessions != crate::ops::Sessions::PerCall && params.objective != "policy-gradient" {
        out.push(format!(
            "sessions: merged is a policy-gradient dataset's; a {} dataset is projected by its own view",
            params.objective
        ));
    }
    if params.supervise != crate::ops::Supervise::All {
        if params.objective != "sft" {
            out.push(format!(
                "supervise is an SFT dataset's; a {} dataset is projected by its own view",
                params.objective
            ));
        } else if params.projection != "native-sft" {
            out.push(
                "supervise: productive needs projection: native-sft: only the requests the model was sent show which results were errors"
                    .to_owned(),
            );
        }
    }
    if compiled
        .models
        .get(&params.target)
        .is_some_and(ModelRef::is_champion)
    {
        out.push("a champion is served, never a dataset's target: name the base model".to_owned());
    }
    out
}

/// The tasks a dataset stage would learn from that are examination material:
/// on the `eval` split, or the very task (by content) an evaluation plan of
/// the recipe examines under any name. Trials of them could otherwise reach
/// training, and a candidate would be examined on what it was taught.
pub(crate) fn examination_material(
    plan: &Plan,
    dataset: &PlannedStage,
    collections: &BTreeMap<String, LoadedCollection>,
    eval_plans: &BTreeMap<String, (EvalPlan, Option<LoadedCollection>)>,
) -> Vec<String> {
    let examined = examined_of(eval_plans.values());
    // The collections whose trials reach the dataset: through its attempt
    // stages, and those stages' tasks.
    let pins: BTreeSet<&str> = dataset
        .sources("attempts")
        .into_iter()
        .filter_map(|a| plan.stage(a))
        .filter_map(|a| a.source("tasks"))
        .collect();
    let mut problems = Vec::new();
    for training in pins.iter().filter_map(|p| collections.get(*p)) {
        problems.extend(
            training
                .collection
                .tasks
                .iter()
                .filter_map(|task| examination_problem(training, task, &examined, &dataset.key)),
        );
    }
    problems
}

/// The tasks the evaluation plans `eval_plans` examine, with what each
/// asks.
pub(crate) fn examined_of<'a>(
    eval_plans: impl IntoIterator<Item = &'a (EvalPlan, Option<LoadedCollection>)>,
) -> Vec<Examined<'a>> {
    eval_plans
        .into_iter()
        .filter_map(|(plan, loaded)| loaded.as_ref().map(|l| (plan, l)))
        .flat_map(|(plan, loaded)| {
            loaded
                .collection
                .tasks
                .iter()
                .filter(move |t| plan.split.is_none() || t.split == plan.split)
                .map(|task| Examined {
                    task,
                    instruction: instruction_of(&loaded.dir(&task.id)),
                })
        })
        .collect()
}

/// An examined task and what it asks.
pub(crate) struct Examined<'a> {
    task: &'a TaskRef,
    instruction: String,
}

/// What the task folder `dir` asks: its `instruction.md`, empty when it has
/// none (a task with nothing to ask repeats nothing).
fn instruction_of(dir: &std::path::Path) -> String {
    std::fs::read_to_string(dir.join("instruction.md")).unwrap_or_default()
}

/// Why the task `task` of `training` is examination material that cannot
/// reach the dataset `dataset`: it is on the `eval` split, or is (by
/// content, or as a near copy of what it asks) a task `examined` holds.
pub(crate) fn examination_problem(
    training: &LoadedCollection,
    task: &TaskRef,
    examined: &[Examined<'_>],
    dataset: &str,
) -> Option<String> {
    if task.split.as_deref() == Some("eval") {
        return Some(format!(
            "{} is examination material (split eval) and cannot reach dataset {dataset}: select the train split",
            task.id
        ));
    }
    if let Some(same) = examined.iter().find(|e| e.task.digest == task.digest) {
        return Some(format!(
            "{} is the same task as {}, which the eval plan examines; it cannot reach dataset {dataset}",
            task.id, same.task.id
        ));
    }
    // A copy with a byte or a word changed has another digest: the same
    // task by the rule the release's leakage gate holds instructions to (an
    // exact repeat once normalised, or most word shingles shared).
    let instruction = instruction_of(&training.root.join(&task.id));
    let near = examined.iter().find(|e| {
        !instruction.trim().is_empty()
            && splinter_knowledge::tasks::dedup::repeat_of(
                &instruction,
                &e.instruction,
                splinter_knowledge::tasks::DEFAULT_SHINGLE_WORDS,
                splinter_knowledge::tasks::DEFAULT_MAX_OVERLAP,
            )
            .is_some()
    });
    near.map(|copy| {
        format!(
            "{} asks what {} asks, which the eval plan examines (a near copy); it cannot reach dataset {dataset}",
            task.id, copy.task.id
        )
    })
}
