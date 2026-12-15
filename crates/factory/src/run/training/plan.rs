// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training pipelines that refuse a run before
// it spends a model call when its training cannot do what it says, for its
// clients. If your team needs expertise in fine-tuning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What resolving checks of a `model.train` stage, and what `splinter plan`
//! says it will do.

use splinter_core::improvement::ImprovementDecision;

use crate::describe::Describing;
use crate::graph::CompiledPlan;
use crate::ops::{names, ProjectParams, TrainParams};
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::resolve::StageCheck;

/// Resolving's checks of the stage: a base model that is no champion, an
/// objective its dataset holds, its replay and its budget, and an
/// improvement decision it names that permits training.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<TrainParams>() else {
        return;
    };
    if compiled
        .models
        .get(&params.base)
        .is_some_and(ModelRef::is_champion)
    {
        c.problem("a champion is served, never trained from: a variant trains from a base model");
    }
    if let Some(path) = &params.improvement {
        if let Some(text) = c.read(path) {
            if let Err(why) = ImprovementDecision::parse(text.as_bytes())
                .and_then(|decision| decision.permits_training())
            {
                c.problem(&format!("{path}: {why}"));
            }
        }
    }
    let problems = trained_objective_problems(stage, compiled)
        .into_iter()
        .chain(replay_problems(stage, compiled))
        .chain(budget_problems(stage));
    for text in problems {
        c.problem(&text);
    }
}

/// Which engine trains which base how.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<TrainParams>().map_or_else(
        |_| String::new(),
        |p| {
            format!(
                "{} {} of {} with {}",
                p.engine,
                p.method,
                d.model(&p.base),
                p.params
            )
        },
    )
}

/// A `model.train` stage given a dataset no LoRA regime trains: a
/// retrieval dataset's contrastive triples train an embedder.
pub(crate) fn trained_objective_problems(
    stage: &PlannedStage,
    compiled: &CompiledPlan,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(params) = crate::registry::params::<crate::ops::TrainParams>(&stage.params) {
        out.extend(continued_problems(stage, &params, compiled));
        // `start` names a champion served from the base the candidate trains on.
        if let Some(role) = &params.start {
            let start = compiled.models.get(role);
            let base = compiled.models.get(&params.base);
            if !start.is_some_and(ModelRef::is_champion) {
                out.push(format!("start {role} is not a champion model role"));
            } else if base.is_some_and(ModelRef::is_champion) {
                out.push(
                    "a candidate continues a champion's adapter on a base model: name the base"
                        .into(),
                );
            }
        }
    }
    for source in stage.sources("dataset") {
        let retrieval = compiled
            .stages
            .iter()
            .find(|s| s.id == source && s.operation == names::PROJECT)
            .and_then(|s| crate::registry::params::<ProjectParams>(&s.params).ok())
            .is_some_and(|p| p.objective == "retrieval");
        if retrieval {
            out.push(format!(
                "{source} is a retrieval dataset; a retrieval dataset trains an embedder, not a model.train LoRA"
            ));
        }
    }
    out
}

/// What is wrong with the adapter a `model.train` stage continues through
/// its `start` input: named twice, or of another base, or of another rank
/// (brain continues an adapter at the rank it was trained at and refuses any
/// other).
fn continued_problems(
    stage: &PlannedStage,
    params: &crate::ops::TrainParams,
    compiled: &CompiledPlan,
) -> Vec<String> {
    let Some(source) = stage.source("start") else {
        return Vec::new();
    };
    if params.start.is_some() {
        return vec!["names both a start role and a start input: continue one adapter".into()];
    }
    let Some(earlier) = compiled.stages.iter().find(|s| s.id == source) else {
        return Vec::new();
    };
    let Ok(earlier) = crate::registry::params::<crate::ops::TrainParams>(&earlier.params) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if compiled.models.get(&earlier.base) != compiled.models.get(&params.base) {
        out.push(format!(
            "start {source} was trained on {}, not on the base {} this candidate trains on",
            earlier.base, params.base
        ));
    }
    let rank = |p: &serde_json::Value| p.get("rank").and_then(serde_json::Value::as_u64);
    if let (Some(then), Some(now)) = (rank(&earlier.params), rank(&params.params)) {
        if then != now {
            out.push(format!(
                "start {source} is a rank-{then} adapter and cannot be continued at rank {now}: brain continues an adapter at its own rank"
            ));
        }
    }
    out
}

/// What is wrong with a `model.train` stage's budget before any record is
/// counted: `epochs` beside `steps`, or epochs that are not positive.
pub(crate) fn budget_problems(stage: &PlannedStage) -> Vec<String> {
    crate::registry::params::<crate::ops::TrainParams>(&stage.params)
        .map(|p| crate::budget::problems(&p.params))
        .unwrap_or_default()
}

/// A `model.train` stage whose `replay` cannot be rehearsed: replay
/// rehearses chat records, so neither the dataset trained nor a replayed
/// one may be of a view objective, and a share is a share.
pub(crate) fn replay_problems(stage: &PlannedStage, compiled: &CompiledPlan) -> Vec<String> {
    let mut out = Vec::new();
    let replayed = stage.sources("replay");
    let share = crate::registry::params::<crate::ops::TrainParams>(&stage.params)
        .ok()
        .and_then(|p| p.replay_share);
    if let Some(share) = share {
        if replayed.is_empty() {
            out.push("replay_share is given and nothing is replayed".to_owned());
        } else if !(share > 0.0 && share < 1.0) {
            out.push("replay_share is a share of the draws, between 0 and 1".to_owned());
        }
    }
    if replayed.is_empty() {
        return out;
    }
    let objective = |source: &str| {
        compiled
            .stages
            .iter()
            .find(|s| s.id == source && s.operation == names::PROJECT)
            .and_then(|s| crate::registry::params::<ProjectParams>(&s.params).ok())
            .map(|p| p.objective)
            .filter(|o| o != "sft")
    };
    for source in stage.sources("dataset").into_iter().chain(replayed) {
        if let Some(objective) = objective(source) {
            out.push(format!(
                "{source} is a {objective} dataset; replay rehearses chat records, beside a chat dataset"
            ));
        }
    }
    out
}
