// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements release gates that state, before a run, the
// evidence a candidate must bring, for its clients. If your team needs
// expertise in model release decisions, you can procure our services by
// sending an email to info@swedishembedded.com.

//! What resolving checks of a `promotion` stage, and what `splinter plan`
//! says it will do.

use crate::describe::Describing;
use crate::graph::CompiledPlan;
use crate::ops::{PromotionParams, Purpose};
use crate::plan::PlannedStage;
use crate::resolve::StageCheck;

/// The evaluations it is given against those a promotion requires.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<PromotionParams>() else {
        return;
    };
    for text in promotion_problems(stage, &params, compiled) {
        c.problem(&text);
    }
    let Some(name) = &params.capability else {
        return;
    };
    // Read through the check so that the capability's file is pinned in the
    // lock: a changed requirement is a changed release.
    let file = format!("{}/{name}.yaml", crate::capability::CAPABILITIES_DIR);
    if c.read(&file).is_none() {
        return;
    }
    match crate::capability::load(c.repository(), name) {
        Ok(capability) => {
            for text in capability_problems(stage, &params, &capability, compiled) {
                c.problem(&text);
            }
        }
        Err(e) => c.problem(&format!("capability: {e}")),
    }
}

/// The evaluations a capability's requirements read that the promotion is
/// not given: a mandatory limit nothing measures could never be met. Its
/// acceptance criteria are read only by a promotion that requires a target
/// improvement; its retention limit by every one.
fn capability_problems(
    stage: &PlannedStage,
    params: &PromotionParams,
    capability: &crate::capability::Capability,
    compiled: &CompiledPlan,
) -> Vec<String> {
    let purposes = purposes_of(stage, compiled);
    let mut out = Vec::new();
    if capability.file.acceptance.is_stated()
        && params.required().contains(&Purpose::Target)
        && !purposes.contains(&Purpose::Target)
    {
        out.push(format!(
            "capability {} states acceptance criteria, and no target evaluation measures them",
            capability.name
        ));
    }
    if capability.file.retention.is_some() && !purposes.contains(&Purpose::Retention) {
        out.push(format!(
            "capability {} states a retention limit (retention.max_drop), and no retention evaluation measures it",
            capability.name
        ));
    }
    out
}

/// The purposes of the evaluations the promotion is given.
fn purposes_of(stage: &PlannedStage, compiled: &CompiledPlan) -> Vec<Purpose> {
    stage
        .sources("evaluations")
        .iter()
        .filter_map(|source| compiled.stages.iter().find(|s| s.id == *source))
        .filter_map(|s| crate::ops::purpose_of(&s.operation, &s.params))
        .collect()
}

/// Whether it promotes, and on which evaluations.
pub(crate) fn describe(stage: &PlannedStage, _: &Describing<'_>) -> String {
    match stage.params::<PromotionParams>() {
        Ok(p) if p.promote => {
            let required: Vec<&str> = p.required().iter().map(|r| r.name()).collect();
            format!(
                "promote the best candidate that meets its {} evaluations",
                required.join(", ")
            )
        }
        _ => "record the candidates without promoting any".into(),
    }
}

/// What is wrong with a `promotion` stage: a promotion with no evaluation,
/// or without one of every purpose it requires.
pub(crate) fn promotion_problems(
    stage: &PlannedStage,
    params: &PromotionParams,
    compiled: &CompiledPlan,
) -> Vec<String> {
    let mut out = Vec::new();
    if !params.promote {
        if params.requires.is_some() {
            out.push("requires is a promotion's, and this one promotes nothing".to_owned());
        }
        if params.require_signed {
            out.push("require_signed is a promotion's, and this one promotes nothing".to_owned());
        }
        return out;
    }
    let evaluations = stage.sources("evaluations");
    if evaluations.is_empty() {
        out.push("promotes only on an evaluation, and it is given none".to_owned());
        return out;
    }
    if params.divergence_window < 2 {
        out.push("divergence_window is at least 2: a trend needs two generations".to_owned());
    }
    if !(0.0..=1.0).contains(&params.retention_margin) {
        out.push("retention_margin is a share of the tasks, between 0 and 1".to_owned());
    }
    let purposes = purposes_of(stage, compiled);
    for purpose in params.required() {
        if !purposes.contains(&purpose) {
            out.push(format!(
                "no {} evaluation: a promoted candidate must have one; add it, or narrow `requires`",
                purpose.name()
            ));
        }
    }
    out
}
