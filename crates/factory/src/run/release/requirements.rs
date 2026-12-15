// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements release gates that hold a candidate model to
// the acceptance and retention requirements of the capability it was trained
// for, for its clients. If your team needs expertise in model release
// decisions, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A promotion's capability: the requirements its file states, judged on
//! each candidate's evaluations at the release, beside the purpose gates.

use splinter_core::factory::product::EvalResult;

use super::super::{stage_error, Factory, RunError};
use crate::capability::acceptance::{self, Measured};
use crate::capability::{Capability, RequirementEvidence};
use crate::ops::{PromotionParams, Purpose};
use crate::plan::PlannedStage;

/// The capability the promotion `stage` names, read from the run's
/// repository; none when it names none.
pub(super) fn capability_of(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    params: &PromotionParams,
) -> Result<Option<Capability>, RunError> {
    params
        .capability
        .as_deref()
        .map(|name| {
            crate::capability::load(&factory.resolved.repository, name)
                .map_err(|e| stage_error(&stage.key, e))
        })
        .transpose()
}

/// What a requirement reads of the evaluation `result`, made for `purpose`
/// by the stage `stage`: a target evaluation measures the capability's
/// acceptance, a retention evaluation its retention.
fn measured(stage: &str, purpose: Purpose, result: &EvalResult) -> Measured {
    let rate =
        |arm: Option<&splinter_core::factory::product::ArmResult>| arm.and_then(|a| a.pass_rate);
    let stated = |key: &str| {
        result
            .statistics
            .get(key)
            .and_then(serde_json::Value::as_f64)
    };
    let candidate = rate(result.candidate.as_ref()).or_else(|| stated("candidate_pass_rate"));
    let difference = match (candidate, rate(result.baseline.as_ref())) {
        (Some(c), Some(b)) => Some(c - b),
        _ => stated("pass_rate_difference").or_else(|| stated("gain")),
    };
    Measured {
        stage: stage.to_owned(),
        purpose: match purpose {
            Purpose::Target => acceptance::ON_EVALUATION,
            Purpose::Retention => acceptance::ON_RETENTION,
            Purpose::Transfer => "transfer",
        },
        candidate_pass_rate: candidate,
        difference,
    }
}

/// Each requirement of `capability` judged on the evaluations of the
/// candidate `name` among `evaluated` (stage, purpose, result), for a
/// promotion that requires `required`: its acceptance criteria measure a
/// target improvement, so they are judged only when the promotion requires
/// one; its retention limit is judged whatever it requires.
pub(super) fn judged(
    capability: &Capability,
    name: &str,
    evaluated: &[(String, Purpose, EvalResult)],
    required: &[Purpose],
) -> Vec<RequirementEvidence> {
    let measured: Vec<Measured> = evaluated
        .iter()
        .filter(|(_, _, result)| result.name == name)
        .map(|(stage, purpose, result)| measured(stage, *purpose, result))
        .collect();
    let mut file = capability.file.clone();
    if !required.contains(&Purpose::Target) {
        file.acceptance = crate::capability::Acceptance::default();
    }
    crate::capability::judge(&file, &measured)
}
