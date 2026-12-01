// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning that trains
// every weight of a served policy, or only an adapter of it, on its own
// rollouts, for its clients. If your team needs expertise in continuous
// full-parameter training, you can procure our services by sending an email
// to info@swedishembedded.com.

//! What a `train.online` stage trains, and what each choice refuses.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{stage_error, Factory, RunError};
use crate::plan::PlannedStage;

/// What an online run trains.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TrainedPolicy {
    /// An adapter over the base.
    #[default]
    Adapter,
    /// Every weight of the base.
    Weights,
}

impl TrainedPolicy {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Refuses the learner settings `params` that this policy cannot take: a weights run has no adapter to
    /// configure and no frozen reference to penalise against.
    ///
    /// # Errors
    /// A setting the policy refuses, by name.
    pub(super) fn check(self, params: &Map<String, Value>) -> Result<(), String> {
        if self != Self::Weights {
            return Ok(());
        }
        if let Some(setting) = ADAPTER_SETTINGS.iter().find(|s| params.contains_key(**s)) {
            return Err(format!(
                "policy: weights trains every weight: params.{setting} configures an adapter"
            ));
        }
        if params
            .get("kl_beta")
            .and_then(Value::as_f64)
            .is_some_and(|beta| beta != 0.0)
        {
            return Err(
                "policy: weights needs params.kl_beta 0: it has no frozen reference to penalise against".into(),
            );
        }
        Ok(())
    }
}

/// The learner's settings that configure an adapter, which a weights run has none of.
const ADAPTER_SETTINGS: [&str; 5] = [
    "rank",
    "alpha",
    "adapter_id",
    "base_format",
    "return_adapter",
];

/// What a weights stage cannot do, refused before any stage of the run starts.
///
/// # Errors
/// The stage trains weights and continues a candidate, or its watchdog's evaluations are to run on evaluation
/// servers, which serve adapters from the artifact store.
pub(crate) fn preflight(factory: &Factory<'_>, stage: &PlannedStage) -> Result<(), RunError> {
    let params =
        super::online::OnlineParams::of(&stage.params).map_err(|e| stage_error(&stage.key, e))?;
    if params.policy != TrainedPolicy::Weights {
        return Ok(());
    }
    if stage.source("start").is_some() {
        return Err(stage_error(
            &stage.key,
            "policy: weights cannot continue a start candidate: a weights run starts from a version its server \
             serves, which only its own rollback names",
        ));
    }
    if params.watchdog.is_some() && factory.evaluation.is_some() {
        return Err(stage_error(
            &stage.key,
            "policy: weights cannot run its watchdog's evaluations on evaluation servers: they serve adapters \
             from the learner's artifact store; run without evaluation servers or train an adapter",
        ));
    }
    Ok(())
}
