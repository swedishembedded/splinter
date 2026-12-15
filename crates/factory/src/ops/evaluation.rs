// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on an
// independent, pre-registered verdict, for its clients. If your team needs
// expertise in safe model release processes, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The typed parameters of the evaluation operations and of `promotion`:
//! `evaluation`, `evaluation.paired` and `promotion`, and the purpose each
//! evaluation states.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::factory::trial::RunBudget;

use super::names;

/// What an evaluation measures a candidate for, which a promotion requires.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum Purpose {
    /// What it was trained for: it must improve.
    #[default]
    Target,
    /// Tasks it was not trained on: the improvement must carry to them.
    Transfer,
    /// What the baseline could already do: it must not be lost.
    Retention,
}

impl Purpose {
    /// Every purpose, in order.
    pub const ALL: [Purpose; 3] = [Purpose::Target, Purpose::Transfer, Purpose::Retention];

    /// Its name in a recipe.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Transfer => "transfer",
            Self::Retention => "retention",
        }
    }
}

/// `evaluation`: a candidate against a baseline under an evaluation plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluationParams {
    /// The evaluation plan file.
    pub plan: String,
    /// The agent every arm runs with.
    pub agent: String,
    /// The agent's arguments, identical for every arm.
    #[serde(default)]
    pub args: Vec<String>,
    /// How the agent samples in every arm, translated to its flags after
    /// `args`.
    #[serde(default)]
    pub sampling: Option<crate::sampling::Sampling>,
    /// Whether the model reasons in every arm, made into the agent's
    /// configuration (`agent_config`).
    #[serde(default)]
    pub thinking: Option<bool>,
    /// Files the arguments refer to, pinned into the run and given to every
    /// arm's agent as an attempt stage's are.
    #[serde(default)]
    pub files: Vec<String>,
    /// A system prompt file appended to the agent's own, the same for every
    /// arm: a candidate trained on records that carry it is served with it.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// The per-trial budget of every arm.
    #[serde(default)]
    pub budget: Option<RunBudget>,
    /// The baseline model's role.
    pub baseline: String,
    /// The comparisons the plan's significance level is divided among (the
    /// candidates of one experiment); the plan's own setting, else one.
    #[serde(default)]
    pub comparisons: Option<u32>,
    /// What the evaluation measures the candidate for.
    #[serde(default)]
    pub purpose: Purpose,
}

fn retention_margin() -> f64 {
    0.05
}

/// `promotion`: what the run decides about its candidates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PromotionParams {
    /// Promote the best candidate that meets every requirement.
    #[serde(default)]
    pub promote: bool,
    /// The purposes a promoted candidate must have been evaluated for and
    /// met; all three when unset.
    #[serde(default)]
    pub requires: Option<Vec<Purpose>>,
    /// How far below the baseline a retention evaluation's pass rate may
    /// fall before the candidate counts as having lost it, beside a loss the
    /// plan's sign test finds significant.
    #[serde(default = "retention_margin")]
    pub retention_margin: f64,
    /// The generations the divergence alarm reads a trend over: a candidate
    /// whose target pass rate rises across them while its transfer pass
    /// rate stays flat is not promoted.
    #[serde(default = "divergence_window")]
    pub divergence_window: usize,
    /// The largest share of an evaluation's slots that the infrastructure may
    /// have left uncounted for its paired test to still decide a promotion.
    /// Unset, any uncounted slot leaves the evaluation inconclusive (the
    /// sign test's own rule); set (a run's registered infrastructure bound,
    /// such as 0.02), an evaluation within it is judged on the slots both
    /// arms counted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_unpaired_share: Option<f64>,
    /// The project capability (`capabilities/NAME.yaml`) whose acceptance
    /// criteria and retention limits a promoted candidate must also meet,
    /// each judged on its evaluations and recorded with its evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability: Option<String>,
    /// Hold every evaluation of a required purpose to an examiner-signed
    /// verdict: one measured by an unprotected plan, or by a protected plan
    /// whose verdict did not verify, leaves its candidate ineligible. A
    /// release made from customer data sets it, so that only the independent
    /// examiner's verdict releases it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_signed: bool,
}

fn divergence_window() -> usize {
    3
}

impl PromotionParams {
    /// The purposes a promoted candidate must have met.
    #[must_use]
    pub fn required(&self) -> Vec<Purpose> {
        self.requires
            .clone()
            .unwrap_or_else(|| Purpose::ALL.to_vec())
    }
}

/// The rule a paired comparison of answers decides by: the exact one-sided
/// paired sign test, as an evaluation plan's `decision` states it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedDecision {
    /// The one-sided significance level of the improvement test, in (0, 0.5).
    pub alpha: f64,
    /// The smallest pass-rate improvement that counts.
    #[serde(default)]
    pub min_difference: f64,
}

/// `evaluation.paired`: a candidate's answers to a collection of tasks
/// against the base's answers to the same tasks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedParams {
    /// The rule that decides.
    pub decision: PairedDecision,
    /// The comparisons `alpha` is divided among (the candidates of one
    /// experiment); one when unset.
    #[serde(default)]
    pub comparisons: Option<u32>,
    /// What the comparison measures the candidate for.
    #[serde(default)]
    pub purpose: Purpose,
    /// The largest share of the comparison that may be left unpaired for the
    /// release to still decide on it (the promotion's `max_unpaired_share`),
    /// stated so that the evaluation's report says whether its unpaired
    /// shares are within it. It changes no decision of the evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_unpaired_share: Option<f64>,
}

/// The purpose the evaluation stage of `operation` with `params` states:
/// `None` where it is no evaluation or its parameters do not read.
#[must_use]
pub fn purpose_of(operation: &str, params: &Value) -> Option<Purpose> {
    match operation {
        names::EVALUATION => super::params::<EvaluationParams>(params)
            .ok()
            .map(|p| p.purpose),
        names::PAIRED => super::params::<PairedParams>(params)
            .ok()
            .map(|p| p.purpose),
        _ => None,
    }
}
