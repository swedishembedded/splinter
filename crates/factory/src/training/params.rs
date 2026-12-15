// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning pipelines whose interrupted
// runs resume and whose finished candidates are served automatically, for
// its clients. If your team needs expertise in model training
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The parameters a recipe gives the brain trainer: the LoRA settings, the
//! full fine-tune's and the policy-gradient objective's.

use splinter_model::policy_gradient::{
    Algorithm, Behaviour, LossAggregation, PolicyGradientOptions, Reference,
};

use super::TrainError;

/// The LoRA parameters brain's fine-tune takes, from a recipe's `params`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoraParams {
    /// Optimizer steps.
    pub steps: u32,
    /// The adapter's rank.
    pub rank: u32,
    /// LoRA alpha (default: twice the rank).
    #[serde(default)]
    pub alpha: Option<f32>,
    /// Records per optimizer step.
    #[serde(default = "one")]
    pub grad_accum: u32,
    /// The peak learning rate (brain's default when absent).
    #[serde(default)]
    pub learning_rate: Option<f32>,
    /// AdamW weight decay.
    #[serde(default)]
    pub weight_decay: f32,
    /// The longest training row in tokens.
    #[serde(default)]
    pub max_block: Option<u32>,
    /// How the frozen base is held while the adapter trains (`fp32`, brain's
    /// default; `bf16`, `int8`, `nf4`, `fp8` to fit a larger base on a card;
    /// a CPU backend trains `fp32` only).
    #[serde(default)]
    pub base_precision: Option<String>,
    /// For pairs: the pair loss (`dpo`, `ipo`, `simpo`, `orpo`; `dpo` when
    /// absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<String>,
    /// For pairs: the loss's beta (brain's default for the loss when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f32>,
    /// For pairs: the weight of the chosen answer's likelihood beside the
    /// pair loss, which keeps what supervised training taught (0 when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll_weight: Option<f32>,
    /// For pairs, SimPO only: the target margin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f32>,
    /// For rollouts: where the importance ratio's behaviour log-probabilities come from
    /// (`recorded`, the default, or `start`: the policy the run starts from, exact only when the
    /// rollouts were sampled from it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behaviour: Option<String>,
    /// For rollouts: the settings of the policy-gradient objective beyond the behaviour source (brain's
    /// defaults where unnamed, which the run's training record states).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_gradient: Option<PolicyGradientParams>,
    /// Steps between evaluations of the validation records, which then
    /// pick the step the adapter is exported at; 0 evaluates nothing and
    /// exports the last step.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub eval_every: u32,
    /// Evaluations without improvement before the run stops; 0 runs the
    /// whole budget (the best evaluation is exported either way).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub patience: u32,
    /// Optimiser steps between the saved states an interrupted supervised
    /// run continues from (brain's interval when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_every: Option<u32>,
}

/// The parameters brain's full fine-tune (`full_train`) takes, from a
/// recipe's `params` with `method: full`: every weight is trained, so there
/// is no rank, alpha or base precision, and a setting a full fine-tune does
/// not take is refused by name.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct FullParams {
    /// Optimizer steps.
    pub steps: u32,
    /// Records per optimizer step.
    #[serde(default = "one")]
    pub grad_accum: u32,
    /// The peak learning rate (brain's full fine-tune default when absent).
    #[serde(default)]
    pub learning_rate: Option<f32>,
    /// AdamW weight decay.
    #[serde(default)]
    pub weight_decay: f32,
    /// The longest training row in tokens (the longest record when absent).
    #[serde(default)]
    pub max_block: Option<u32>,
    /// What each trainable parameter, its gradient and its optimiser state
    /// are stored as, in brain's `key=value,...` form (`state=int8,sr=on`);
    /// fp32 everywhere when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_precision: Option<String>,
    /// Optimiser steps between the saved states an interrupted run
    /// continues from (brain's interval when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_every: Option<u32>,
}

fn one() -> u32 {
    1
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// The policy-gradient settings a recipe names under `params.policy_gradient`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyGradientParams {
    /// `grpo`, `dr-grpo`, `dapo` or `rloo`: the algorithm whose settings are the run's defaults.
    #[serde(default)]
    pub algorithm: Option<String>,
    /// Half-width of the clip band of the importance ratio.
    #[serde(default)]
    pub clip_eps: Option<f32>,
    /// The upper edge of the band when wider than the lower one (clip-higher).
    #[serde(default)]
    pub clip_eps_high: Option<f32>,
    /// Coefficient of the KL term to the reference policy.
    #[serde(default)]
    pub kl_beta: Option<f32>,
    /// The policy the KL term keeps the adapter close to: `base` (the frozen base alone) or `start` (the adapter the
    /// run starts from, which a run that continues a champion wants).
    #[serde(default)]
    pub reference: Option<String>,
    /// `seq-mean` or `token-sum`.
    #[serde(default)]
    pub loss_agg: Option<String>,
    /// Skip an optimiser step whose mean KL to the reference exceeds this.
    #[serde(default)]
    pub max_step_kl: Option<f32>,
    /// The temperature the rollouts were sampled at.
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// The options brain's policy-gradient job is given: the behaviour source and whatever `params.policy_gradient` names.
pub(super) fn policy_gradient_options(
    params: &LoraParams,
) -> Result<PolicyGradientOptions, TrainError> {
    let named = params.policy_gradient.clone().unwrap_or_default();
    Ok(PolicyGradientOptions {
        behaviour: params
            .behaviour
            .as_deref()
            .map(str::parse::<Behaviour>)
            .transpose()
            .map_err(TrainError)?,
        algorithm: named
            .algorithm
            .as_deref()
            .map(str::parse::<Algorithm>)
            .transpose()
            .map_err(TrainError)?,
        clip_eps: named.clip_eps,
        clip_eps_high: named.clip_eps_high,
        kl_beta: named.kl_beta,
        reference: named
            .reference
            .as_deref()
            .map(str::parse::<Reference>)
            .transpose()
            .map_err(TrainError)?,
        loss_agg: named
            .loss_agg
            .as_deref()
            .map(str::parse::<LossAggregation>)
            .transpose()
            .map_err(TrainError)?,
        max_step_kl: named.max_step_kl,
        temperature: named.temperature,
        ..PolicyGradientOptions::default()
    })
}
