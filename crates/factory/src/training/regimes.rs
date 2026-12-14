// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning pipelines whose runs are checked
// by the training service exactly as they will be sent, for its clients. If
// your team needs expertise in model training infrastructure, you can procure
// our services by sending an email to info@swedishembedded.com.

//! A variant's request as brain's training regimes take it: the supervised
//! fine-tune, the preference and feedback objectives and the policy gradient,
//! chosen by the dataset's objective. A run trains it and a check asks brain
//! about it with `validate_only`; both build it here, so what is checked is
//! what would be sent.

use std::path::Path;

use serde_json::Value;
use splinter_model::policy_gradient::PolicyGradientTune;
use splinter_model::served_train::DEFAULT_DPO_BETA;
use splinter_model::train::{BasePrecision, FeedbackTune, FineTune, PairLoss, PreferenceTune};

use super::monitoring::Monitoring;
use super::params::policy_gradient_options;
use super::{error, LoraParams, TrainError, TrainRequest};

/// A variant as one of brain's regimes takes it.
pub(super) enum Regime<'r> {
    /// A supervised fine-tune (chat or raw-text records), with why
    /// monitoring was left out when it was.
    Supervised {
        tune: FineTune<'r>,
        monitoring_skipped: Option<String>,
        held_out_is_train: bool,
    },
    /// Preference optimisation on pairs.
    Preference(PreferenceTune<'r>),
    /// KTO on judged completions, with how many of each class.
    Feedback {
        tune: FeedbackTune<'r>,
        desirable: usize,
        undesirable: usize,
    },
    /// The clipped policy gradient on rollout records.
    PolicyGradient(PolicyGradientTune<'r>),
}

/// What the base is held in while the adapter trains.
pub(super) fn precision(params: &LoraParams) -> Result<BasePrecision, TrainError> {
    match &params.base_precision {
        Some(text) => text
            .parse::<BasePrecision>()
            .map_err(|e| TrainError(format!("lora params: base_precision: {e}"))),
        None => Ok(BasePrecision::default()),
    }
}

/// The held-out records of `request`: its validation file, else its
/// training file when it held none out.
fn held_out<'r>(request: &TrainRequest<'r>) -> &'r Path {
    let empty = std::fs::metadata(request.validation)
        .map(|m| m.len() == 0)
        .unwrap_or(true);
    if empty {
        request.train
    } else {
        request.validation
    }
}

/// The regime `request` trains by under `params`, over the base in
/// `model_dir`.
///
/// # Errors
/// Replay asked of a dataset that is not chat, an objective no LoRA regime
/// trains, a parameter or a feedback record refused.
pub(super) fn regime<'r>(
    request: &TrainRequest<'r>,
    params: &'r LoraParams,
    model_dir: &'r Path,
) -> Result<Regime<'r>, TrainError> {
    if !request.replay.is_empty() && request.objective != "sft" {
        return Err(TrainError(format!(
            "brain trainer: replay rehearses chat records; a {} dataset trains without it{}",
            request.objective,
            if request.objective == "cpt" {
                " (a run trains one kind of record, and a text is not a conversation)"
            } else {
                ""
            }
        )));
    }
    let alpha = params.alpha.unwrap_or(2.0 * params.rank as f32);
    match request.objective {
        // Continued pretraining trains by the supervised regime: brain's
        // trainer reads a dataset of raw-text records as it reads chat.
        "sft" | "cpt" => supervised(request, params, model_dir, alpha),
        "preference" => Ok(Regime::Preference(PreferenceTune {
            model_dir,
            train: request.train,
            held_out: held_out(request),
            attempt_dir: request.out,
            steps: params.steps,
            rank: params.rank,
            alpha,
            beta: params.beta.unwrap_or(DEFAULT_DPO_BETA),
            nll_weight: params.nll_weight.unwrap_or(0.0),
            loss: params
                .loss
                .as_deref()
                .map(str::parse::<PairLoss>)
                .transpose()
                .map_err(TrainError)?
                .unwrap_or_default(),
            gamma: params.gamma,
            grad_accum: params.grad_accum,
            learning_rate: params.learning_rate,
            seed: request.seed,
            continue_from: request.start,
            cancel: None,
        })),
        "feedback" => feedback(request, params, model_dir, alpha),
        // Self-distillation records are rollout records with a teacher
        // context, trained by the same objective.
        "policy-gradient" | "distill" => Ok(Regime::PolicyGradient(PolicyGradientTune {
            model_dir,
            train: request.train,
            attempt_dir: request.out,
            steps: params.steps,
            rank: params.rank,
            alpha,
            weight_decay: params.weight_decay,
            grad_accum: params.grad_accum,
            continue_from: request.start,
            cancel: None,
            base: precision(params)?,
            learning_rate: params.learning_rate,
            seed: request.seed,
            max_block: params.max_block,
            thinking: request.thinking,
            pack_answers: true,
            options: policy_gradient_options(params)?,
        })),
        other => Err(TrainError(format!(
            "brain trainer: a {other} dataset has no LoRA regime here"
        ))),
    }
}

fn supervised<'r>(
    request: &TrainRequest<'r>,
    params: &'r LoraParams,
    model_dir: &'r Path,
    alpha: f32,
) -> Result<Regime<'r>, TrainError> {
    let validation_records = std::fs::read_to_string(request.validation)
        .map(|text| text.lines().filter(|line| !line.trim().is_empty()).count())
        .map_err(|e| {
            TrainError(format!(
                "brain trainer: cannot read the validation records {}: {e}",
                request.validation.display()
            ))
        })?;
    let validation_empty = validation_records == 0;
    let monitoring = Monitoring::of(params, validation_records);
    let tune = FineTune {
        model_dir,
        train: request.train,
        held_out: if validation_empty {
            request.train
        } else {
            request.validation
        },
        held_out_text: None,
        // The validation records are what the best step is chosen on
        // (and what the held-out scores are read over).
        monitor: (params.eval_every > 0 && !validation_empty).then_some(request.validation),
        eval_every: monitoring.eval_every,
        patience: monitoring.patience,
        attempt_dir: request.out,
        steps: params.steps,
        rank: params.rank,
        alpha,
        replay: request.replay,
        replay_share: request.replay_share,
        weighted_replay: &[],
        grad_accum: params.grad_accum,
        // A named start is continued here as in every other regime: the
        // stage's identity already names it.
        continue_from: request.start,
        cancel: None,
        base: precision(params)?,
        learning_rate: params.learning_rate,
        weight_decay: params.weight_decay,
        seed: request.seed,
        max_block: params.max_block,
        thinking: request.thinking,
        pack_answers: true,
        on_step: None,
        keep_evaluations: None,
        resume_key: Some(request.resume_key),
        checkpoint_every: params.checkpoint_every,
    };
    Ok(Regime::Supervised {
        tune,
        monitoring_skipped: monitoring.skipped,
        held_out_is_train: validation_empty,
    })
}

/// KTO on the dataset's judged completions, the smaller class weighed up so
/// both weigh the same in all.
fn feedback<'r>(
    request: &TrainRequest<'r>,
    params: &'r LoraParams,
    model_dir: &'r Path,
    alpha: f32,
) -> Result<Regime<'r>, TrainError> {
    let text = std::fs::read_to_string(request.train).map_err(error)?;
    let (mut desirable, mut undesirable) = (0usize, 0usize);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let record: Value = serde_json::from_str(line).map_err(error)?;
        match record.get("desirable").and_then(Value::as_bool) {
            Some(true) => desirable += 1,
            Some(false) => undesirable += 1,
            None => {
                return Err(TrainError(
                    "a feedback record says not whether it is desirable".into(),
                ))
            }
        }
    }
    let balance = splinter_data::FeedbackBalance::of(desirable, undesirable);
    Ok(Regime::Feedback {
        tune: FeedbackTune {
            model_dir,
            train: request.train,
            attempt_dir: request.out,
            steps: params.steps,
            rank: params.rank,
            alpha,
            beta: None,
            desirable_weight: balance.desirable_weight as f32,
            undesirable_weight: balance.undesirable_weight as f32,
            grad_accum: params.grad_accum,
            learning_rate: params.learning_rate,
            seed: request.seed,
            continue_from: request.start,
            cancel: None,
        },
        desirable,
        undesirable,
    })
}
