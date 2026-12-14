// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training requests checked by the service
// that will run them before any card is claimed, for its clients. If your
// team needs expertise in operating fine-tuning services, you can procure
// our services by sending an email to info@swedishembedded.com.

//! A training run checked by brain before it is queued: the request a run
//! sends, with `validate_only`. brain makes every check the run makes before
//! its first step (the settings against the base and its architecture's
//! trainer, the precision, the memory the run needs on a card of the server)
//! and reads every dataset with the trainer's reader, then answers without
//! training, publishing or taking a card. A record the run would refuse is
//! refused naming the dataset and its line.
//!
//! The datasets are published to the artifact store first, as a run's are,
//! and the request is built by the same code that builds the run's, so the
//! check is of the run that would be sent.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::checks::check_request;
use super::{request, JobTarget};
use crate::endpoint::BrainEndpoints;
use crate::error::PolicyError;
use crate::policy_gradient::PolicyGradientTune;
use crate::train::{FeedbackTune, FineTune, PreferenceTune};

/// One dataset of a checked run, as the trainer read it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetCounts {
    /// Non-blank lines.
    pub records: u64,
    /// What the records train as.
    pub examples: u64,
    /// The longest example, in the base's tokens.
    pub max_tokens: u64,
    /// The supervised tokens of every example.
    pub supervised_tokens: u64,
    /// Examples that would train on nothing.
    pub examples_without_supervision: u64,
}

/// What brain answered for a run checked with `validate_only`: what the run
/// would train with. A field brain did not state is absent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainCheck {
    /// The objective (`sft`, `policy_gradient`, `preference`, `feedback`;
    /// `full_sft` for a full fine-tune).
    pub objective: String,
    /// The policy-gradient algorithm, for a policy-gradient run.
    #[serde(default)]
    pub algorithm: Option<String>,
    /// The base, as the model store names it.
    pub base: String,
    /// Optimiser steps.
    #[serde(default)]
    pub steps: Option<u64>,
    /// Records averaged into one optimiser step.
    #[serde(default)]
    pub grad_accum: Option<u64>,
    /// The training row, in tokens.
    #[serde(default)]
    pub max_block: Option<u64>,
    /// The rank of a fresh adapter; absent when one is continued.
    #[serde(default)]
    pub rank: Option<u64>,
    /// The cards the run takes.
    #[serde(default)]
    pub cards: Option<u64>,
    /// What the base is held in on a card.
    #[serde(default)]
    pub base_tier: Option<String>,
    /// How a full fine-tune's ranks split the weights, gradients and
    /// optimiser state (`replicated`, `gradients`, ...).
    #[serde(default)]
    pub sharding: Option<String>,
    /// What each trainable parameter of a full fine-tune is stored as.
    #[serde(default)]
    pub train_precision: Option<String>,
    /// What each card would be charged, in bytes.
    #[serde(default)]
    pub device_bytes: Option<u64>,
    /// How the memory a card would hold for the run adds up, in brain's words.
    #[serde(default)]
    pub footprint: Option<String>,
    /// Each dataset read, by its name in the run (`train`, `held_out`,
    /// `monitor`, `replay[0]`, ...).
    #[serde(default)]
    pub datasets: BTreeMap<String, DatasetCounts>,
}

/// Sends `params` (a run's request to `target`; `seed` picks the endpoint
/// asked first) with `validate_only` and reads brain's answer; `dir` names
/// the run in an error.
pub(super) fn checked(
    brain: &BrainEndpoints,
    dir: &Path,
    seed: u64,
    target: JobTarget<'_>,
    mut params: Value,
) -> Result<TrainCheck, PolicyError> {
    let Some(map) = params.as_object_mut() else {
        return Err(PolicyError::Train {
            dir: dir.to_path_buf(),
            reason: "a training request is an object".into(),
        });
    };
    // The run's own request, resume key and all: brain answers a check before
    // it reads a run record, and holds the settings that need a key to it.
    map.insert("validate_only".into(), Value::Bool(true));
    let answer = super::run_action(brain, dir, seed, target, &params, None, &mut |_| {})?;
    if answer["status"] != "valid" {
        return Err(PolicyError::Train {
            dir: dir.to_path_buf(),
            reason: format!("brain answered the check with no plan: {answer}"),
        });
    }
    serde_json::from_value(answer).map_err(|e| PolicyError::Train {
        dir: dir.to_path_buf(),
        reason: format!("brain's answer to the check: {e}"),
    })
}

/// Checks the supervised fine-tune `request` with brain without queuing it:
/// the datasets read as the run reads them first ([`check_request`]), then
/// the run's own request asked with `validate_only`.
///
/// # Errors
/// A dataset is refused (named by its line), a setting is refused, no
/// artifact store is configured, or brain cannot be reached.
pub fn validate_fine_tune(
    brain: &BrainEndpoints,
    request: &FineTune<'_>,
) -> Result<TrainCheck, PolicyError> {
    let block = check_request(brain, request)?.block;
    let params = request::fine_tune_params(brain, request, block)?;
    checked(
        brain,
        request.attempt_dir,
        request.seed,
        JobTarget::train("train"),
        params,
    )
}

/// Checks the policy-gradient run `request` with brain without queuing it.
///
/// # Errors
/// As [`validate_fine_tune`].
pub fn validate_policy_gradient(
    brain: &BrainEndpoints,
    request: &PolicyGradientTune<'_>,
) -> Result<TrainCheck, PolicyError> {
    let (params, _) = request::policy_gradient_params(brain, request)?;
    checked(
        brain,
        request.attempt_dir,
        request.seed,
        JobTarget::train("train"),
        params,
    )
}

/// Checks the preference run `request` with brain without queuing it.
///
/// # Errors
/// As [`validate_fine_tune`].
pub fn validate_preference(
    brain: &BrainEndpoints,
    request: &PreferenceTune<'_>,
) -> Result<TrainCheck, PolicyError> {
    let (params, _) = super::preference::preference_request(brain, request)?;
    checked(
        brain,
        request.attempt_dir,
        request.seed,
        JobTarget::train("train"),
        params,
    )
}

/// Checks the KTO run `request` with brain without queuing it.
///
/// # Errors
/// As [`validate_fine_tune`].
pub fn validate_feedback(
    brain: &BrainEndpoints,
    request: &FeedbackTune<'_>,
) -> Result<TrainCheck, PolicyError> {
    let params = super::feedback::feedback_request(brain, request)?;
    checked(
        brain,
        request.attempt_dir,
        request.seed,
        JobTarget::train("train"),
        params,
    )
}
