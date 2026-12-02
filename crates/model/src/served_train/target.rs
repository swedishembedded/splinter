// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that train any model a
// serving engine offers, language or vision, through one job API, for its
// clients. If your team needs expertise in model-agnostic training
// orchestration, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What a served training job runs: a served model and one of its actions.

/// The model the training actions of brain's language models belong to.
pub const TRAIN_MODEL: &str = "brain/train";

/// What a job runs: one action of one served model. brain's language-model
/// trainers are `brain/train`'s actions ([`JobTarget::train`]); a model with
/// its own trainer (a detector, a text recognizer) is named by its own id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobTarget<'a> {
    /// The served model's id (`brain/train`, `brain/textrec`).
    pub model: &'a str,
    /// The action (`train`, `finetune`, `full_train`).
    pub action: &'a str,
}

impl<'a> JobTarget<'a> {
    /// `brain/train`'s `action`.
    #[must_use]
    pub const fn train(action: &'a str) -> JobTarget<'a> {
        JobTarget {
            model: TRAIN_MODEL,
            action,
        }
    }
}
