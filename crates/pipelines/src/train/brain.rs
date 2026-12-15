// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose training, merging
// and model export run as jobs of a shared model service, for its clients.
// If your team needs expertise in fine-tuning through a serving engine's
// API, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The trainer of every command: brain's jobs, through its API.

use std::path::Path;

use splinter_agent::CancelToken;
use splinter_model::policy_gradient::TrainedPolicyGradient;
use splinter_model::served_train::{export_served, ExportedGguf, GgufExport};
use splinter_model::train::{Trained, TrainedFeedback, TrainedPreference};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;

use super::{
    full, pairs, policy_gradient, supervised, trainer_error, ModelCheckpoint, TrainPlan, Trainer,
};

/// Trains with brain's LoRA fine-tunes (chat fine-tuning for the supervised
/// regime, preference fine-tuning for DPO), merges and exports through
/// brain's jobs.
#[derive(Clone, Copy, Debug, Default)]
pub struct BrainTrainer;

impl Trainer for BrainTrainer {
    fn holds_out_by_group(&self) -> bool {
        true
    }

    fn train(
        &self,
        ctx: &Context,
        plan: &TrainPlan,
        cancel: &CancelToken,
    ) -> Result<Trained, OrchestratorError> {
        supervised::train(ctx, plan, cancel)
    }

    fn train_preference(
        &self,
        ctx: &Context,
        plan: &TrainPlan,
        cancel: &CancelToken,
    ) -> Result<TrainedPreference, OrchestratorError> {
        pairs::train_preference(ctx, plan, cancel)
    }

    fn train_feedback(
        &self,
        ctx: &Context,
        plan: &TrainPlan,
        cancel: &CancelToken,
    ) -> Result<TrainedFeedback, OrchestratorError> {
        pairs::train_feedback(ctx, plan, cancel)
    }

    fn train_policy_gradient(
        &self,
        ctx: &Context,
        plan: &TrainPlan,
        cancel: &CancelToken,
    ) -> Result<TrainedPolicyGradient, OrchestratorError> {
        policy_gradient::train(ctx, plan, cancel)
    }

    fn train_full(
        &self,
        ctx: &Context,
        plan: &TrainPlan,
        cancel: &CancelToken,
    ) -> Result<ModelCheckpoint, OrchestratorError> {
        full::train_full(ctx, plan, cancel)
    }

    fn merge(
        &self,
        ctx: &Context,
        base: &Path,
        adapter: &Path,
        out_dir: &Path,
        cancel: &CancelToken,
    ) -> Result<ModelCheckpoint, OrchestratorError> {
        full::merge_into(ctx, base, adapter, out_dir, cancel)
    }

    fn publish_checkpoint(
        &self,
        ctx: &Context,
        dir: &Path,
    ) -> Result<splinter_core::digest::Digest, OrchestratorError> {
        splinter_model::served_train::publish_checkpoint(&ctx.brain()?, dir).map_err(trainer_error)
    }

    fn export_gguf(
        &self,
        ctx: &Context,
        request: &GgufExport,
        work_dir: &Path,
        out: &Path,
        cancel: &CancelToken,
    ) -> Result<ExportedGguf, OrchestratorError> {
        export_served(&ctx.brain()?, request, work_dir, out, Some(cancel)).map_err(trainer_error)
    }
}
