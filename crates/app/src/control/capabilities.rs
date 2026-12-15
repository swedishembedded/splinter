// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements candidate evaluations and release decisions
// generated from what a capability states, with no pipeline written by hand,
// for its clients. If your team needs expertise in evaluating and releasing
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A candidate evaluated on a capability and promoted by its requirements,
//! through the SDK's `capabilities::evaluate`, as `splinter capability
//! evaluate CAPABILITY --candidate RUN#STAGE --promote` does: its plans
//! written, its run forked and the fork started as a detached job.

use splinter_sdk::capabilities::evaluate::{
    plan_evaluation, start_evaluation, EvaluationRequest, DEFAULT_ATTEMPTS,
};
use splinter_sdk::project::{ControllerCommand, ForkedRun};
use splinter_sdk::{Config, Jobs};

use crate::sanitize::clean_line;

/// An evaluation asked from the Models or the Capabilities view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvaluateAsk {
    /// The capability.
    pub capability: String,
    /// The candidate: `RUN#STAGE`.
    pub candidate: String,
}

impl EvaluateAsk {
    /// What it does, for a notice that it failed.
    #[must_use]
    pub fn what(&self) -> String {
        format!(
            "evaluating {} on capability {}",
            self.candidate, self.capability
        )
    }

    /// The command that does it, for a read-only session.
    #[must_use]
    pub fn command(&self) -> String {
        format!(
            "`splinter capability evaluate {} --candidate '{}' --promote` evaluates it",
            self.capability, self.candidate
        )
    }
}

/// Plans `ask` in the project of `config` and starts it as a detached job
/// of `controller`: the candidate's run forked with the generated recipe,
/// the plans' seed drawn (the run's recipe states it).
pub(super) fn evaluate(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    ask: &EvaluateAsk,
) -> Result<ForkedRun, String> {
    let planned = plan_evaluation(
        config,
        &EvaluationRequest {
            capability: ask.capability.clone(),
            candidate: ask.candidate.clone(),
            agent: None,
            environment: None,
            attempts: DEFAULT_ATTEMPTS,
            seed: None,
            budget: None,
            final_collection: false,
            promote: Some(Vec::new()),
            out: None,
        },
    )
    .map_err(|e| clean_line(&e.to_string()))?;
    start_evaluation(config, jobs, controller, &planned).map_err(|e| clean_line(&e.to_string()))
}
