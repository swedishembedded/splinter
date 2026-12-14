// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent training data corrected where the
// agent went wrong, for its clients. If your team needs expertise in
// learning from failed agent trajectories, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Trajectory derivatives the workbench asks for: the slot a run names a
//! trial by, and corrections of chosen trials (`derive::corrections`), the
//! derived run carried out as a detached controller job.

use std::path::Path;

use splinter_sdk::factory::derive::{self, CorrectionRequest};
use splinter_sdk::project::{self, ControllerCommand, Detached};
use splinter_sdk::query;
use splinter_sdk::{Config, Splinter};

use super::CorrectionAsk;
use crate::model::TrialKey;

/// The slot (`pass/task/index`) the run in `dir` names `trial` by: the key
/// holds no pass, so the trial is found among its task's.
///
/// # Errors
/// The stage cannot be read, or holds no such trial.
pub(super) fn slot_of(dir: &Path, trial: &TrialKey) -> Result<String, String> {
    let filter: query::TrialFilter = format!("task={}", trial.task)
        .parse()
        .map_err(|e: query::FilterError| e.to_string())?;
    let page = query::Page::new(0, query::MAX_PAGE_SIZE).map_err(|e| e.to_string())?;
    query::trials(dir, &trial.stage, page, &filter)
        .map_err(|e| e.to_string())?
        .items
        .into_iter()
        .map(|t| t.trial)
        .find(|t| t.slot.slot == trial.slot && t.attempt == trial.attempt)
        .map(|t| t.slot.to_string())
        .ok_or_else(|| format!("no trial {} in {}", trial.label(), trial.stage))
}

/// Corrects the trials `ask` names in a fork of the run in `dir` written to
/// `out`, its continuations' seed `seed`, and carries the fork out as a
/// detached job of `controller`.
///
/// # Errors
/// A trial is not its task's last failed attempt, the derived recipe does
/// not resolve, or the job cannot be submitted.
pub(super) fn correct(
    splinter: &Splinter,
    controller: &ControllerCommand,
    dir: &Path,
    out: &Path,
    ask: &CorrectionAsk,
    seed: u64,
) -> Result<Detached, String> {
    let config: &Config = splinter.runtime().config();
    let slots = ask
        .trials
        .iter()
        .map(|t| slot_of(dir, t))
        .collect::<Result<Vec<_>, _>>()?;
    let request = CorrectionRequest {
        stage: ask.stage.clone(),
        slots,
        teacher: ask.teacher.clone(),
        instruction: ask.instruction.clone(),
        output_schema: ask.output_schema.clone(),
        model: None,
        seed,
        counterfactual: None,
    };
    let jobs = splinter.jobs();
    let mut detached = None;
    derive::corrections(
        dir,
        out,
        &request,
        |repository, text, bound| {
            splinter_sdk::factory::resolve_text(config, repository, text, bound)
                .map_err(|e| e.to_string())
        },
        |resolved, out| {
            detached = Some(
                project::detach(config, &jobs, controller, resolved, out, None)
                    .map_err(|e| e.to_string())?,
            );
            Ok(())
        },
    )
    .map_err(|e| e.to_string())?;
    detached.ok_or_else(|| "the derived run was not carried out".to_owned())
}
