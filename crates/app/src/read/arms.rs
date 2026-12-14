// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations whose every graded
// attempt can be opened and read, for its clients. If your team needs
// expertise in auditable machine-learning evaluation, you can procure our
// services by sending an email to info@swedishembedded.com.

//! An evaluation's arms, read from the products its result names: an arm
//! is committed to the run's product store and never viewed in the run, so
//! a stage key `EVAL/_arms/SIDE` is read through `query::arm_trials` and
//! `query::arm_trial`, sealed refused by them.

use std::path::Path;

use splinter_sdk::query;

use super::ConversationPage;
use crate::model::{RunId, TrialKey, TrialRow};
use crate::sanitize::clean_line;

/// The evaluation and side an evaluation arm's stage key names
/// (`EVAL/_arms/baseline` or `EVAL/_arms/candidate`).
pub(crate) fn arm_of(stage: &str) -> Option<(&str, query::ArmSide)> {
    let (evaluation, side) = stage.rsplit_once("/_arms/")?;
    let side = match side {
        "baseline" => query::ArmSide::Baseline,
        "candidate" => query::ArmSide::Candidate,
        _ => return None,
    };
    Some((evaluation, side))
}

/// The trials of the arm `side` of the evaluation `evaluation` of
/// `run`, read from the product its result names, as `stage` names
/// them.
pub(super) fn trials(
    dir: &Path,
    run: &RunId,
    stage: &str,
    evaluation: &str,
    side: query::ArmSide,
) -> Result<Vec<TrialRow>, String> {
    let mut rows = Vec::new();
    let mut offset = 0;
    for _ in 0..super::remote::MAX_PAGES {
        let page = query::Page::new(offset, query::MAX_PAGE_SIZE).map_err(|e| e.to_string())?;
        let read = query::arm_trials(dir, evaluation, side, page, &query::TrialFilter::default())
            .map_err(|e| e.to_string())?;
        rows.extend(
            read.trials
                .items
                .into_iter()
                .map(|t| super::trial_row(run, stage, t.trial)),
        );
        match read.trials.next {
            Some(next) => offset = next,
            None => break,
        }
    }
    Ok(rows)
}

/// Steps `from..from + limit` of the conversation of an arm's trial.
pub(super) fn conversation(
    dir: &Path,
    key: &TrialKey,
    evaluation: &str,
    side: query::ArmSide,
    from: usize,
    limit: usize,
) -> Result<ConversationPage, String> {
    let slot = query::arm_trials(
        dir,
        evaluation,
        side,
        query::Page::new(0, query::MAX_PAGE_SIZE).map_err(|e| e.to_string())?,
        &format!("task={}", key.task)
            .parse()
            .map_err(|e: query::FilterError| e.to_string())?,
    )
    .map_err(|e| e.to_string())?
    .trials
    .items
    .into_iter()
    .map(|t| t.trial)
    .find(|t| t.slot.pass == key.pass && t.slot.slot == key.slot && t.attempt == key.attempt)
    .map(|t| t.slot.to_string())
    .ok_or_else(|| {
        format!(
            "no trial {} in {}",
            clean_line(&key.label()),
            clean_line(&key.stage)
        )
    })?;
    let size = u64::try_from(limit.clamp(1, 1000)).unwrap_or(query::MAX_PAGE_SIZE);
    let first = u64::try_from(from).unwrap_or(u64::MAX);
    let detail = query::arm_trial(
        dir,
        evaluation,
        side,
        &slot,
        Some(key.attempt),
        query::Page::new(first, size).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let trace = detail.trace.ok_or_else(|| {
        detail.trace_unreadable.map_or_else(
            || "the trial recorded no trajectory".to_owned(),
            |why| clean_line(&why),
        )
    })?;
    let offset = usize::try_from(trace.steps.offset).unwrap_or(usize::MAX);
    Ok(ConversationPage {
        total: usize::try_from(trace.steps.total).unwrap_or(usize::MAX),
        steps: trace
            .steps
            .items
            .into_iter()
            .enumerate()
            .map(|(i, s)| super::remote::step(offset + i, s))
            .collect(),
    })
}
