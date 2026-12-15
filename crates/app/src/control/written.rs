// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The message of a corrected action or the calls of a replaced one, written
//! in the editor over the recorded message and checked as the SDK checks a
//! counterfactual (`check_derive`); saving makes the counterfactual and
//! starts its run as a detached job, as `splinter trajectories transform
//! --message FILE` does.

use std::path::Path;

use serde_yaml::{Mapping, Value as Yaml};
use splinter_sdk::counterfactuals::{
    self, CounterfactualRequest, Transformation, TransformationKind,
};
use splinter_sdk::jobs::Jobs;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::trajectories::{NewCall, NewMessage};
use splinter_sdk::Config;

use super::counterfactual::{name, start};
use super::Outcome;
use crate::document::DocumentKind;
use crate::model::TrialKey;
use crate::sanitize::{clean, clean_line};

/// What a form of [`DocumentKind::Written`] holds.
struct Written<'a> {
    trial: &'a TrialKey,
    step: u64,
    kind: TransformationKind,
    reason: &'a str,
}

fn written(kind: &DocumentKind) -> Result<Written<'_>, String> {
    match kind {
        DocumentKind::Written {
            trial,
            step,
            kind,
            reason,
        } => Ok(Written {
            trial,
            step: *step,
            kind: *kind,
            reason,
        }),
        other => Err(format!("{} is not a written message", other.title())),
    }
}

/// The document the editor starts from: the recorded message of the step
/// (correct-action), or its calls (replace-tool-call), unanswered.
pub(super) fn starter(
    root: &Path,
    trial: &TrialKey,
    step: u64,
    kind: TransformationKind,
) -> Result<String, String> {
    let message = super::refine::recorded_message(root, trial, step)?;
    let problem = |e: serde_yaml::Error| clean_line(&e.to_string());
    let mut calls = Vec::new();
    for call in &message.tool_calls {
        let mut written = Mapping::new();
        written.insert("name".into(), call.name.clone().into());
        written.insert(
            "arguments".into(),
            serde_yaml::to_value(&call.arguments).map_err(problem)?,
        );
        calls.push(Yaml::Mapping(written));
    }
    let document = match kind {
        TransformationKind::CorrectAction => {
            let mut written = Mapping::new();
            written.insert("role".into(), message.role.into());
            written.insert("content".into(), message.content.into());
            written.insert("tool_calls".into(), Yaml::Sequence(calls));
            Yaml::Mapping(written)
        }
        TransformationKind::ReplaceToolCall => Yaml::Sequence(calls),
        other => return Err(format!("{other} writes no message")),
    };
    serde_yaml::to_string(&document)
        .map(|t| clean(&t))
        .map_err(problem)
}

/// The counterfactual the form's `text` asks for.
fn request(
    config: &Config,
    kind: &DocumentKind,
    text: &str,
) -> Result<CounterfactualRequest, String> {
    let w = written(kind)?;
    let at = w.step;
    let transformation = match w.kind {
        TransformationKind::CorrectAction => serde_yaml::from_str::<NewMessage>(text)
            .map(|message| Transformation::CorrectAction { at, message })
            .map_err(|e| format!("the message does not read: {e}"))?,
        TransformationKind::ReplaceToolCall => serde_yaml::from_str::<Vec<NewCall>>(text)
            .map(|calls| Transformation::ReplaceToolCall { at, calls })
            .map_err(|e| format!("the calls do not read: {e}"))?,
        other => return Err(format!("{other} writes no message")),
    };
    Ok(CounterfactualRequest {
        trial: name(&config.working_dir, w.trial)?,
        transformation,
        reason: w.reason.to_owned(),
        author: config.jobs.owner.clone(),
        proposal: None,
    })
}

/// Every problem with `text` as the counterfactual it asks for, as the SDK
/// finds them, or what saving it does.
pub(super) fn check(
    config: &Config,
    kind: &DocumentKind,
    text: &str,
) -> (Vec<String>, Vec<String>) {
    let checked = request(config, kind, text).and_then(|request| {
        counterfactuals::check_derive(&config.working_dir, &request)
            .map(|()| request)
            .map_err(|e| e.to_string())
    });
    match checked {
        Ok(request) => {
            (
                Vec::new(),
                vec![
                format!(
                    "makes a {} of {} at step {} and starts its run as a detached job:",
                    request.transformation.kind(),
                    clean_line(&request.trial.slot),
                    request.transformation.steps().first().copied().unwrap_or_default()
                ),
                "the kept steps run again, the agent goes on, the task's verifier grades the end"
                    .into(),
                "the recorded trajectory is unchanged".into(),
            ],
            )
        }
        Err(why) => (vec![clean_line(&why)], Vec::new()),
    }
}

/// Makes the counterfactual `text` asks for and starts its run as a
/// detached job of `controller`.
pub(super) fn start_written(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    kind: &DocumentKind,
    text: &str,
) -> Result<Outcome, String> {
    let request = request(config, kind, text)?;
    let notice = start(config, jobs, controller, &request, None)?;
    Ok(Outcome::DocumentSaved {
        kind: kind.clone(),
        notice,
    })
}
