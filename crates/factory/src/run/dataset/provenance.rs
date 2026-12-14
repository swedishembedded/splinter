// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements faithful fine-tuning datasets built from
// verified agent trials, with every exclusion accounted for, for its
// clients. If your team needs expertise in agent training data, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What an attempt stage showed its targets beside the task (a hint, a
//! fork's guidance), which a record of them leaves out and names; and which
//! step of a trial's trace each message of its record renders.

use std::collections::BTreeSet;
use std::path::PathBuf;

use splinter_data::RecordBody;

use super::Factory;
use crate::ops::{AttemptParams, Hint};

/// The view of the tasks the stage `source` attempted.
pub(super) fn pinned_view(factory: &Factory<'_>, source: &str) -> PathBuf {
    let pin = factory
        .resolved
        .plan
        .stage(source)
        .and_then(|s| s.source("tasks"))
        .unwrap_or_default();
    factory.view(pin)
}

/// The briefs a fork correction `source` took its fork points from.
pub(super) fn fork_of(factory: &Factory<'_>, source: &str) -> Option<PathBuf> {
    let stage = factory.resolved.plan.stage(source)?;
    stage.source("continue_from")?;
    stage.source("briefs").map(|b| factory.view(b))
}

/// What the attempt stage `source` showed its targets that a record of
/// them leaves out: its hint, the guidance a fork added.
pub(super) fn withheld(factory: &Factory<'_>, source: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some((hint, _)) = hint_of(factory, source) {
        out.push(match hint {
            Hint::Solution => "hint:solution".to_owned(),
            Hint::Brief => "hint:brief".to_owned(),
        });
    }
    if fork_of(factory, source).is_some() {
        out.push("continuation".to_owned());
    }
    out
}

/// The hint the attempt stage `source` showed, and the view of its briefs.
pub(super) fn hint_of(factory: &Factory<'_>, source: &str) -> Option<(Hint, Option<PathBuf>)> {
    let stage = factory.resolved.plan.stage(source)?;
    let hint = stage.params::<AttemptParams>().ok()?.hint?;
    Some((hint, stage.source("briefs").map(|b| factory.view(b))))
}

/// What each agent step of a trace did, to find the step a record's
/// assistant message renders: its id, the ids of the calls it made as a
/// record names them (scoped to the step), and what it said.
#[derive(Clone, Debug, Default)]
pub(super) struct StepIndex(Vec<(u64, BTreeSet<String>, String)>);

impl StepIndex {
    /// The agent steps of `trajectory`.
    pub(super) fn of(trajectory: &atif::Trajectory) -> Self {
        Self(
            trajectory
                .steps
                .iter()
                .filter(|s| matches!(s.source, atif::StepOrigin::Agent))
                .map(|s| {
                    let calls = s
                        .tool_calls
                        .iter()
                        .flatten()
                        .map(|c| splinter_data::scoped_call_id(s.step_id, &c.tool_call_id))
                        .collect();
                    let said = match &s.message {
                        atif::MessageBody::Text(text) => text.trim().to_owned(),
                        atif::MessageBody::Segments(parts) => parts
                            .iter()
                            .filter_map(|p| match p {
                                atif::ContentSegment::Text { text } => Some(text.as_str()),
                                atif::ContentSegment::Image { .. } => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                            .trim()
                            .to_owned(),
                    };
                    (s.step_id, calls, said)
                })
                .collect(),
        )
    }

    /// For each message of `body`, the step it renders: an assistant message
    /// that makes calls, the agent step that made exactly those calls; one
    /// that makes none, the last agent step that said the same and made
    /// none. `None` for every other message and where nothing matches.
    pub(super) fn steps_of(&self, body: &RecordBody) -> Vec<Option<u64>> {
        let RecordBody::Chat { messages, .. } = body else {
            return Vec::new();
        };
        messages
            .iter()
            .map(|m| {
                if m.role != "assistant" {
                    return None;
                }
                let calls: BTreeSet<String> =
                    m.tool_calls.iter().filter_map(|c| c.id.clone()).collect();
                if calls.is_empty() && !m.tool_calls.is_empty() {
                    return None;
                }
                let said = m.content.trim();
                let found = if calls.is_empty() {
                    self.0
                        .iter()
                        .rev()
                        .find(|(_, made, text)| made.is_empty() && text == said)
                } else {
                    self.0.iter().find(|(_, made, _)| *made == calls)
                };
                found.map(|(id, _, _)| *id)
            })
            .collect()
    }
}
