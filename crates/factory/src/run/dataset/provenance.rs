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
use std::path::{Path, PathBuf};

use splinter_data::RecordBody;

use crate::ops::{AttemptParams, Hint};
use crate::plan::Plan;

/// A run's plan and directory: what a trial's provenance is read from,
/// whether a dataset stage projects it or a preview does.
#[derive(Clone, Copy)]
pub(crate) struct RunPlan<'a> {
    pub(crate) plan: &'a Plan,
    pub(crate) run: &'a Path,
}

impl RunPlan<'_> {
    /// The readable view of the stage `key`.
    fn view(&self, key: &str) -> PathBuf {
        self.run.join(key)
    }

    /// The view of the tasks the stage `source` attempted.
    pub(crate) fn pinned_view(&self, source: &str) -> PathBuf {
        let pin = self
            .plan
            .stage(source)
            .and_then(|s| s.source("tasks"))
            .unwrap_or_default();
        self.view(pin)
    }

    /// The briefs a fork correction `source` took its fork points from.
    pub(crate) fn fork_of(&self, source: &str) -> Option<PathBuf> {
        let stage = self.plan.stage(source)?;
        stage.source("continue_from")?;
        stage.source("briefs").map(|b| self.view(b))
    }

    /// What the attempt stage `source` showed its targets that a record of
    /// them leaves out: its hint, the guidance a fork added.
    pub(crate) fn withheld(&self, source: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some((hint, _)) = self.hint_of(source) {
            out.push(match hint {
                Hint::Solution => "hint:solution".to_owned(),
                Hint::Brief => "hint:brief".to_owned(),
            });
        }
        if self.fork_of(source).is_some() {
            out.push("continuation".to_owned());
        }
        out
    }

    /// The hint the attempt stage `source` showed, and the view of its
    /// briefs.
    pub(crate) fn hint_of(&self, source: &str) -> Option<(Hint, Option<PathBuf>)> {
        let stage = self.plan.stage(source)?;
        let hint = stage.params::<AttemptParams>().ok()?.hint?;
        Some((hint, stage.source("briefs").map(|b| self.view(b))))
    }
}

/// What each agent step of a trace did, to find the step a record's
/// assistant message renders: its id, the ids of the calls it made as a
/// record names them (scoped to the step), and what it said.
#[derive(Clone, Debug, Default)]
pub(crate) struct StepIndex(Vec<(u64, BTreeSet<String>, String)>);

impl StepIndex {
    /// The agent steps of `trajectory`.
    pub(crate) fn of(trajectory: &atif::Trajectory) -> Self {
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
    pub(crate) fn steps_of(&self, body: &RecordBody) -> Vec<Option<u64>> {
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

    /// For each message of `body`, the step it renders, tool results
    /// included: a result belongs to the step whose call it answers, and an
    /// assistant message that [`Self::steps_of`] cannot place belongs to the
    /// step its calls' ids name.
    pub(crate) fn message_steps(&self, body: &RecordBody) -> Vec<Option<u64>> {
        let RecordBody::Chat { messages, .. } = body else {
            return Vec::new();
        };
        self.steps_of(body)
            .into_iter()
            .zip(messages)
            .map(|(step, m)| {
                step.or_else(|| match m.role.as_str() {
                    "tool" => m.tool_call_id.as_deref().and_then(splinter_data::call_step),
                    "assistant" => {
                        let steps: BTreeSet<Option<u64>> = m
                            .tool_calls
                            .iter()
                            .map(|c| c.id.as_deref().and_then(splinter_data::call_step))
                            .collect();
                        match steps.into_iter().collect::<Vec<_>>().as_slice() {
                            [Some(step)] => Some(*step),
                            _ => None,
                        }
                    }
                    _ => None,
                })
            })
            .collect()
    }
}
