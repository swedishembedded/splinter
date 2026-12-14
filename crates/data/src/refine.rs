// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training records a person refines message
// by message without losing what the agent really did, for its clients. If
// your team needs expertise in curating agent trajectories for fine-tuning,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! A chat record refined by a person: each message's disposition, and
//! messages replaced or added, applied to the record a projection made; and
//! the structural check every refined record passes before it trains.
//!
//! A disposition names a step of the trajectory the record renders (its
//! ATIF `step_id`); the caller says which step each message of the record
//! renders. It decides the step's messages as follows:
//!
//! | Disposition | Training context | Training loss |
//! |---|---|---|
//! | `supervise` | included | included |
//! | `context-only` | included | excluded |
//! | `omit` | excluded | excluded |
//!
//! Supervision applies only to an assistant action without images (the one
//! thing a supervised objective trains on); asking it of another message is
//! refused with the reason. Omitting an action takes the tool results that
//! answered it with it. A step no message of the record renders (a system
//! step the projection replaces, a step the projection left out) is listed,
//! not refused: it is not in the record either way.
//!
//! An edit replaces the messages of an agent step, or adds a message after
//! a step's last message. Its tool calls carry their results, written as
//! `tool` messages after it; a call is named `edit<N>-<M>` (edit N, call M),
//! unique in the record. An added assistant message is supervised, an added
//! user message is context.
//!
//! [`structural_problems`] checks a chat record as a whole: the system turn
//! only first; the request before any action; every tool result answering a
//! call of the action before it, once; every call answered before the next
//! turn (the record's last message may end on calls, as a packed record
//! does); call ids unique; every tool called declared; only assistant
//! messages supervised, and at least one.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::chat::{WireFunction, WireMessage, WireToolCall};

use crate::render::message;
use crate::RecordBody;

/// What a person decided about a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Disposition {
    /// In the context and in the loss.
    Supervise,
    /// In the context, out of the loss.
    ContextOnly,
    /// Out of both.
    Omit,
}

impl Disposition {
    /// The disposition as an annotation writes it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supervise => "supervise",
            Self::ContextOnly => "context-only",
            Self::Omit => "omit",
        }
    }
}

/// A tool call of a message a person wrote, with the result it is shown.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewCall {
    /// The tool called.
    pub name: String,
    /// Its arguments.
    pub arguments: Value,
    /// The result the call is answered with; a call without one leaves the
    /// record without a result for it, which the structural check refuses.
    #[serde(default)]
    pub result: Option<String>,
}

/// A message a person wrote into a refined trajectory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewMessage {
    /// `assistant` or `user`.
    pub role: String,
    /// Its text.
    #[serde(default)]
    pub content: String,
    /// Its tool calls (an assistant message's only).
    #[serde(default)]
    pub tool_calls: Vec<NewCall>,
}

/// A message replaced or added.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edit {
    /// The messages of the agent step `step` replaced by `message`.
    Replace {
        /// The step replaced.
        step: u64,
        /// What takes its place.
        message: NewMessage,
    },
    /// `message` added after the last message of the step `after`.
    Insert {
        /// The step it follows.
        after: u64,
        /// The message added.
        message: NewMessage,
    },
}

impl Edit {
    /// The step the edit names.
    #[must_use]
    pub fn step(&self) -> u64 {
        match self {
            Self::Replace { step, .. } => *step,
            Self::Insert { after, .. } => *after,
        }
    }

    /// The message it writes.
    #[must_use]
    pub fn message(&self) -> &NewMessage {
        match self {
            Self::Replace { message, .. } | Self::Insert { message, .. } => message,
        }
    }
}

/// Everything a person decided about one record.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refinement {
    /// Each step's disposition; a step not named keeps the projection's
    /// own decision.
    #[serde(default)]
    pub dispositions: BTreeMap<u64, Disposition>,
    /// Messages replaced or added, applied in order.
    #[serde(default)]
    pub edits: Vec<Edit>,
}

impl Refinement {
    /// Whether it decides nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dispositions.is_empty() && self.edits.is_empty()
    }
}

/// Where a message of a refined record came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// It renders this step of the trajectory.
    Step(u64),
    /// A person wrote it: this edit of the refinement.
    Edit(usize),
    /// It renders no step (the system turn, a request the projection wrote).
    Projection,
}

/// Applies `refinement` to `body`, a chat record whose message `i` renders
/// the step `steps[i]` (or none); the origin of each message of the result.
///
/// # Errors
/// Every request it cannot honour: supervision of a message that is not an
/// assistant action, an edit of a step the record does not hold or of a
/// step that is not an agent's, an edited message of another role.
pub fn refine(
    body: &mut RecordBody,
    steps: &[Option<u64>],
    refinement: &Refinement,
) -> Result<Vec<Origin>, Vec<String>> {
    let RecordBody::Chat { messages, .. } = body else {
        return Err(vec!["only a chat record can be refined".into()]);
    };
    let mut origins: Vec<Origin> = (0..messages.len())
        .map(|i| {
            steps
                .get(i)
                .copied()
                .flatten()
                .map_or(Origin::Projection, Origin::Step)
        })
        .collect();
    let mut problems = Vec::new();
    for (step, disposition) in &refinement.dispositions {
        if *disposition != Disposition::Supervise {
            continue;
        }
        for (at, m) in messages.iter().enumerate() {
            if origins[at] == Origin::Step(*step) && m.role != "tool" && !supervisable(m) {
                problems.push(format!(
                    "step {step} cannot be supervised: its message {at} is a {} message{}, and \
                     only an assistant action is trained on",
                    m.role,
                    if m.images.is_empty() {
                        ""
                    } else {
                        " with images"
                    }
                ));
            }
        }
    }
    for (index, edit) in refinement.edits.iter().enumerate() {
        let new = edit.message();
        if new.role != "assistant" && new.role != "user" {
            problems.push(format!(
                "edit {index} writes a {} message; a person writes an assistant or a user message",
                new.role
            ));
        }
        if new.role == "user" && !new.tool_calls.is_empty() {
            problems.push(format!("edit {index}: a user message makes no tool call"));
        }
        let held = origins.iter().any(|o| *o == Origin::Step(edit.step()));
        if !held {
            problems.push(format!(
                "edit {index} names step {}, which the record does not hold",
                edit.step()
            ));
        } else if let Edit::Replace { step, .. } = edit {
            let agent = messages
                .iter()
                .zip(&origins)
                .any(|(m, o)| *o == Origin::Step(*step) && m.role == "assistant");
            if !agent {
                problems.push(format!(
                    "edit {index} replaces step {step}, which is not an agent's action"
                ));
            }
        }
    }
    if !problems.is_empty() {
        return Err(problems);
    }
    for (at, m) in messages.iter_mut().enumerate() {
        let Origin::Step(step) = origins[at] else {
            continue;
        };
        match refinement.dispositions.get(&step) {
            Some(Disposition::Supervise) if m.role == "assistant" => m.train = true,
            Some(Disposition::ContextOnly) => {
                m.train = false;
                m.loss_weight = None;
            }
            _ => {}
        }
    }
    let mut kept = Vec::with_capacity(messages.len());
    let mut kept_origins = Vec::with_capacity(messages.len());
    for (m, origin) in messages.drain(..).zip(origins.drain(..)) {
        let omitted = matches!(origin, Origin::Step(step)
            if refinement.dispositions.get(&step) == Some(&Disposition::Omit));
        if !omitted {
            kept.push(m);
            kept_origins.push(origin);
        }
    }
    *messages = kept;
    origins = kept_origins;
    for (index, edit) in refinement.edits.iter().enumerate() {
        let written = written(index, edit.message());
        let positions: Vec<usize> = origins
            .iter()
            .enumerate()
            .filter(|(_, o)| **o == Origin::Step(edit.step()))
            .map(|(at, _)| at)
            .collect();
        // A step omitted above has no place left to take or follow.
        let (Some(&first), Some(&last)) = (positions.first(), positions.last()) else {
            return Err(vec![format!(
                "edit {index} names step {}, which is omitted",
                edit.step()
            )]);
        };
        let (at, removed) = match edit {
            Edit::Replace { .. } => (first, last + 1 - first),
            Edit::Insert { .. } => (last + 1, 0),
        };
        let count = written.len();
        messages.splice(at..at + removed, written);
        origins.splice(
            at..at + removed,
            std::iter::repeat_n(Origin::Edit(index), count),
        );
    }
    Ok(origins)
}

/// Whether `m` is something a supervised objective trains on.
fn supervisable(m: &WireMessage) -> bool {
    m.role == "assistant" && m.images.is_empty()
}

/// The messages edit `index` writes: the message, then a result after it
/// for each call that has one.
fn written(index: usize, new: &NewMessage) -> Vec<WireMessage> {
    let mut out = vec![message(&new.role, &new.content, new.role == "assistant")];
    for (n, call) in new.tool_calls.iter().enumerate() {
        let id = format!("edit{index}-{n}");
        out[0].tool_calls.push(WireToolCall {
            id: Some(id.clone()),
            kind: "function".into(),
            function: WireFunction {
                name: call.name.clone(),
                arguments: call.arguments.to_string(),
            },
        });
        if let Some(result) = &call.result {
            let mut tool = message("tool", result, false);
            tool.tool_call_id = Some(id);
            out.push(tool);
        }
    }
    out
}

/// One structural problem of a record: the message it is at, when one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralProblem {
    /// The message's index in the record, when the problem is one message's.
    pub message: Option<usize>,
    /// What is wrong.
    pub problem: String,
}

/// Every structural problem of `body` (see the module documentation); none
/// for a sound record and for a record that is not a chat.
#[must_use]
pub fn structural_problems(body: &RecordBody) -> Vec<StructuralProblem> {
    let RecordBody::Chat {
        messages, tools, ..
    } = body
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut at = |message: Option<usize>, problem: String| {
        out.push(StructuralProblem { message, problem });
    };
    let declared: BTreeSet<&str> = tools
        .iter()
        .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
        .collect();
    let mut seen_ids = BTreeSet::new();
    let mut pending: Vec<String> = Vec::new();
    let mut pending_from = None;
    let mut requested = false;
    let mut supervised = 0;
    for (i, m) in messages.iter().enumerate() {
        if m.train {
            supervised += 1;
            if m.role != "assistant" {
                at(
                    Some(i),
                    format!("a {} message is supervised; only an action is", m.role),
                );
            }
        }
        if m.role != "tool" && !pending.is_empty() {
            at(
                pending_from,
                format!(
                    "call {} has no result before the next turn",
                    pending.join(", ")
                ),
            );
            pending.clear();
        }
        match m.role.as_str() {
            "system" if i > 0 => at(
                Some(i),
                "a system message after the start: the system turn opens a record".into(),
            ),
            "system" => {}
            "user" => requested = true,
            "assistant" => {
                if !requested {
                    at(Some(i), "an action before the request".into());
                }
                for call in &m.tool_calls {
                    let Some(id) = call.id.clone() else {
                        at(
                            Some(i),
                            format!("a call of {} has no id", call.function.name),
                        );
                        continue;
                    };
                    if !seen_ids.insert(id.clone()) {
                        at(Some(i), format!("call id {id} is used twice"));
                    }
                    if !declared.contains(call.function.name.as_str()) {
                        at(
                            Some(i),
                            format!("tool {} is called but not declared", call.function.name),
                        );
                    }
                    if serde_json::from_str::<Value>(&call.function.arguments).is_err() {
                        at(Some(i), format!("the arguments of call {id} are not JSON"));
                    }
                    pending.push(id);
                }
                pending_from = Some(i);
            }
            "tool" => {
                let answered = m
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| pending.iter().position(|p| p == id));
                match answered {
                    Some(p) => {
                        pending.remove(p);
                    }
                    None => at(
                        Some(i),
                        format!(
                            "a tool result answers no call of the action before it ({})",
                            m.tool_call_id.as_deref().unwrap_or("no id")
                        ),
                    ),
                }
            }
            other => at(Some(i), format!("a message of unknown role {other}")),
        }
    }
    if !requested {
        at(None, "the record holds no request".into());
    }
    if supervised == 0 {
        at(None, "nothing is supervised".into());
    }
    out
}
