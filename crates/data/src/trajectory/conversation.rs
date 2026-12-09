// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A rendered conversation: its messages, none supervised, and where its
//! actions are; and the training records its actions make (one per action,
//! or every action of the agent's own packed into one).

use splinter_core::chat::WireMessage;

use crate::unprojectable::Unprojectable;
use crate::RecordBody;

/// A record of a whole conversation as its requests were sent (`native-sft`).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeRecord {
    /// The record: the conversation as the agent's model was sent it, its
    /// system prompt and tools included, every action supervised.
    pub record: RecordBody,
    /// The agent's actions the record supervises.
    pub actions: usize,
    /// Actions left unsupervised because ATIF marks them copied from another
    /// trajectory (never the policy's own).
    pub copied: usize,
    /// Whether scrubbing (host names, scratch paths) changed any text.
    pub scrubbed: bool,
    /// The tools the supervised actions call, in order.
    pub tools: Vec<String>,
    /// The calls (by their scoped ids) whose result the model was shown as
    /// an error; empty when the record holds no request to tell it by
    /// ([`crate::mask_failed_actions`] takes the actions made only of them
    /// out of the loss).
    pub failed_calls: std::collections::BTreeSet<String>,
}

/// One action of a trajectory: the assistant message at `index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Action {
    /// Its index in [`Conversation::messages`].
    pub(crate) index: usize,
    /// The ATIF `step_id` of the step it is.
    pub(crate) step: u64,
    /// Whether ATIF marks the step as copied from another trajectory, which
    /// must never be supervised.
    pub(crate) copied: bool,
    /// Whether every call of the step repeats a call of an earlier step of the
    /// trajectory whose result was the same: the agent had that result, and
    /// asking again is the loop and not the work.
    pub(crate) repeated: bool,
    /// The index in [`Conversation::tool_sets`] of the tool schemas the agent
    /// was offered when it took the action.
    pub(crate) tools: usize,
}

/// A trajectory as messages, none supervised, and where its actions are.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Conversation {
    /// The messages.
    pub(crate) messages: Vec<WireMessage>,
    /// Its actions, in order.
    pub(crate) actions: Vec<Action>,
    /// The tool schemas the agent was offered, in a chat record's form: one
    /// set for a trajectory, one per distinct set a request log shows.
    pub(crate) tool_sets: Vec<Vec<serde_json::Value>>,
    /// Whether the scrub changed any text of the conversation, so that what a
    /// model recorded of the run (token ids) no longer reads back as it.
    pub(crate) scrubbed: bool,
    /// Whether the messages are the requests the model was sent, rather than
    /// a reconstruction from the trajectory (the task's instruction, the
    /// strip policy), whose context the model never saw.
    pub(crate) as_sent: bool,
    /// Agent steps of the conversation that are no action, each with why: an
    /// answer whose tool-call arguments are not JSON, which no record can
    /// carry (a later request holds the call as the agent repaired it, as
    /// context), or a step no recorded request answered. The views that train
    /// on actions count each.
    pub(crate) left_out: Vec<crate::Exclusion>,
}

impl Conversation {
    /// The messages up to and including `action`, with only the action
    /// supervised.
    pub(crate) fn up_to(&self, action: &Action) -> Vec<WireMessage> {
        let mut messages: Vec<WireMessage> = self
            .messages
            .iter()
            .take(action.index + 1)
            .cloned()
            .collect();
        if let Some(last) = messages.last_mut() {
            last.train = true;
        }
        messages
    }

    /// The chat record of all of `actions` together: the conversation up to
    /// the last of them with each of them supervised and every other message
    /// context, under the tools the agent was offered. `None` when there is
    /// no action.
    pub(crate) fn packed_record(&self, actions: &[&Action]) -> Option<RecordBody> {
        let last = actions.iter().map(|a| a.index).max()?;
        let mut messages: Vec<WireMessage> = self.messages.iter().take(last + 1).cloned().collect();
        for action in actions {
            messages[action.index].train = true;
        }
        let tools = actions.iter().map(|a| a.tools).max()?;
        Some(RecordBody::Chat {
            messages,
            tools: self.tool_sets[tools].clone(),
            outcome: None,
            teacher_context: Vec::new(),
        })
    }

    /// The packed record of every action the agent made itself (none copied
    /// from another trajectory); `failed_calls` are those whose result erred.
    pub(crate) fn native_record(
        &self,
        failed_calls: std::collections::BTreeSet<String>,
    ) -> Result<NativeRecord, Unprojectable> {
        let supervised: Vec<&Action> = self.actions.iter().filter(|a| !a.copied).collect();
        let record = self
            .packed_record(&supervised)
            .ok_or(Unprojectable::NoAction)?;
        let tools = supervised
            .iter()
            .flat_map(|a| {
                self.messages[a.index]
                    .tool_calls
                    .iter()
                    .map(|c| c.function.name.clone())
            })
            .collect();
        Ok(NativeRecord {
            record,
            actions: supervised.len(),
            copied: self.actions.len() - supervised.len(),
            scrubbed: self.scrubbed,
            tools,
            failed_calls,
        })
    }

    /// The chat record of `action`: the conversation up to it with only it
    /// supervised, under the tools the agent was offered.
    pub(crate) fn record(&self, action: &Action) -> RecordBody {
        RecordBody::Chat {
            messages: self.up_to(action),
            tools: self.tool_sets[action.tools].clone(),
            outcome: None,
            teacher_context: Vec::new(),
        }
    }
}
