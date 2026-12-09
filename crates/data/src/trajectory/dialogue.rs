// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A trajectory as a dialogue: one conversation of alternating turns, every
//! reply supervised.
//!
//! A dialogue - a trajectory with a second user step and no tool call -
//! is rendered whole by [`dialogue`], the later user steps
//! (the other speaker's own words) as user turns and every reply
//! supervised, but one the next turn corrects (`No, ...`, `Actually, ...`),
//! which is context.

use atif::{StepOrigin, Trajectory};
use splinter_core::chat::WireMessage;

use super::{text_of, wire_calls};
use crate::markers::is_incomplete;
use crate::render::message;
use crate::unprojectable::Unprojectable;

/// `trajectory` as one conversation of alternating turns, every reply
/// supervised, with `student_turn` as the first user turn and the later user
/// steps as they were said; `None` when it is not a dialogue (fewer than two
/// user steps), holds a tool call, an image or a step copied from another
/// trajectory, or does not alternate user then agent.
pub(crate) fn dialogue(trajectory: &Trajectory, student_turn: &str) -> Option<Vec<WireMessage>> {
    let users = trajectory
        .steps
        .iter()
        .filter(|s| s.source == StepOrigin::User)
        .count();
    if users < 2 {
        return None;
    }
    try_dialogue(trajectory, student_turn, &|_, _| true).ok()
}

/// A recorded session as the conversation it was, from its own first user
/// step. The agent's reply at step `step` with text `text` is supervised
/// when `supervise(step, text)` says so, and context only otherwise - what
/// the agent said before it was corrected is shown and never trained on. A
/// session with one user step is a dialogue of one exchange. Refused, naming
/// the step, when it holds a tool call, an image or a copied step, or does
/// not alternate.
pub fn session_dialogue(
    trajectory: &Trajectory,
    supervise: impl Fn(u64, &str) -> bool,
) -> Result<Vec<WireMessage>, Unprojectable> {
    let opening = trajectory
        .steps
        .iter()
        .find(|s| s.source == StepOrigin::User)
        .map(|s| text_of(&s.message).ok_or(Unprojectable::Image { step: s.step_id }))
        .transpose()?
        .unwrap_or_default();
    try_dialogue(trajectory, &opening, &supervise)
}

/// [`dialogue`], naming what makes it impossible. A reply is supervised
/// where `supervise` says so.
pub(super) fn try_dialogue(
    trajectory: &Trajectory,
    student_turn: &str,
    supervise: &dyn Fn(u64, &str) -> bool,
) -> Result<Vec<WireMessage>, Unprojectable> {
    if is_incomplete(trajectory) {
        return Err(Unprojectable::Incomplete);
    }
    let mut messages = Vec::new();
    let mut users = 0usize;
    let mut last_step = 0;
    for step in &trajectory.steps {
        last_step = step.step_id;
        match step.source {
            StepOrigin::System => {}
            StepOrigin::User => {
                if messages
                    .last()
                    .is_some_and(|m: &WireMessage| m.role == "user")
                {
                    return Err(Unprojectable::NotAlternating { step: step.step_id });
                }
                users += 1;
                let text = if users == 1 {
                    student_turn.to_string()
                } else {
                    text_of(&step.message).ok_or(Unprojectable::Image { step: step.step_id })?
                };
                messages.push(message("user", &text, false));
            }
            StepOrigin::Agent => {
                if !wire_calls(step).is_empty() || step.observation.is_some() {
                    return Err(Unprojectable::ToolCallInDialogue { step: step.step_id });
                }
                if step.is_excluded_from_sft() {
                    return Err(Unprojectable::CopiedInDialogue { step: step.step_id });
                }
                if messages.last().map(|m| m.role.as_str()) != Some("user") {
                    return Err(Unprojectable::NotAlternating { step: step.step_id });
                }
                let text =
                    text_of(&step.message).ok_or(Unprojectable::Image { step: step.step_id })?;
                let supervised = supervise(step.step_id, &text);
                messages.push(message("assistant", &text, supervised));
            }
        }
    }
    if messages.last().is_some_and(|m| m.role == "user") {
        return Err(Unprojectable::EndsUnanswered { step: last_step });
    }
    // A reply the other speaker's next turn corrects was wrong: it stays in
    // the conversation, which the correction answers, and is never trained on.
    for at in 1..messages.len() {
        if messages[at].role == "user"
            && messages[at - 1].role == "assistant"
            && splinter_core::correction::corrects(&messages[at].content)
        {
            messages[at - 1].train = false;
        }
    }
    Ok(messages)
}
