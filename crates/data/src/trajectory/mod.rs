// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! An ATIF trajectory as the conversation a student is trained on.
//!
//! * The student's turn replaces the trajectory's first user step: the
//!   solver may have been prompted with privileged context, the student is
//!   shown what the strip policy allows (see [`crate::Strip`]). A second
//!   user step is not representable: an experience records one
//!   instruction. In a workspace, the exception is feedback: the later user
//!   steps are the visible checks' output sent back to the agent, and they
//!   are rendered as user turns that are context and never supervised.
//! * System steps are left out: every record starts with the one system
//!   turn every solve runs under (`splinter_core::prompt::SYSTEM_PROMPT`), which
//!   the projection puts first. A workspace run is held under the prompt its
//!   harness pinned, which the trajectory records as a leading system step;
//!   that prompt opens the record instead, because the agent is served under
//!   it. A system step that marks the context being compacted refuses the
//!   trajectory: what the agent saw after it is not the steps before it.
//! * An assistant turn is trimmed: a model leaves whitespace around an empty
//!   reasoning block, which a chat template renders differently alone and in
//!   context, so no loss mask could be fixed for the turn. Text that holds
//!   reasoning markup refuses the trajectory, and so does a tool call whose
//!   arguments the model sent as text that is not JSON.
//! * The tool schemas the agent was offered are the record's `tools`.
//! * An agent step is one assistant message - its text and every tool
//!   call it made, in `generic-messages-v2`'s tool-call form with the
//!   arguments JSON-encoded - followed by one `tool` message per
//!   observation result, answering its call by id. The step's reasoning
//!   content is the message's `reasoning_content`, which brain's chat template
//!   renders as the turn's think block; a step that recorded none has none.
//! * Results are paired to calls by id within their step. A step in which two
//!   calls share an id is refused (the pairing is ambiguous); ids repeat across
//!   steps (a model numbers each response's calls from zero), so the record
//!   names each call `s<step>-<id>`, unique in the conversation. The projection
//!   conserves its source: as many tool calls and tool results out as the steps
//!   it projects hold in.
//! * An agent step with tool calls is an action; so is the last agent step
//!   when it answers without one (the final answer), unless feedback answered
//!   it: a reply the visible checks then refuted was premature, and is context.
//!   An agent step with neither text nor calls adds nothing and is skipped.
//! * A dialogue - a trajectory with a second user step and no tool call -
//!   is the exception, rendered whole by [`dialogue`](mod@dialogue).
//! * Image content and an observation that answers no call of its step are
//!   not representable, and the whole trajectory is refused: a record with
//!   a hole in its context would teach from a state the solver never saw.

use std::collections::HashSet;

use atif::{ContentSegment, MessageBody, StepOrigin, TraceStep, Trajectory};
use splinter_core::chat::{WireFunction, WireMessage, WireToolCall};
use splinter_core::experience::{Environment, Experience};
use splinter_core::prompt::{recorded_prompt, RecordedPrompt, SYSTEM_PROMPT};
use splinter_core::tool_calls::outputs_by_call;

use crate::markers::{
    chat_tools, has_unparsed_arguments, is_compaction, is_harness_prompt, is_incomplete,
};
use crate::render::message;
use crate::scrub::Scrub;
use crate::unprojectable::Unprojectable;
use crate::Exclusion;

mod conversation;
mod dialogue;

pub use conversation::NativeRecord;
pub(crate) use conversation::{Action, Conversation};
pub(crate) use dialogue::dialogue;
pub use dialogue::session_dialogue;
use dialogue::try_dialogue;

/// Why `trajectory` is refused by the projection, or `None` when it can be
/// rendered: as a dialogue when it has two or more user steps, otherwise as
/// one instruction with its actions.
#[must_use]
pub fn projection_refusal(trajectory: &Trajectory) -> Option<Unprojectable> {
    let users = trajectory
        .steps
        .iter()
        .filter(|s| s.source == StepOrigin::User)
        .count();
    if users >= 2 {
        try_dialogue(trajectory, "", &|_, _| true).err()
    } else {
        try_conversation(trajectory, "", Setting::Closed, false).err()
    }
}

/// Where the agent worked, as far as rendering its trajectory is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Setting {
    /// One instruction, then actions: a second user step is refused.
    Closed,
    /// A workspace: later user steps are feedback on the work so far, and
    /// the harness's own system prompt is the one the agent was served under.
    Workspace,
    /// A developer's own session ([`Environment::OBSERVED`]): read like a
    /// workspace, but the person's later turns are the conversation, so every
    /// reply the agent gave is an action (whether it is learned is its
    /// label's to say), not only the last one.
    Observed,
}

/// What a trajectory says about one of its agent steps, whether or not the
/// step becomes a message: the facts that decide whether it is learned from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AgentStep {
    /// The ATIF `step_id`.
    pub(crate) step: u64,
    /// Whether ATIF marks the step as copied from another trajectory.
    pub(crate) copied: bool,
    /// Whether every call of the step repeats a call of an earlier step whose
    /// result was the same (see [`Action::repeated`]).
    pub(crate) repeated: bool,
    /// Whether the step says nothing and calls nothing (it may hold
    /// reasoning or a request's token account): no action, and, as a model
    /// answer that said nothing makes no step, no request's answer either.
    pub(crate) silent: bool,
}

/// The agent steps of `trajectory`, in order.
pub(crate) fn agent_steps(trajectory: &Trajectory) -> Vec<AgentStep> {
    let mut seen_calls: HashSet<(String, String, String)> = HashSet::new();
    trajectory
        .steps
        .iter()
        .filter(|s| s.source == StepOrigin::Agent)
        .map(|step| {
            let asked = calls_asked(step, &wire_calls(step));
            let repeated = !asked.is_empty() && asked.iter().all(|c| seen_calls.contains(c));
            seen_calls.extend(asked);
            AgentStep {
                step: step.step_id,
                copied: step.is_excluded_from_sft(),
                repeated,
                silent: step.message.as_text().is_some_and(|t| t.trim().is_empty())
                    && step.tool_calls.as_ref().is_none_or(Vec::is_empty),
            }
        })
        .collect()
}

/// The conversation `experience`'s trajectory is, with `student_turn` as
/// its user turn; the reason it cannot be one otherwise. A workspace
/// experience renders as [`Setting::Workspace`] says, an observed session as
/// [`Setting::Observed`] says, any other as one
/// instruction with its actions.
pub(crate) fn conversation(
    experience: &Experience,
    student_turn: &str,
) -> Result<Conversation, Exclusion> {
    conversation_serialised(experience, student_turn, false)
}

/// [`conversation`], and with `serialise_calls` a trajectory whose whole run
/// was exported as one agent step is taken as one call per turn: see
/// [`try_conversation`].
pub(crate) fn conversation_serialised(
    experience: &Experience,
    student_turn: &str,
    serialise_calls: bool,
) -> Result<Conversation, Exclusion> {
    let setting = match experience.environment.kind.as_str() {
        Environment::WORKSPACE | Environment::BENCH => Setting::Workspace,
        Environment::OBSERVED => Setting::Observed,
        _ => Setting::Closed,
    };
    Ok(try_conversation(
        &experience.trajectory,
        student_turn,
        setting,
        serialise_calls,
    )?)
}

/// [`conversation`], naming what makes it impossible. A trajectory with a
/// single agent step that holds several tool calls is a whole run exported as
/// one step, whose turn boundaries are not recorded; with `serialise_calls` its
/// calls become one assistant turn each, followed by its result, and the step's
/// text one last assistant turn. A trajectory with several agent steps keeps
/// each step as one turn, parallel calls included.
fn try_conversation(
    trajectory: &Trajectory,
    student_turn: &str,
    setting: Setting,
    serialise_calls: bool,
) -> Result<Conversation, Unprojectable> {
    let one_run_step = trajectory
        .steps
        .iter()
        .filter(|s| s.source == StepOrigin::Agent)
        .count()
        == 1;
    if is_incomplete(trajectory) {
        return Err(Unprojectable::Incomplete);
    }
    let tools = chat_tools(trajectory)?;
    let mut messages = vec![message("user", student_turn, false)];
    let mut actions = Vec::new();
    let mut users = 0usize;
    let (mut source_calls, mut source_results) = (0usize, 0usize);
    let last_agent = trajectory
        .steps
        .iter()
        .rposition(|s| s.source == StepOrigin::Agent);
    let scrub = Scrub::of(trajectory);
    let facts = agent_steps(trajectory);
    let mut agent_steps_read = 0usize;
    for (position, step) in trajectory.steps.iter().enumerate() {
        match step.source {
            StepOrigin::System if is_compaction(step) => {
                return Err(Unprojectable::Compacted { step: step.step_id });
            }
            StepOrigin::System => {
                let leads = messages.len() == 1;
                if setting != Setting::Closed && leads && is_harness_prompt(step) {
                    let prompt = text_of(&step.message)
                        .ok_or(Unprojectable::Image { step: step.step_id })?;
                    messages.insert(0, message("system", &prompt, false));
                }
            }
            StepOrigin::User => {
                users += 1;
                if users > 1 {
                    if setting == Setting::Closed {
                        return Err(Unprojectable::SecondUserStep { step: step.step_id });
                    }
                    let feedback = text_of(&step.message)
                        .ok_or(Unprojectable::Image { step: step.step_id })?;
                    messages.push(message("user", &scrub.text(&feedback), false));
                }
            }
            StepOrigin::Agent => {
                let fact = facts[agent_steps_read];
                agent_steps_read += 1;
                let text =
                    text_of(&step.message).ok_or(Unprojectable::Image { step: step.step_id })?;
                let text = text.trim().to_string();
                if holds_reasoning_markup(&text) {
                    return Err(Unprojectable::ReasoningInText { step: step.step_id });
                }
                if step.tool_calls.iter().flatten().any(has_unparsed_arguments) {
                    return Err(Unprojectable::UnparsedArguments { step: step.step_id });
                }
                let calls = wire_calls(step);
                if text.is_empty() && calls.is_empty() {
                    continue;
                }
                let mut in_step: HashSet<&String> = HashSet::new();
                if !calls
                    .iter()
                    .filter_map(|c| c.id.as_ref())
                    .all(|id| in_step.insert(id))
                {
                    return Err(Unprojectable::DuplicateCallId { step: step.step_id });
                }
                source_calls += calls.len();
                source_results += step.observation.iter().flat_map(|o| &o.results).count();
                if serialise_calls && one_run_step && calls.len() > 1 {
                    serialise_run_step(step, &text, calls, &mut messages, &mut actions, &scrub)?;
                    continue;
                }
                // A reply is an action only when it ends the trajectory: one
                // the user answered with feedback was premature, and stays
                // context.
                let answered = trajectory.steps[position..]
                    .iter()
                    .any(|s| s.source == StepOrigin::User);
                let is_action = !calls.is_empty()
                    || (setting == Setting::Observed && !text.is_empty())
                    || (Some(position) == last_agent && !answered);
                let ids: Vec<String> = calls.iter().filter_map(|c| c.id.clone()).collect();
                let mut assistant = message("assistant", &scrub.text(&text), false);
                assistant.reasoning_content = reasoning_of(step, &scrub)?;
                assistant.tool_calls = calls
                    .into_iter()
                    .map(|c| scoped(step, c))
                    .map(|mut c| {
                        c.function.arguments = scrub.text(&c.function.arguments);
                        c
                    })
                    .collect();
                if is_action {
                    actions.push(Action {
                        index: messages.len(),
                        step: fact.step,
                        copied: fact.copied,
                        repeated: fact.repeated,
                        tools: 0,
                    });
                }
                messages.push(assistant);
                for result in step.observation.iter().flat_map(|o| &o.results) {
                    let call = result
                        .source_call_id
                        .as_ref()
                        .filter(|id| ids.contains(id))
                        .ok_or(Unprojectable::UnansweredObservation { step: step.step_id })?;
                    let content = match &result.content {
                        Some(body) => {
                            text_of(body).ok_or(Unprojectable::Image { step: step.step_id })?
                        }
                        None => String::new(),
                    };
                    let mut tool = message("tool", &scrub.text(&content), false);
                    tool.tool_call_id = Some(scoped_id(step, call));
                    messages.push(tool);
                }
            }
        }
    }
    if setting != Setting::Closed && messages.first().is_none_or(|m| m.role != "system") {
        // The solve did not pin its prompt as a step: the profile it recorded
        // says which one the agent was served under.
        match recorded_prompt(trajectory.agent.extra.as_ref()) {
            RecordedPrompt::Known(prompt) if prompt != SYSTEM_PROMPT => {
                messages.insert(0, message("system", prompt, false));
                for action in &mut actions {
                    action.index += 1;
                }
            }
            RecordedPrompt::Unknown(_) => return Err(Unprojectable::UnknownSystemPrompt),
            RecordedPrompt::Known(_) | RecordedPrompt::Unrecorded => {}
        }
    }
    let calls = messages.iter().map(|m| m.tool_calls.len()).sum();
    let results = messages.iter().filter(|m| m.role == "tool").count();
    if (calls, results) != (source_calls, source_results) {
        return Err(Unprojectable::NotConserved {
            calls,
            results,
            source_calls,
            source_results,
        });
    }
    Ok(Conversation {
        messages,
        actions,
        tool_sets: vec![tools],
        scrubbed: scrub.changed_anything(),
        as_sent: false,
        left_out: Vec::new(),
    })
}

/// What each call of `step` asked and what came back: its tool, its
/// arguments as sent and the text of the output that answered it, paired as
/// [`outputs_by_call`] pairs them (the one pairing the diagnosis and the
/// repository history use too), so a step whose results do not name their
/// calls is still read by position.
fn calls_asked(step: &TraceStep, calls: &[WireToolCall]) -> Vec<(String, String, String)> {
    calls
        .iter()
        .zip(outputs_by_call(step))
        .map(|(call, output)| {
            (
                call.function.name.clone(),
                call.function.arguments.clone(),
                output,
            )
        })
        .collect()
}

/// A call id as the record names it: scoped to its step. A model numbers the
/// calls of each response from zero, so ids repeat across the steps of one
/// trajectory; results are paired to calls within their step, and the record
/// must name every call uniquely (brain refuses a conversation that does not).
fn scoped_id(step: &TraceStep, id: &str) -> String {
    scoped_call_id(step.step_id, id)
}

/// The id a record gives the call `id` its trajectory's step `step` made:
/// scoped to the step, so a reader of the record can name the step each
/// call came from.
#[must_use]
pub fn scoped_call_id(step: u64, id: &str) -> String {
    format!("s{step}-{id}")
}

/// The step a call id [`scoped_call_id`] wrote names; `None` for an id it
/// did not write.
#[must_use]
pub fn call_step(id: &str) -> Option<u64> {
    let (step, _) = id.strip_prefix('s')?.split_once('-')?;
    step.parse().ok()
}

fn scoped(step: &TraceStep, mut call: WireToolCall) -> WireToolCall {
    call.id = call.id.as_deref().map(|id| scoped_id(step, id));
    call
}

/// Appends the turns of a run exported as one agent step: each call as an
/// assistant turn with its result after it, then the step's text as the last
/// turn. Every assistant turn is an action of the step.
fn serialise_run_step(
    step: &TraceStep,
    text: &str,
    calls: Vec<WireToolCall>,
    messages: &mut Vec<WireMessage>,
    actions: &mut Vec<Action>,
    scrub: &Scrub,
) -> Result<(), Unprojectable> {
    let ids: Vec<&String> = calls.iter().filter_map(|c| c.id.as_ref()).collect();
    for result in step.observation.iter().flat_map(|o| &o.results) {
        if !result
            .source_call_id
            .as_ref()
            .is_some_and(|id| ids.contains(&id))
        {
            return Err(Unprojectable::UnansweredObservation { step: step.step_id });
        }
    }
    let mut action = |messages: &mut Vec<WireMessage>, assistant: WireMessage| {
        actions.push(Action {
            index: messages.len(),
            step: step.step_id,
            copied: step.is_excluded_from_sft(),
            repeated: false,
            tools: 0,
        });
        messages.push(assistant);
    };
    let mut first = true;
    for call in calls {
        let id = call.id.clone();
        let mut assistant = message("assistant", "", false);
        // The step's reasoning led its first call.
        if first {
            assistant.reasoning_content = reasoning_of(step, scrub)?;
            first = false;
        }
        assistant.tool_calls = vec![scoped(step, call)];
        for call in &mut assistant.tool_calls {
            call.function.arguments = scrub.text(&call.function.arguments);
        }
        action(messages, assistant);
        for result in step
            .observation
            .iter()
            .flat_map(|o| &o.results)
            .filter(|r| r.source_call_id == id)
        {
            let content = match &result.content {
                Some(body) => text_of(body).ok_or(Unprojectable::Image { step: step.step_id })?,
                None => String::new(),
            };
            let mut tool = message("tool", &scrub.text(&content), false);
            tool.tool_call_id = id.as_deref().map(|id| scoped_id(step, id));
            messages.push(tool);
        }
    }
    if !text.is_empty() {
        action(messages, message("assistant", &scrub.text(text), false));
    }
    Ok(())
}

/// The reasoning an agent step recorded, trimmed, as the wire message
/// carries it: `None` for a step that recorded none. Brain's chat template
/// renders it as the turn's think block, so markup in it would close the
/// block early and refuses the trajectory like markup in the answer.
fn reasoning_of(step: &TraceStep, scrub: &Scrub) -> Result<Option<String>, Unprojectable> {
    let Some(reasoning) = step
        .reasoning_content
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty())
    else {
        return Ok(None);
    };
    if holds_reasoning_markup(reasoning) {
        return Err(Unprojectable::ReasoningInText { step: step.step_id });
    }
    Ok(Some(scrub.text(reasoning)))
}

/// Whether `text` holds a reasoning block's markup, opened or only closed:
/// a model asked without thinking can still close a block it never opened.
/// A chat record cannot carry it; the template renders such a turn
/// differently from the prompt it follows.
pub(crate) fn holds_reasoning_markup(text: &str) -> bool {
    text.contains("<think>") || text.contains("</think>")
}

/// The tool calls `step` made, in `generic-messages-v2`'s tool-call form
/// with the arguments JSON-encoded.
fn wire_calls(step: &TraceStep) -> Vec<WireToolCall> {
    step.tool_calls
        .iter()
        .flatten()
        .map(|call| WireToolCall {
            id: Some(call.tool_call_id.clone()),
            kind: "function".into(),
            function: WireFunction {
                name: call.function_name.clone(),
                arguments: crate::markers::argument_text(call),
            },
        })
        .collect()
}

/// The tool calls `trajectory`'s last agent step made, as
/// [`conversation`] renders them; empty when it made none.
pub(crate) fn final_calls(trajectory: &Trajectory) -> Vec<WireToolCall> {
    trajectory
        .steps
        .iter()
        .rfind(|s| s.source == StepOrigin::Agent)
        .map(wire_calls)
        .unwrap_or_default()
}

/// The text of `body`; `None` when it holds an image.
fn text_of(body: &MessageBody) -> Option<String> {
    match body {
        MessageBody::Text(text) => Some(text.clone()),
        MessageBody::Segments(segments) => segments
            .iter()
            .map(|segment| match segment {
                ContentSegment::Text { text } => Some(text.as_str()),
                ContentSegment::Image { .. } => None,
            })
            .collect::<Option<Vec<&str>>>()
            .map(|parts| parts.concat()),
    }
}

/// Whether `a` and `b` say the same thing, ignoring call ids (a fresh run
/// draws fresh ones) and supervision.
pub(crate) fn same_message(a: &WireMessage, b: &WireMessage) -> bool {
    a.role == b.role
        && a.content == b.content
        && a.tool_calls.len() == b.tool_calls.len()
        && a.tool_calls
            .iter()
            .zip(&b.tool_calls)
            .all(|(x, y)| x.function == y.function)
}

/// The `portable-sft` record of `trajectory` alone, for an agent whose model
/// calls were not recorded: the conversation rebuilt from its steps (the
/// harness prompt it records, its first user turn as the instruction, every
/// later turn as it was), every action supervised except one copied from
/// another trajectory, under the tools the trajectory declares.
///
/// # Errors
/// The trajectory has no user turn, or cannot be a conversation
/// ([`Unprojectable`] says why).
pub fn portable_record(trajectory: &Trajectory) -> Result<NativeRecord, Unprojectable> {
    let instruction = trajectory
        .steps
        .iter()
        .find(|s| s.source == StepOrigin::User)
        .and_then(|s| text_of(&s.message))
        .ok_or(Unprojectable::NoAction)?;
    let conversation = try_conversation(trajectory, &instruction, Setting::Workspace, false)?;
    // A trajectory keeps no result's error status.
    conversation.native_record(Default::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use atif::{AgentProfile, ObservationEntry, StepObservation, ToolInvocation};
    use serde_json::json;

    /// An agent step running `cmd`, whose result names no call.
    fn unnamed_run(step: u64, cmd: &str, result: &str) -> TraceStep {
        let mut agent = TraceStep::new(step, StepOrigin::Agent, "");
        agent.tool_calls =
            Some(vec![ToolInvocation::new(format!("c{step}"), "shell")
                .with_arguments(json!({ "cmd": cmd }))]);
        let mut entry = ObservationEntry::for_call(format!("c{step}"), result);
        entry.source_call_id = None;
        agent.observation = Some(StepObservation::single(entry));
        agent
    }

    /// A call is repeated when an earlier step made it and got the same
    /// output; the output is the call's own whether or not the result names
    /// the call it answers, so the same call answered differently is progress.
    #[test]
    fn a_repeat_is_the_same_call_with_the_same_output_even_if_results_name_no_call() {
        let mut trajectory = Trajectory::new("ATIF-v1.7", AgentProfile::new("scripted", "1"));
        trajectory.steps = vec![
            unnamed_run(2, "python t.py", "boom"),
            unnamed_run(3, "python t.py", "fixed"),
            unnamed_run(4, "python t.py", "fixed"),
        ];
        let repeated: Vec<bool> = agent_steps(&trajectory)
            .iter()
            .map(|s| s.repeated)
            .collect();
        assert_eq!(repeated, [false, false, true]);
    }
}
