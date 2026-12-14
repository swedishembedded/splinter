// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent trials whose every step, tool call and
// result can be read back and inspected, for its clients. If your team needs
// expertise in agent trajectories and their evaluation, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A trial's trace, an ATIF trajectory, read into steps a reader shows
//! without knowing ATIF: who spoke, what, the tool calls with their arguments
//! and the results that answered them, when, and what it cost. Everything is
//! the agent's and its tools' text, returned as recorded (untrusted data).
//! Each step carries its message's stable identifier (`DIGEST#STEP`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::digest::Digest;

use crate::refine::MessageId;

use super::{Page, Paged, Pager, QueryError};

/// The largest trace parsed: an ATIF trajectory is one JSON document, read
/// whole.
pub const MAX_TRACE_BYTES: u64 = 256 * 1024 * 1024;

/// Tokens and cost of a step or a trajectory; a value not recorded is absent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceUsage {
    /// Prompt tokens.
    pub prompt_tokens: Option<u64>,
    /// Completion tokens.
    pub completion_tokens: Option<u64>,
    /// Prompt tokens served from cache.
    pub cached_tokens: Option<u64>,
    /// Cost in US dollars.
    pub cost_usd: Option<f64>,
}

/// One tool call of a step, with the result that answered it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceToolCall {
    /// The call's id.
    pub id: String,
    /// The tool called.
    pub name: String,
    /// Its arguments, as the model wrote them.
    pub arguments: Value,
    /// The result's text, when one answered the call.
    pub result: Option<String>,
}

/// One step of a trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceStep {
    /// Its id in the trajectory.
    pub step_id: u64,
    /// Its message's identifier: the trace's digest and the step id, the
    /// same on every read (what an annotation names it by).
    pub message_id: MessageId,
    /// Who: `system`, `user` or `agent`.
    pub role: String,
    /// When (RFC 3339), when recorded.
    pub timestamp: Option<String>,
    /// The model that produced it, when recorded.
    pub model: Option<String>,
    /// Its message's text; an image is written as `[image: PATH]`.
    pub content: String,
    /// The model's reasoning, when kept.
    pub reasoning: Option<String>,
    /// Its tool calls, each with its result.
    pub tool_calls: Vec<TraceToolCall>,
    /// Results recorded in the step that answer no tool call of the
    /// trajectory (a bare observation); a call's result is shown with the
    /// call, wherever it was recorded.
    pub observations: Vec<String>,
    /// What it cost.
    pub usage: Option<TraceUsage>,
    /// Whether it was copied from another trajectory as context (a continued
    /// attempt's kept steps), not done in this one.
    pub copied_context: bool,
}

/// A trial's trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    /// The trace file, relative to the run.
    pub file: String,
    /// The digest of the trace file.
    pub digest: Digest,
    /// The agent that acted, as the trajectory names it.
    pub agent: String,
    /// The agent's version.
    pub agent_version: String,
    /// The model the trajectory names.
    pub model: Option<String>,
    /// The session id, when recorded.
    pub session_id: Option<String>,
    /// The trajectory's totals, when recorded.
    pub usage: Option<TraceUsage>,
    /// Its steps, by page.
    pub steps: Paged<TraceStep>,
}

fn text(body: &atif::MessageBody) -> String {
    match body {
        atif::MessageBody::Text(text) => text.clone(),
        atif::MessageBody::Segments(parts) => parts
            .iter()
            .map(|part| match part {
                atif::ContentSegment::Text { text } => text.clone(),
                atif::ContentSegment::Image { source } => format!("[image: {}]", source.path),
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// The result that answered each tool call, by call id, wherever in the
/// trajectory it was recorded (sven records a call's result in a later step).
fn answers(trajectory: &atif::Trajectory) -> BTreeMap<String, String> {
    trajectory
        .steps
        .iter()
        .filter_map(|s| s.observation.as_ref())
        .flat_map(|o| o.results.iter())
        .filter_map(|r| Some((r.source_call_id.clone()?, text(r.content.as_ref()?))))
        .collect()
}

fn step(
    trace: &Digest,
    step: &atif::TraceStep,
    answers: &BTreeMap<String, String>,
    called: &BTreeSet<String>,
) -> TraceStep {
    let results = step
        .observation
        .as_ref()
        .map(|o| o.results.as_slice())
        .unwrap_or_default();
    let tool_calls = step
        .tool_calls
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|call| TraceToolCall {
            id: call.tool_call_id.clone(),
            name: call.function_name.clone(),
            arguments: call.arguments.clone(),
            result: answers.get(&call.tool_call_id).cloned(),
        })
        .collect();
    let observations = results
        .iter()
        .filter(|r| {
            r.source_call_id
                .as_ref()
                .is_none_or(|id| !called.contains(id))
        })
        .filter_map(|r| r.content.as_ref().map(text))
        .collect();
    TraceStep {
        step_id: step.step_id,
        message_id: MessageId::new(trace.clone(), step.step_id),
        role: match step.source {
            atif::StepOrigin::System => "system",
            atif::StepOrigin::User => "user",
            atif::StepOrigin::Agent => "agent",
        }
        .into(),
        timestamp: step.timestamp.clone(),
        model: step.model_name.clone(),
        content: text(&step.message),
        reasoning: step.reasoning_content.clone(),
        tool_calls,
        observations,
        usage: step.metrics.as_ref().map(|m| TraceUsage {
            prompt_tokens: m.prompt_tokens,
            completion_tokens: m.completion_tokens,
            cached_tokens: m.cached_tokens,
            cost_usd: m.cost_usd,
        }),
        copied_context: step.is_copied_context == Some(true),
    }
}

/// The trace read from `reader` (shown as `file`), its steps by `page`.
///
/// # Errors
/// It holds more than [`MAX_TRACE_BYTES`], cannot be read, or is not an
/// ATIF trajectory.
pub(super) fn read(
    reader: impl std::io::Read,
    file: String,
    page: Page,
) -> Result<Trace, QueryError> {
    use std::io::Read as _;
    let mut bytes = Vec::new();
    reader
        .take(MAX_TRACE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| QueryError::read(Path::new(&file), e))?;
    if bytes.len() as u64 > MAX_TRACE_BYTES {
        return Err(QueryError::Refused(format!(
            "{file} holds over the {MAX_TRACE_BYTES} bytes a trace is read whole up to"
        )));
    }
    let trajectory: atif::Trajectory = serde_json::from_slice(&bytes)
        .map_err(|e| QueryError::read(Path::new(&file), format!("not an ATIF trajectory: {e}")))?;
    let digest = Digest::of(&bytes);
    let answers = answers(&trajectory);
    let called: BTreeSet<String> = trajectory
        .steps
        .iter()
        .flat_map(|s| s.tool_calls.iter().flatten())
        .map(|c| c.tool_call_id.clone())
        .collect();
    let mut pager = Pager::new(page);
    for s in &trajectory.steps {
        pager.push_with(|| Ok(step(&digest, s, &answers, &called)))?;
    }
    Ok(Trace {
        file,
        digest,
        agent: trajectory.agent.name.clone(),
        agent_version: trajectory.agent.version.clone(),
        model: trajectory.agent.model_name.clone(),
        session_id: trajectory.session_id.clone(),
        usage: trajectory.final_metrics.as_ref().map(|m| TraceUsage {
            prompt_tokens: m.total_prompt_tokens,
            completion_tokens: m.total_completion_tokens,
            cached_tokens: m.total_cached_tokens,
            cost_usd: m.total_cost_usd,
        }),
        steps: pager.finish(),
    })
}
