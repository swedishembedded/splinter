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
//!
//! A person's correction sent to a running attempt through its live session
//! is an intervention: sven marks its user step `extra.sven.intervention`,
//! and every later step is related to the latest intervention before it.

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

/// A person's correction sent to the running attempt through its live
/// session, as sven recorded it on the step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Intervention {
    /// Where it came from (`control-socket`).
    pub source: String,
    /// How it reached the agent: `steer` (into the turn running) or
    /// `message` (the next turn).
    pub delivery: String,
    /// When the person sent it (RFC 3339), once per message folded into
    /// the step.
    pub sent_at: Vec<String>,
}

impl Intervention {
    /// The intervention `step` records, when it is one.
    fn of(step: &atif::TraceStep) -> Option<Self> {
        if step.source != atif::StepOrigin::User {
            return None;
        }
        let mark = step.extra.as_ref()?.pointer("/sven/intervention")?;
        let word = |key: &str| mark[key].as_str().unwrap_or_default().to_owned();
        Some(Self {
            source: word("source"),
            delivery: word("delivery"),
            sent_at: mark["sent_at"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|t| t.as_str().map(str::to_owned))
                .collect(),
        })
    }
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
    /// The person's intervention this step is, when it is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intervention: Option<Intervention>,
    /// The step id of the latest intervention before this step: it was
    /// done after a person's correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_intervention: Option<u64>,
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
        intervention: Intervention::of(step),
        after_intervention: None,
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
    let mut latest_intervention = None;
    for s in &trajectory.steps {
        let after = latest_intervention;
        pager.push_with(|| {
            Ok(TraceStep {
                after_intervention: after,
                ..step(&digest, s, &answers, &called)
            })
        })?;
        if Intervention::of(s).is_some() {
            latest_intervention = Some(s.step_id);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_persons_correction_through_the_session_is_an_intervention_and_the_steps_after_it_are_related_to_it(
    ) {
        let trajectory = serde_json::json!({
            "schema_version": "ATIF-v1.4", "session_id": "s-1",
            "agent": {"name": "sven", "version": "7"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "go"},
                {"step_id": 2, "source": "agent", "message": "waiting"},
                {"step_id": 3, "source": "user", "message": "correction: stop",
                 "extra": {"sven": {"origin": "human", "intervention": {
                     "source": "control-socket", "delivery": "steer", "sent_at": ["2026-12-14T10:00:00Z"]}}}},
                {"step_id": 4, "source": "agent", "message": "stopped"},
                {"step_id": 5, "source": "user", "message": "typed", "extra": {"sven": {"origin": "human"}}},
                {"step_id": 6, "source": "agent", "message": "ok"}
            ]
        });
        let trace = read(
            trajectory.to_string().as_bytes(),
            "t.json".into(),
            Page::default(),
        )
        .unwrap();
        let steps = &trace.steps.items;
        assert_eq!(steps[0].intervention, None);
        assert_eq!(steps[0].after_intervention, None);
        let mark = steps[2].intervention.as_ref().expect("an intervention");
        assert_eq!(mark.source, "control-socket");
        assert_eq!(mark.delivery, "steer");
        assert_eq!(mark.sent_at, ["2026-12-14T10:00:00Z"]);
        assert_eq!(
            steps[3].after_intervention,
            Some(3),
            "the agent's answer follows it"
        );
        // A turn typed in a played session is a person's, not an intervention
        // in a running autonomous attempt; what follows still follows the
        // intervention before it.
        assert_eq!(steps[4].intervention, None);
        assert_eq!(steps[5].after_intervention, Some(3));
    }
}
