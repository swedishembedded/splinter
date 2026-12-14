// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A trajectory as a grader or a decision model is given it: one
//! self-contained `splinter.curation-item/v1` value, so that what was
//! asked is named by one digest ([`CurationItem::digest`]) and a batch
//! item whose digest is unchanged is never asked again.

use std::collections::BTreeMap;

use atif::{StepOrigin, Trajectory};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::clock::parse_utc;
use splinter_core::digest::{digest_of, Digest};
use splinter_core::factory::product::TrialResult;
use splinter_data::observed::{is_person, tool_failed};

use crate::refine::{MessageId, TrialName};

/// The schema of an item.
pub const ITEM_SCHEMA: &str = "splinter.curation-item/v1";

/// The most characters of one message a model is shown; the rest is cut
/// and the cut said.
pub const MAX_MESSAGE_CHARS: usize = 4000;

/// What code measures of a trajectory. A value the trajectory did not
/// record is absent, never zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measures {
    /// Tool calls the agent made.
    pub tool_calls: u64,
    /// Of them, calls whose result came back as an error.
    pub failed_calls: u64,
    /// Tool calls identical (same tool, same arguments) to an earlier one.
    pub repeated_actions: u64,
    /// Prompt and completion tokens, when the trial or its steps recorded
    /// them.
    pub tokens: Option<u64>,
    /// Seconds from the attempt's start to its end, when both were
    /// recorded.
    pub duration_seconds: Option<f64>,
    /// Whether a person took part: the attempt was guided, or a person
    /// spoke after the agent's first step.
    pub intervened: bool,
}

impl Measures {
    /// The measures of `trajectory`, recorded by the trial `trial`.
    #[must_use]
    pub fn of(trajectory: &Trajectory, trial: &TrialResult) -> Self {
        let mut tool_calls = 0;
        let mut failed_calls = 0;
        let mut repeated_actions = 0;
        let mut seen: Vec<(String, String)> = Vec::new();
        let mut agent_spoke = false;
        let mut person_after_agent = false;
        // Step token counts add up only when every step that counted any
        // counted both kinds.
        let (mut step_tokens, mut steps_whole) = (None::<u64>, true);
        for step in &trajectory.steps {
            if step.source == StepOrigin::Agent {
                agent_spoke = true;
            } else if agent_spoke && is_person(step) {
                person_after_agent = true;
            }
            for call in step.tool_calls.iter().flatten() {
                tool_calls += 1;
                let key = (call.function_name.clone(), call.arguments.to_string());
                if seen.contains(&key) {
                    repeated_actions += 1;
                } else {
                    seen.push(key);
                }
            }
            if tool_failed(step) {
                failed_calls += step
                    .observation
                    .iter()
                    .flat_map(|o| &o.results)
                    .filter(|r| {
                        r.extra
                            .as_ref()
                            .and_then(|e| e.get("is_error"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    })
                    .count() as u64;
            }
            if let Some(metrics) = &step.metrics {
                match (metrics.prompt_tokens, metrics.completion_tokens) {
                    (Some(p), Some(c)) => step_tokens = Some(step_tokens.unwrap_or(0) + p + c),
                    (None, None) => {}
                    _ => steps_whole = false,
                }
            }
        }
        let usage = &trial.usage;
        let tokens = usage
            .prompt_tokens
            .zip(usage.completion_tokens)
            .map(|(p, c)| p + c)
            .or_else(|| step_tokens.filter(|_| steps_whole));
        Self {
            tool_calls,
            failed_calls,
            repeated_actions,
            tokens,
            duration_seconds: seconds_between(
                trial.started_at.as_deref(),
                trial.finished_at.as_deref(),
            ),
            intervened: trial.guided || person_after_agent,
        }
    }
}

/// Seconds from `start` to `end` (RFC 3339), when both parse and the end
/// is not before the start.
fn seconds_between(start: Option<&str>, end: Option<&str>) -> Option<f64> {
    let (start, end) = (parse_utc(start?)?, parse_utc(end?)?);
    (end >= start).then_some(end - start)
}

/// The latest grades of a trajectory under one grading policy, as a
/// decision model and a policy's grading requirements read them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GradeSummary {
    /// The grading policy's name.
    pub policy: String,
    /// Its digest.
    pub digest: Digest,
    /// Each criterion's score; absent when not measured.
    pub scores: BTreeMap<String, Option<f64>>,
}

/// A trajectory as a grader or a decision model is given it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurationItem {
    /// Always [`ITEM_SCHEMA`].
    pub schema: String,
    /// The trial, its run named relative to the project when inside it.
    pub trial: TrialName,
    /// The task's id.
    pub task: String,
    /// The slot's index.
    pub index: u32,
    /// The physical attempt.
    pub attempt: u32,
    /// The digest of the recorded trace.
    pub trace: Digest,
    /// The verifier's verdict; none when the trial was not counted.
    pub verified: Option<bool>,
    /// What code measures of it.
    pub measures: Measures,
    /// Its latest grades under the policy's grading policy, for a decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grade: Option<GradeSummary>,
    /// The model reference the asked role was bound to, for a decision: a
    /// change of model is a change of what was asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The recorded trajectory.
    pub trajectory: Trajectory,
}

impl CurationItem {
    /// The item of the trial `trial` (named `name`) and its recorded
    /// trajectory, whose trace has the digest `trace`.
    #[must_use]
    pub fn new(
        name: TrialName,
        trial: &TrialResult,
        trace: Digest,
        trajectory: Trajectory,
    ) -> Self {
        Self {
            schema: ITEM_SCHEMA.into(),
            trial: name,
            task: trial.task.clone(),
            index: trial.slot.slot,
            attempt: trial.attempt,
            trace,
            verified: trial.grade.passed,
            measures: Measures::of(&trajectory, trial),
            grade: None,
            model: None,
            trajectory,
        }
    }

    /// What was asked: the digest of the whole item.
    #[must_use]
    pub fn digest(&self) -> Digest {
        digest_of(self)
    }

    /// The identifier of the message of step `step`.
    #[must_use]
    pub fn message(&self, step: u64) -> MessageId {
        MessageId::new(self.trace.clone(), step)
    }

    /// The trajectory as a model reads it: each message by its identifier,
    /// who spoke, what was said (cut at [`MAX_MESSAGE_CHARS`]), the tools
    /// called and whether a call failed; with the verdict and the measures.
    #[must_use]
    pub fn view(&self) -> Value {
        let messages: Vec<Value> = self
            .trajectory
            .steps
            .iter()
            .map(|step| {
                let text = match step.message.as_text() {
                    Some(text) => cut(text),
                    None => "(not text)".to_owned(),
                };
                let calls: Vec<Value> = step
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(|c| json!({"tool": c.function_name, "arguments": cut(&c.arguments.to_string())}))
                    .collect();
                let results: Vec<Value> = step
                    .observation
                    .iter()
                    .flat_map(|o| &o.results)
                    .map(|r| {
                        let text = r
                            .content
                            .as_ref()
                            .and_then(|c| c.as_text())
                            .map_or_else(String::new, cut);
                        let failed = r
                            .extra
                            .as_ref()
                            .and_then(|e| e.get("is_error"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        json!({"result": text, "failed": failed})
                    })
                    .collect();
                json!({
                    "message": self.message(step.step_id).to_string(),
                    "from": match step.source {
                        StepOrigin::System => "system",
                        StepOrigin::User => "user",
                        StepOrigin::Agent => "agent",
                    },
                    "text": text,
                    "tool_calls": calls,
                    "results": results,
                })
            })
            .collect();
        json!({
            "task": self.task,
            "verified": self.verified,
            "measures": self.measures,
            "grade": self.grade,
            "messages": messages,
        })
    }
}

fn cut(text: &str) -> String {
    match text.char_indices().nth(MAX_MESSAGE_CHARS) {
        Some((at, _)) => format!("{} [cut]", &text[..at]),
        None => text.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trajectory(steps: Value) -> Trajectory {
        serde_json::from_value(json!({
            "schema_version": "ATIF-v1.6",
            "agent": {"name": "sven", "version": "1"},
            "steps": steps,
        }))
        .unwrap()
    }

    fn trial(extra: Value) -> TrialResult {
        let mut base = json!({
            "schema": "splinter.trial/v1",
            "slot": {"pass": "local", "task": "t", "slot": 0},
            "attempt": 0, "task": "t", "task_digest": Digest::of(b"t"),
            "agent": {"name": "sven", "version": "1", "invocation": Digest::of(b"sven")},
            "grade": {"status": "graded", "counted": true, "score": 1.0, "passed": true,
                      "metrics": {}, "vetoes": []},
            "native_dir": "n", "native": [], "usage": {},
        });
        if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
            b.extend(e.clone());
        }
        serde_json::from_value(base).unwrap()
    }

    #[test]
    fn code_measures_calls_failures_repeats_tokens_time_and_a_person_and_leaves_absent_unmeasured()
    {
        let call = |id: &str, arg: &str| json!({"tool_call_id": id, "function_name": "sh", "arguments": {"cmd": arg}});
        let t = trajectory(json!([
            {"step_id": 1, "source": "user", "message": "do it"},
            {"step_id": 2, "source": "agent", "message": "", "tool_calls": [call("a", "ls"), call("b", "ls")],
             "observation": {"results": [{"source_call_id": "a", "content": "x"},
                                          {"source_call_id": "b", "content": "no", "extra": {"is_error": true}}]},
             "metrics": {"prompt_tokens": 10, "completion_tokens": 5}},
            {"step_id": 3, "source": "user", "message": "no, the other file"},
            {"step_id": 4, "source": "agent", "message": "done", "tool_calls": [call("c", "cat")]},
        ]));
        let measured = Measures::of(
            &t,
            &trial(
                json!({"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:01:30Z"}),
            ),
        );
        assert_eq!(measured.tool_calls, 3);
        assert_eq!(measured.failed_calls, 1);
        assert_eq!(measured.repeated_actions, 1);
        assert_eq!(measured.tokens, Some(15));
        assert_eq!(measured.duration_seconds, Some(90.0));
        assert!(measured.intervened, "a person spoke after the agent");

        let quiet = trajectory(json!([
            {"step_id": 1, "source": "user", "message": "do it"},
            {"step_id": 2, "source": "agent", "message": "done"},
        ]));
        let measured = Measures::of(&quiet, &trial(json!({})));
        assert_eq!(
            measured.tokens, None,
            "no tokens recorded is not zero tokens"
        );
        assert_eq!(measured.duration_seconds, None);
        assert!(!measured.intervened);
        let guided = Measures::of(&quiet, &trial(json!({"guided": true})));
        assert!(guided.intervened, "a guided attempt had a person in it");
    }
}
