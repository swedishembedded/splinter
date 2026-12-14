// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements readers of agent trajectories that render
// any recorded conversation faithfully, for its clients. If your team needs
// expertise in agent observability, you can procure our services by sending
// an email to info@swedishembedded.com.

//! An ATIF trajectory read as steps, from its JSON: each step's source,
//! model, message (text, or content parts), reasoning, tool calls and the
//! results its observation pairs with them. Read as data, field by field,
//! so a field this build does not know is kept in the step's raw form and
//! nothing outside the agent adapters links an agent runtime.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::Value;
use splinter_sdk::factory::view;
use splinter_sdk::vocabulary::factory::product::TrialResult;

use super::{inside, RunDirectories, MAX_TRAJECTORY_BYTES};
use crate::model::{Role, Step, ToolCall, TrialKey};
use crate::sanitize::{clean, clean_line};

impl RunDirectories {
    pub(super) fn trial_of(&self, key: &TrialKey) -> Result<(PathBuf, TrialResult), String> {
        let view = self.stage_dir(&key.run, &key.stage)?;
        let trials = view::trials_of(&view).map_err(|e| e.to_string())?;
        let trial = trials
            .into_iter()
            .find(|t| {
                t.slot.pass == key.pass
                    && t.task == key.task
                    && t.slot.slot == key.slot
                    && t.attempt == key.attempt
            })
            .ok_or_else(|| {
                format!(
                    "no trial {} in {}",
                    clean_line(&key.label()),
                    clean_line(&key.stage)
                )
            })?;
        Ok((view, trial))
    }

    pub(super) fn steps(&self, key: &TrialKey) -> Result<Arc<Vec<Step>>, String> {
        if let Ok(guard) = self.parsed.lock() {
            if let Some((held, steps)) = guard.as_ref() {
                if held == key {
                    return Ok(Arc::clone(steps));
                }
            }
        }
        let (view, trial) = self.trial_of(key)?;
        let trace = trial
            .trace
            .ok_or_else(|| "the trial recorded no trajectory".to_owned())?;
        let path = inside(&view, &self.dir(&key.run)?, &trace.path)?;
        let size = std::fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if size > MAX_TRAJECTORY_BYTES {
            return Err(format!(
                "the trajectory is {size} bytes, more than the {MAX_TRAJECTORY_BYTES} read"
            ));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("the trajectory is not JSON: {e}"))?;
        let steps = Arc::new(steps(&value)?);
        if let Ok(mut guard) = self.parsed.lock() {
            *guard = Some((key.clone(), Arc::clone(&steps)));
        }
        Ok(steps)
    }
}

/// The steps of the trajectory `value`, each person's intervention marked
/// and every later step related to the latest one before it.
///
/// # Errors
/// It holds no list of steps.
pub fn steps(value: &Value) -> Result<Vec<Step>, String> {
    let steps = value
        .get("steps")
        .and_then(Value::as_array)
        .ok_or_else(|| "the trajectory holds no steps".to_owned())?;
    let mut latest: Option<String> = None;
    Ok(steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut step = step(i, s);
            step.after_intervention.clone_from(&latest);
            if step.intervention.is_some() {
                latest = Some(step.id.clone());
            }
            step
        })
        .collect())
}

/// A person's intervention `s` records (sven's `extra.sven.intervention` on
/// a user step), in words.
fn intervention(s: &Value) -> Option<String> {
    if s.get("source").and_then(Value::as_str) != Some("user") {
        return None;
    }
    let mark = s.pointer("/extra/sven/intervention")?.as_object()?;
    let delivery = match mark.get("delivery").and_then(Value::as_str) {
        Some("steer") => "steered into the running turn".to_owned(),
        Some("message") => "sent as the next message".to_owned(),
        Some(other) => format!("delivered as {}", clean_line(other)),
        None => "delivered".to_owned(),
    };
    let sent = mark
        .get("sent_at")
        .and_then(Value::as_array)
        .and_then(|times| times.first())
        .and_then(Value::as_str)
        .map(|at| format!(", sent {}", clean_line(at)))
        .unwrap_or_default();
    Some(format!("{delivery}{sent}"))
}

fn text_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p.get("type").and_then(Value::as_str) {
                Some("text") | None => p
                    .get("text")
                    .and_then(Value::as_str)
                    .map_or_else(|| text_of(p), str::to_owned),
                Some(other) => format!("[{other}]"),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn pretty(value: &Value) -> String {
    match value {
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(parsed @ (Value::Object(_) | Value::Array(_))) => pretty(&parsed),
            _ => s.clone(),
        },
        other => serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string()),
    }
}

fn step(index: usize, s: &Value) -> Step {
    let id = match s.get("step_id") {
        Some(Value::String(id)) => id.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => (index + 1).to_string(),
    };
    let role = match s.get("source").and_then(Value::as_str) {
        Some("user") => Role::User,
        Some("agent") => Role::Agent,
        Some("system") => Role::System,
        Some(other) => Role::Other(clean_line(other)),
        None => Role::Other("unknown".into()),
    };
    let results: Vec<(String, String)> = s
        .pointer("/observation/results")
        .and_then(Value::as_array)
        .map(|rs| {
            rs.iter()
                .map(|r| {
                    let call = r
                        .get("source_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    (
                        call.to_owned(),
                        text_of(r.get("content").unwrap_or(&Value::Null)),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let calls = s
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .map(|c| {
                    let id = c
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let result = results
                        .iter()
                        .find(|(call, _)| *call == id)
                        .map(|(_, r)| clean(r));
                    ToolCall {
                        name: clean_line(
                            c.get("function_name")
                                .and_then(Value::as_str)
                                .unwrap_or("?"),
                        ),
                        arguments: clean(&pretty(c.get("arguments").unwrap_or(&Value::Null))),
                        result,
                        id: clean_line(&id),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let reasoning = s
        .get("reasoning_content")
        .map(text_of)
        .filter(|r| !r.trim().is_empty())
        .map(|r| clean(&r));
    Step {
        index,
        id: clean_line(&id),
        role,
        model: s.get("model_name").and_then(Value::as_str).map(clean_line),
        text: clean(&text_of(s.get("message").unwrap_or(&Value::Null))),
        reasoning,
        calls,
        intervention: intervention(s),
        after_intervention: None,
        raw_json: clean(&serde_json::to_string_pretty(s).unwrap_or_default()),
        raw_yaml: clean(&serde_yaml::to_string(s).unwrap_or_default()),
    }
}
