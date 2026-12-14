// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! A live session's control events, read from the JSON lines
//! `sven attach --events` prints, into what a follower shows.
//!
//! Only what a follower shows is read: who said what, the tool calls and
//! their results, the tokens counted, the session's state, a person's
//! correction delivered, and the events the stream dropped. Every other
//! event is passed over. All text is the agent's, its tools' or a
//! person's, returned as it came (untrusted data).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The state a session reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionState {
    /// A turn is running.
    Running,
    /// Waiting for the next message.
    Idle,
    /// The run is over.
    Completed,
    /// The run was stopped.
    Cancelled,
}

impl SessionState {
    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "running" => Self::Running,
            "idle" => Self::Idle,
            "completed" => Self::Completed,
            "cancelled" => Self::Cancelled,
            _ => return None,
        })
    }

    /// Whether the run takes no more input.
    #[must_use]
    pub fn ended(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled)
    }

    /// The word for it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Idle => "idle",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One thing a live session did, as a follower shows it.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveEvent {
    /// The session the socket serves, and its state; every connection (a
    /// reconnect included) starts with it.
    Session {
        /// Its id.
        id: String,
        /// Its state.
        state: Option<SessionState>,
    },
    /// The conversation so far, sent once a follower attached (again after
    /// a reconnect).
    History(Vec<(String, String)>),
    /// A message of the person's sent from another client.
    UserMessage(String),
    /// A chunk of the model's answer as it streams.
    TextDelta(String),
    /// The model's whole answer.
    Text(String),
    /// A tool call the model asked for.
    ToolCall {
        /// The call's id.
        id: String,
        /// The tool.
        name: String,
        /// Its arguments, as the model wrote them.
        arguments: Value,
    },
    /// A tool call's result.
    ToolResult {
        /// The call it answers.
        id: String,
        /// The tool.
        name: String,
        /// The result's text.
        output: String,
        /// Whether the tool failed.
        is_error: bool,
    },
    /// A person's correction, delivered to the turn running.
    Steered(String),
    /// Tokens one model request counted (only what it reported).
    Tokens {
        /// Input tokens, when counted.
        input: Option<u64>,
        /// Output tokens, when counted.
        output: Option<u64>,
    },
    /// The turn ended.
    TurnComplete,
    /// A recoverable error of the session.
    Error(String),
    /// The session's state changed.
    State(SessionState),
    /// The stream could not deliver this many events: what a follower holds
    /// is incomplete from here.
    Dropped(u64),
    /// The socket refused a command.
    Refused {
        /// Its code (400, 404, 409, 429).
        code: u64,
        /// Why.
        message: String,
    },
}

impl LiveEvent {
    /// The event's kind, one word.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Session { .. } => "session",
            Self::History(_) => "history",
            Self::UserMessage(_) => "user_message",
            Self::TextDelta(_) => "text_delta",
            Self::Text(_) => "text",
            Self::ToolCall { .. } => "tool_call",
            Self::ToolResult { .. } => "tool_result",
            Self::Steered(_) => "steered",
            Self::Tokens { .. } => "tokens",
            Self::TurnComplete => "turn_complete",
            Self::Error(_) => "error",
            Self::State(_) => "state",
            Self::Dropped(_) => "dropped",
            Self::Refused { .. } => "refused",
        }
    }
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn count(value: &Value) -> Option<u64> {
    value.as_u64().filter(|n| *n > 0)
}

/// The event a session event (`{"Variant": payload}` or `"Variant"`)
/// carries, when a follower shows it.
fn session_event(event: &Value) -> Option<LiveEvent> {
    if let Some(unit) = event.as_str() {
        return (unit == "TurnComplete").then_some(LiveEvent::TurnComplete);
    }
    let (variant, payload) = event.as_object()?.iter().next()?;
    Some(match variant.as_str() {
        "UserMessage" => LiveEvent::UserMessage(text(payload)?),
        "TextDelta" => LiveEvent::TextDelta(text(payload)?),
        "TextComplete" => LiveEvent::Text(text(payload)?),
        "ToolCallStarted" => LiveEvent::ToolCall {
            id: text(&payload["id"]).unwrap_or_default(),
            name: text(&payload["name"])?,
            arguments: payload["args"].clone(),
        },
        "ToolCallFinished" => LiveEvent::ToolResult {
            id: text(&payload["call_id"]).unwrap_or_default(),
            name: text(&payload["tool_name"]).unwrap_or_default(),
            output: text(&payload["output"]).unwrap_or_default(),
            is_error: payload["is_error"].as_bool().unwrap_or(false),
        },
        "Steered" => LiveEvent::Steered(text(&payload["text"])?),
        "TokenUsage" => {
            let (input, output) = (count(&payload["input"]), count(&payload["output"]));
            if input.is_none() && output.is_none() {
                return None;
            }
            LiveEvent::Tokens { input, output }
        }
        "Error" => LiveEvent::Error(text(payload)?),
        "EventsDropped" => LiveEvent::Dropped(payload["count"].as_u64().unwrap_or(1)),
        _ => return None,
    })
}

/// The event one line of `sven attach --events` carries, when a follower
/// shows it; `None` for one it passes over or a line that is not an event.
#[must_use]
pub fn parse_line(line: &str) -> Option<LiveEvent> {
    let event: Value = serde_json::from_str(line).ok()?;
    match event["type"].as_str()? {
        "session_list" => {
            let session = event["sessions"].get(0)?;
            Some(LiveEvent::Session {
                id: text(&session["id"])?,
                state: session["state"].as_str().and_then(SessionState::parse),
            })
        }
        "history" => Some(LiveEvent::History(
            event["entries"]
                .as_array()?
                .iter()
                .filter_map(|e| Some((text(&e["role"])?, text(&e["text"])?)))
                .collect(),
        )),
        "session" => session_event(&event["event"]),
        "session_state" => event["state"]
            .as_str()
            .and_then(SessionState::parse)
            .map(LiveEvent::State),
        "events_dropped" => Some(LiveEvent::Dropped(event["count"].as_u64().unwrap_or(1))),
        "node_error" => Some(LiveEvent::Refused {
            code: event["code"].as_u64().unwrap_or(0),
            message: text(&event["message"]).unwrap_or_default(),
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_events_a_follower_shows_are_read_and_the_rest_passed_over() {
        let lines = [
            r#"{"type":"session_list","sessions":[{"id":"s-1","state":"running"}]}"#,
            r#"{"type":"history","session_id":"s-1","entries":[{"role":"user","text":"go"}]}"#,
            r#"{"type":"session","event":{"ToolCallStarted":{"id":"c","name":"shell","args":{"shell_command":"ls"}}}}"#,
            r#"{"type":"session","event":{"Transition":{"from":"Idle","to":"Generating"}}}"#,
            r#"{"type":"session","event":{"TokenUsage":{"input":0,"output":0}}}"#,
            r#"{"type":"session","event":{"TokenUsage":{"input":5,"output":0}}}"#,
            r#"{"type":"session","event":{"Steered":{"text":"fix it"}}}"#,
            r#"{"type":"session","event":"TurnComplete"}"#,
            r#"{"type":"session_state","state":"completed"}"#,
            "not json",
        ];
        let events: Vec<_> = lines.iter().filter_map(|l| parse_line(l)).collect();
        assert_eq!(
            events,
            [
                LiveEvent::Session {
                    id: "s-1".into(),
                    state: Some(SessionState::Running)
                },
                LiveEvent::History(vec![("user".into(), "go".into())]),
                LiveEvent::ToolCall {
                    id: "c".into(),
                    name: "shell".into(),
                    arguments: serde_json::json!({"shell_command": "ls"})
                },
                LiveEvent::Tokens {
                    input: Some(5),
                    output: None
                },
                LiveEvent::Steered("fix it".into()),
                LiveEvent::TurnComplete,
                LiveEvent::State(SessionState::Completed),
            ]
        );
    }
}
