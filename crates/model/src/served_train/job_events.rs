// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that follow long training
// jobs on a model service, for its clients. If your team needs expertise in
// reading a service's event streams and errors robustly, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What a brain job sends back, read: its server-sent events assembled from
//! the bytes of the stream and what each means for the job, and brain's error
//! bodies as the bounded reasons a failure carries (the text is the
//! server's, untrusted).

use std::sync::mpsc::Sender;

use serde_json::Value;

/// One server-sent event.
#[derive(Debug, PartialEq, Eq)]
pub struct Event {
    /// The `id:` field: the frame's sequence number.
    pub id: Option<u64>,
    /// The `event:` field.
    pub name: String,
    /// The `data:` field.
    pub data: String,
}

/// Splits a stream of bytes into [`Event`]s. Comments (keep-alives) and
/// fields it does not know are dropped; a line ends with `\n` or `\r\n`.
#[derive(Default)]
pub struct EventParser {
    buffer: String,
}

impl EventParser {
    /// Adds `chunk` and returns the events it completed.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<Event> {
        self.buffer.push_str(&String::from_utf8_lossy(chunk));
        self.buffer = self.buffer.replace("\r\n", "\n");
        let mut events = Vec::new();
        while let Some(end) = self.buffer.find("\n\n") {
            let block: String = self.buffer.drain(..end + 2).collect();
            let (mut id, mut name, mut data) = (None, String::new(), Vec::new());
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("id:") {
                    id = value.trim().parse().ok();
                } else if let Some(value) = line.strip_prefix("event:") {
                    name = value.trim().to_string();
                } else if let Some(value) = line.strip_prefix("data:") {
                    data.push(value.strip_prefix(' ').unwrap_or(value).to_string());
                }
            }
            if !name.is_empty() {
                events.push(Event {
                    id,
                    name,
                    data: data.join("\n"),
                });
            }
        }
        events
    }
}

/// The message of brain's error body, else the body.
pub(in crate::served_train) fn message_of(body: &str) -> String {
    match serde_json::from_str::<Value>(body) {
        Ok(v) if v["error"].is_object() => brain_reason(&v["error"]),
        _ => bounded(body),
    }
}

/// The most characters of brain's reason a failure carries.
pub(super) const REASON_CHARS: usize = 600;

/// Brain's `{"message", "code"}` error as the reason a failure carries: its
/// message verbatim, with the status it answered. The text is the server's,
/// untrusted: control characters become spaces and its length is bounded.
pub(super) fn brain_reason(error: &Value) -> String {
    let Some(message) = error["message"].as_str() else {
        return "brain gave no reason".into();
    };
    match error["code"].as_u64() {
        Some(code) => format!("brain answered {code}: {}", bounded(message)),
        None => format!("brain answered: {}", bounded(message)),
    }
}

/// `text` without control characters, cut to [`REASON_CHARS`] with `...`.
fn bounded(text: &str) -> String {
    let spaced: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let clean = spaced.trim();
    if clean.chars().count() <= REASON_CHARS {
        return clean.to_string();
    }
    let mut cut: String = clean.chars().take(REASON_CHARS).collect();
    cut.push_str("...");
    cut
}

/// How a job ended.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Ended {
    Succeeded,
    Cancelled,
    /// With the reason brain gave.
    Failed(String),
}

/// What one event means: `None` while the job goes on.
pub(super) fn handle(event: &Event, frames: &Sender<Value>) -> Option<Ended> {
    let data: Value = serde_json::from_str(&event.data).unwrap_or(Value::Null);
    match event.name.as_str() {
        "frame" => {
            let _ = frames.send(data);
            None
        }
        "done" => Some(match data["status"].as_str() {
            Some("succeeded") => Ended::Succeeded,
            Some("cancelled") => Ended::Cancelled,
            Some("failed") => Ended::Failed(brain_reason(&data["error"])),
            other => Ended::Failed(format!("it ended with the unknown status {other:?}")),
        }),
        _ => None,
    }
}
