// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! A live session's events folded into what a person reads: the last
//! [`MAX_ENTRIES`] messages, tool calls and results, the message being
//! written, the session's state, the tokens counted and the errors seen.
//!
//! Bounded: each text is cut at [`MAX_TEXT`] bytes and older entries are
//! let go of, which [`Transcript::earlier`] counts. A transcript that lost
//! events (the follower fell behind, or the stream dropped some) says it is
//! incomplete; a token total is absent until a request reported one, never
//! `0`.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::event::{LiveEvent, SessionState};

/// The most entries a transcript holds.
pub const MAX_ENTRIES: usize = 200;
/// The longest text an entry holds, in bytes.
pub const MAX_TEXT: usize = 8 * 1024;

/// One thing a person reads in a live session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Entry {
    /// A message: `user`, `assistant`, or `human` (a person's correction
    /// delivered to the running turn, or a message sent from another
    /// client).
    Message {
        /// Who.
        role: String,
        /// What.
        text: String,
    },
    /// A tool call, with its result once one came.
    Tool {
        /// The call's id.
        id: String,
        /// The tool.
        name: String,
        /// Its arguments as text.
        arguments: String,
        /// The result's text, once it came.
        result: Option<String>,
        /// Whether the tool failed.
        failed: bool,
    },
    /// An error the session reported.
    Error(String),
}

/// A live session as a person reads it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    /// The session's id, once the socket named it.
    pub session_id: Option<String>,
    /// Its state, once reported.
    pub state: Option<SessionState>,
    /// The entries, oldest first.
    pub entries: VecDeque<Entry>,
    /// How many older entries were let go of.
    pub earlier: usize,
    /// The model's answer being written, while it streams.
    pub writing: String,
    /// Input tokens counted, once a request reported some.
    pub input_tokens: Option<u64>,
    /// Output tokens counted, once a request reported some.
    pub output_tokens: Option<u64>,
    /// Events were lost: the transcript is incomplete.
    pub incomplete: bool,
    /// How many corrections were delivered to the running turn.
    pub corrections: usize,
}

fn cut(text: &str) -> String {
    if text.len() <= MAX_TEXT {
        return text.to_owned();
    }
    let mut end = MAX_TEXT;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

impl Transcript {
    fn push(&mut self, entry: Entry) {
        self.entries.push_back(entry);
        while self.entries.len() > MAX_ENTRIES {
            self.entries.pop_front();
            self.earlier += 1;
        }
    }

    fn message(&mut self, role: &str, text: &str) {
        self.push(Entry::Message {
            role: role.to_owned(),
            text: cut(text),
        });
    }

    /// Folds `event` in.
    pub fn apply(&mut self, event: &LiveEvent) {
        match event {
            LiveEvent::Session { id, state } => {
                self.session_id = Some(id.clone());
                if state.is_some() {
                    self.state = *state;
                }
            }
            LiveEvent::History(entries) => {
                // A reconnect sends the conversation again: it replaces what
                // is held, which may have missed what happened meanwhile.
                self.entries.clear();
                self.earlier = 0;
                self.writing.clear();
                for (role, text) in entries {
                    self.message(role, text);
                }
            }
            LiveEvent::UserMessage(text) => self.message("human", text),
            LiveEvent::Steered(text) => {
                self.corrections += 1;
                self.message("human", text);
            }
            LiveEvent::TextDelta(chunk) => {
                if self.writing.len() < MAX_TEXT {
                    self.writing.push_str(chunk);
                }
            }
            LiveEvent::Text(text) => {
                self.writing.clear();
                self.message("assistant", text);
            }
            LiveEvent::ToolCall {
                id,
                name,
                arguments,
            } => self.push(Entry::Tool {
                id: id.clone(),
                name: name.clone(),
                arguments: cut(&arguments.to_string()),
                result: None,
                failed: false,
            }),
            LiveEvent::ToolResult {
                id,
                name,
                output,
                is_error,
            } => {
                let open = self.entries.iter_mut().rev().find_map(|e| match e {
                    Entry::Tool {
                        id: call,
                        result,
                        failed,
                        ..
                    } if call == id && result.is_none() => Some((result, failed)),
                    _ => None,
                });
                match open {
                    Some((result, failed)) => {
                        *result = Some(cut(output));
                        *failed = *is_error;
                    }
                    None => self.push(Entry::Tool {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: String::new(),
                        result: Some(cut(output)),
                        failed: *is_error,
                    }),
                }
            }
            LiveEvent::Tokens { input, output } => {
                if let Some(n) = input {
                    *self.input_tokens.get_or_insert(0) += n;
                }
                if let Some(n) = output {
                    *self.output_tokens.get_or_insert(0) += n;
                }
            }
            LiveEvent::TurnComplete => self.writing.clear(),
            LiveEvent::Error(text) => self.push(Entry::Error(cut(text))),
            LiveEvent::State(state) => self.state = Some(*state),
            LiveEvent::Dropped(_) => self.incomplete = true,
            LiveEvent::Refused { code, message } => {
                self.push(Entry::Error(cut(&format!("refused ({code}): {message}"))));
            }
        }
    }

    /// The last message, or the one being written.
    #[must_use]
    pub fn current_message(&self) -> Option<&str> {
        if !self.writing.is_empty() {
            return Some(&self.writing);
        }
        self.entries.iter().rev().find_map(|e| match e {
            Entry::Message { text, .. } => Some(text.as_str()),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transcript_holds_calls_with_their_results_corrections_and_tokens_and_stays_bounded() {
        let mut t = Transcript::default();
        t.apply(&LiveEvent::History(vec![("user".into(), "go".into())]));
        t.apply(&LiveEvent::ToolCall {
            id: "c".into(),
            name: "shell".into(),
            arguments: serde_json::json!({"cmd": "ls"}),
        });
        assert!(t.input_tokens.is_none(), "unmeasured is absent");
        t.apply(&LiveEvent::Tokens {
            input: Some(5),
            output: None,
        });
        t.apply(&LiveEvent::ToolResult {
            id: "c".into(),
            name: "shell".into(),
            output: "a b".into(),
            is_error: false,
        });
        t.apply(&LiveEvent::Steered("stop".into()));
        t.apply(&LiveEvent::TextDelta("Stop".into()));
        assert_eq!(t.current_message(), Some("Stop"));
        t.apply(&LiveEvent::Text("Stopped.".into()));
        assert_eq!(t.entries.len(), 4);
        assert!(matches!(&t.entries[1], Entry::Tool { result: Some(r), .. } if r == "a b"));
        assert_eq!(t.corrections, 1);
        assert_eq!((t.input_tokens, t.output_tokens), (Some(5), None));
        assert_eq!(t.current_message(), Some("Stopped."));
        assert!(!t.incomplete);
        t.apply(&LiveEvent::Dropped(3));
        assert!(t.incomplete);
        for i in 0..MAX_ENTRIES + 5 {
            t.apply(&LiveEvent::Text("x".repeat(if i == 0 {
                MAX_TEXT * 2
            } else {
                1
            })));
        }
        assert_eq!(t.entries.len(), MAX_ENTRIES);
        assert_eq!(t.earlier, 9);
    }
}
