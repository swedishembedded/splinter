// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The attempts running now across the project's runs, and the one followed
//! live: what the Attempts view shows. Every string is sanitised by the
//! reader that built it.

use super::RunId;
use crate::value::Reading;

/// Where a running attempt stands, as its socket answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveState {
    /// Its session is running a turn.
    Running,
    /// Its session waits for the next message.
    Idle,
    /// Its socket serves the session, which did not say its state.
    Live,
    /// Its session cannot be reached any more; it has no result, so it is
    /// not a success.
    Gone,
    /// It never served a live session.
    Unavailable,
}

impl LiveState {
    /// Its word.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Idle => "idle",
            Self::Live => "live",
            Self::Gone => "gone",
            Self::Unavailable => "no live view",
        }
    }

    /// Whether its session can be followed, corrected and attached to.
    #[must_use]
    pub fn reachable(self) -> bool {
        matches!(self, Self::Running | Self::Idle | Self::Live)
    }
}

/// One attempt running now.
#[derive(Clone, Debug, PartialEq)]
pub struct AttemptRow {
    /// Its run.
    pub run: RunId,
    /// Its name in the run (`stage/task#slot.attempt`).
    pub name: String,
    /// Its stage.
    pub stage: String,
    /// Its task.
    pub task: String,
    /// Where it stands.
    pub state: LiveState,
    /// Why it is gone or has no live view.
    pub reason: Option<String>,
    /// The agent.
    pub agent: Option<String>,
    /// The model.
    pub model: Option<String>,
    /// The sandbox provider, and the image when it names one.
    pub environment: Option<String>,
    /// Seconds since it started, when its start was recorded.
    pub elapsed: Reading<f64>,
    /// Its session's durable id, when it served one.
    pub session_id: Option<String>,
    /// Where the status endpoint it is read through answers, when its run's
    /// controller is on another host: the endpoint only reads, so such an
    /// attempt is followed here but corrected and attached to on its host.
    pub endpoint: Option<String>,
}

/// The key of a followed attempt.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LiveKey {
    /// Its run.
    pub run: RunId,
    /// Its name in the run.
    pub attempt: String,
}

/// Who a line of a live session is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveWho {
    /// The task, or a message of the person's from another client.
    User,
    /// A person's correction delivered to the running turn.
    Correction,
    /// The model's answer.
    Assistant,
    /// A tool call, with its result once one came.
    Tool,
    /// A tool call that failed.
    ToolFailed,
    /// An error of the session.
    Error,
}

impl LiveWho {
    /// Its word.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Correction => "correction",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::ToolFailed => "tool failed",
            Self::Error => "error",
        }
    }
}

/// One line of a followed session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveLine {
    /// Its position in what is held.
    pub index: usize,
    /// Who.
    pub who: LiveWho,
    /// What, on one line.
    pub text: String,
}

/// A followed attempt's session, as far as it was followed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveView {
    /// The session's id, once it named itself.
    pub session_id: Option<String>,
    /// Its state's word, once reported.
    pub state: Option<String>,
    /// Its messages, tool calls and results and errors, oldest first.
    pub lines: Vec<LiveLine>,
    /// How many older lines were let go of.
    pub earlier: usize,
    /// The answer being written, while it streams.
    pub writing: Option<String>,
    /// Input tokens counted, once reported.
    pub input_tokens: Option<u64>,
    /// Output tokens counted, once reported.
    pub output_tokens: Option<u64>,
    /// Events were lost: what is held is incomplete.
    pub incomplete: bool,
    /// Corrections delivered.
    pub corrections: usize,
    /// Why following stopped, once it did (`None` while it goes on; the
    /// session's end is a normal stop).
    pub ended: Option<String>,
}
