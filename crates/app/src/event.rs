// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces whose every reaction is a pure
// function of what happened, for its clients. If your team needs expertise
// in testable interactive software, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What reaches the reducer and what it asks the event loop to do.

use std::collections::BTreeSet;

use crate::control::{Outcome, Request};
use crate::input::{Key, MouseAction};
use crate::model::RunId;
pub use crate::model::{Subscription, Update};

/// Something that happened.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A key was pressed.
    Key(Key),
    /// The mouse acted on something drawn in the last frame.
    Mouse(MouseAction),
    /// The terminal has this size now.
    Resize {
        /// Columns.
        width: u16,
        /// Rows.
        height: u16,
    },
    /// The model changed (updates were applied to it).
    Data,
    /// Time passed; nothing else happened.
    Tick,
    /// A request to the project came to this.
    Controlled(Outcome),
}

/// What the reducer asks the event loop to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Keep exactly these reads running.
    Subscribe(BTreeSet<Subscription>),
    /// Read this subscription again now, instead of at its next poll:
    /// what it reads was just changed.
    Reread(Subscription),
    /// Hand the terminal back and stop until resumed.
    Suspend,
    /// End the session.
    Quit,
    /// Perform this request of the project, off the event loop's thread.
    Control(Request),
    /// Hand the terminal to `splinter play` for one session of `task` in
    /// the interactive stage `stage` of `run`, take it back, then continue
    /// the run as a detached job.
    Play {
        /// The run.
        run: RunId,
        /// The interactive stage.
        stage: String,
        /// The task played.
        task: String,
    },
    /// Hand the terminal to the running attempt `attempt` of `run` in
    /// sven's own interface (`splinter attempts attach`), and take it back
    /// when the person detaches; the attempt goes on.
    Attach {
        /// The run.
        run: RunId,
        /// The attempt, by its name in the run.
        attempt: String,
    },
}
