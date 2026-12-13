// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces whose every reaction is a pure
// function of what happened, for its clients. If your team needs expertise
// in testable interactive software, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What reaches the reducer and what it asks the event loop to do.

use std::collections::BTreeSet;

use crate::input::{Key, MouseAction};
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
}

/// What the reducer asks the event loop to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Keep exactly these reads running.
    Subscribe(BTreeSet<Subscription>),
    /// Hand the terminal back and stop until resumed.
    Suspend,
    /// End the session.
    Quit,
}
