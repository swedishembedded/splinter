// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research tools that let a person follow
// evidence and find their way back, for its clients. If your team needs
// expertise in navigable data interfaces, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Where the person is, and the way back and forward.
//!
//! A [`Location`] names a view and the run, stage and trial it shows. Each
//! pane remembers its own selection, scroll, sort and filter per subject
//! (the state keeps them), so going back to a location finds it as it was
//! left.

use crate::ids::View;
use crate::model::{RunId, TrialKey};

/// The most locations kept in each direction.
pub const HISTORY_LIMIT: usize = 100;

/// A view and what it shows.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Location {
    /// The view.
    pub view: View,
    /// The run in focus.
    pub run: Option<RunId>,
    /// The attempt stage whose trials are shown.
    pub stage: Option<String>,
    /// The trial whose conversation is shown.
    pub trial: Option<TrialKey>,
    /// The training stage whose curves are shown.
    pub training: Option<String>,
}

impl Location {
    /// The runs view, nothing chosen yet.
    #[must_use]
    pub fn start() -> Self {
        Self {
            view: View::Runs,
            run: None,
            stage: None,
            trial: None,
            training: None,
        }
    }
}

/// Back and forward, bounded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct History {
    back: Vec<Location>,
    forward: Vec<Location>,
}

impl History {
    /// Leaving `from` for a new location: it is where back returns to, and
    /// the forward list is dropped.
    pub fn leave(&mut self, from: Location) {
        if self.back.last() != Some(&from) {
            self.back.push(from);
        }
        if self.back.len() > HISTORY_LIMIT {
            self.back.remove(0);
        }
        self.forward.clear();
    }

    /// The location before `current`, which becomes the next forward.
    pub fn back(&mut self, current: Location) -> Option<Location> {
        let to = self.back.pop()?;
        self.forward.push(current);
        if self.forward.len() > HISTORY_LIMIT {
            self.forward.remove(0);
        }
        Some(to)
    }

    /// The location after `current`, which becomes the next back.
    pub fn forward(&mut self, current: Location) -> Option<Location> {
        let to = self.forward.pop()?;
        self.back.push(current);
        Some(to)
    }

    /// How many locations back leads through.
    #[must_use]
    pub fn depth(&self) -> (usize, usize) {
        (self.back.len(), self.forward.len())
    }
}
