// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces where a click can never act on a
// row that moved, for its clients. If your team needs expertise in robust
// interactive tools, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The stable identities a frame draws and input addresses: views, panes,
//! rows, columns and splitters. A selection is held by identity, never by
//! position, so rows that change under it never move it to another object.

use crate::model::{RunId, TrialKey};

/// A top-level view, one tab of the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum View {
    /// The project's runs and the selected run's stages.
    Runs,
    /// One attempt stage's trials.
    Trials,
    /// One trial's conversation.
    Conversation,
    /// One run's event trail.
    Events,
    /// One training stage's curves.
    Training,
}

impl View {
    /// Every view, in tab order.
    pub const ALL: [View; 5] = [
        View::Runs,
        View::Trials,
        View::Conversation,
        View::Events,
        View::Training,
    ];

    /// The tab's title.
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            View::Runs => "Runs",
            View::Trials => "Trials",
            View::Conversation => "Conversation",
            View::Events => "Events",
            View::Training => "Training",
        }
    }

    /// Its name on the command line (`:view NAME`, or the name alone).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            View::Runs => "runs",
            View::Trials => "trials",
            View::Conversation => "conversation",
            View::Events => "events",
            View::Training => "training",
        }
    }

    /// The panes that take the focus, in focus order (the trial summary
    /// and the plot follow their table's selection and take none).
    #[must_use]
    pub fn panes(self) -> &'static [Pane] {
        match self {
            View::Runs => &[Pane::Runs, Pane::Stages],
            View::Trials => &[Pane::Trials],
            View::Conversation => &[Pane::Conversation],
            View::Events => &[Pane::Events],
            View::Training => &[Pane::Series],
        }
    }
}

/// A region of a view that holds a selection of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Pane {
    /// The run list.
    Runs,
    /// The selected run's stage tree.
    Stages,
    /// The trials table.
    Trials,
    /// The selected trial's summary.
    Preview,
    /// The conversation.
    Conversation,
    /// The event trail.
    Events,
    /// A training stage's series.
    Series,
    /// The selected series, plotted.
    Plot,
}

impl Pane {
    /// The pane's title.
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Pane::Runs => "Runs",
            Pane::Stages => "Stages",
            Pane::Trials => "Trials",
            Pane::Preview => "Trial",
            Pane::Conversation => "Conversation",
            Pane::Events => "Events",
            Pane::Series => "Series",
            Pane::Plot => "Plot",
        }
    }
}

/// One row as a pane draws it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowId {
    /// A run.
    Run(RunId),
    /// A stage, by key.
    Stage(String),
    /// A stage's slots in one state (a child of the stage in the tree).
    Slots(String, String),
    /// A trial.
    Trial(TrialKey),
    /// A conversation step, by index.
    Step(usize),
    /// An event, by its position in the trail.
    Event(usize),
    /// A training series, by name.
    Series(String),
    /// A line of a pane that holds text, not objects.
    Line(usize),
}

/// A draggable border between two panes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SplitId {
    /// Between the run list and the stage tree.
    Runs,
    /// Between the trials table and the trial summary.
    Trials,
    /// Between the series table and the plot.
    Training,
}

impl SplitId {
    /// Where the border sits by default, in thousandths of its layout.
    #[must_use]
    pub fn default_permille(self) -> u16 {
        match self {
            SplitId::Runs => 450,
            SplitId::Trials => 700,
            SplitId::Training => 450,
        }
    }
}

/// A table column, named as the filter language and `:sort` name it.
pub type ColumnId = &'static str;
