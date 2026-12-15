// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interactive research tools whose whole
// state is one value a test can drive, for its clients. If your team needs
// expertise in testable interface architecture, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The interface's state: one value, owned by one thread, changed only by
//! [`crate::reduce`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::control::{Request, Undo};
use crate::document::DocumentForm;
use crate::event::Subscription;
use crate::filter::FilterError;
use crate::form::RunForm;
use crate::history::XAxis;
use crate::ids::{ColumnId, Pane, RowId, SplitId, View};
use crate::input::Key;
use crate::menu::Menu;
use crate::model::{Disposition, Marking, MessageId, RecordSplit, RunId, TrialKey};
use crate::nav::{History, Location};

/// What the keyboard is doing.
#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    /// Commands.
    Normal,
    /// Typing a search.
    Search {
        /// The text so far.
        text: String,
    },
    /// Typing a filter, applied as it parses.
    Filter {
        /// The text so far.
        text: String,
        /// Why it does not parse yet.
        error: Option<FilterError>,
        /// The filter in force when the prompt opened, restored on Esc.
        before: Option<String>,
    },
    /// Typing a command.
    Command {
        /// The text so far.
        text: String,
    },
    /// The help screen.
    Help {
        /// Lines scrolled.
        scroll: usize,
    },
    /// A context menu.
    Menu(Menu),
    /// The form a run is started or forked from.
    Form(Box<RunForm>),
    /// A document edited as a form beside its YAML.
    Document(Box<DocumentForm>),
    /// An action that waits for a yes.
    Confirm(Confirm),
    /// A review decision's note being typed.
    Note(Note),
    /// The reason for a disposition of messages, or a note about them,
    /// being typed.
    Reason(Reason),
    /// A result read whole.
    Report(Report),
}

/// An action that waits for a yes, with the run it was asked for as it was
/// drawn when the dialog opened: if the run in focus is another by the
/// time the yes comes, nothing is done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Confirm {
    /// What it asks.
    pub title: String,
    /// What the action does, in lines.
    pub lines: Vec<String>,
    /// What is done on yes.
    pub request: Request,
    /// The run the dialog was opened on.
    pub drawn: RunId,
}

/// A review decision waiting for its note.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    /// The run it concerns.
    pub run: RunId,
    /// What it concerns.
    pub target: String,
    /// The note so far.
    pub text: String,
}

/// What a typed reason is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasonFor {
    /// Setting the messages to a disposition, or restoring them.
    Disposition(Marking),
    /// A note about the messages.
    Note,
    /// A counterfactual of this kind at the message.
    Counterfactual(splinter_sdk::counterfactuals::TransformationKind),
}

/// A disposition or a note of messages of one trial waiting for its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reason {
    /// The trial.
    pub trial: TrialKey,
    /// The messages, by identifier.
    pub messages: Vec<MessageId>,
    /// What the text is for.
    pub purpose: ReasonFor,
    /// The text so far.
    pub text: String,
}

/// A curation proposal's change being made in the conversation viewer: its
/// dispositions, prefilled from the proposal, stand in for the
/// refinement's on its trajectory until the change is written as the
/// person's decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurationDraft {
    /// The proposal's identity (`blake3:HEX`).
    pub proposal: String,
    /// Its task.
    pub task: String,
    /// The trial whose trajectory it decides.
    pub trial: TrialKey,
    /// The admission it keeps: `approve` or `reject`.
    pub admission: String,
    /// The objectives it keeps.
    pub objectives: Vec<String>,
    /// Why, for the trajectory as a whole.
    pub reason: String,
    /// Each changed message's disposition and why, by step.
    pub dispositions: BTreeMap<u64, (Disposition, String)>,
}

/// A result read whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// What it reports on.
    pub title: String,
    /// Its lines.
    pub lines: Vec<String>,
    /// Whether it reports a failure.
    pub failed: bool,
    /// Lines scrolled.
    pub scroll: usize,
}

/// How the conversation is shown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RawMode {
    /// As a chat: roles, text, tool calls folded.
    #[default]
    Chat,
    /// Each step as recorded, JSON.
    Json,
    /// Each step as YAML.
    Yaml,
}

impl RawMode {
    /// The next mode of the cycle.
    #[must_use]
    pub fn next(self) -> Self {
        match self {
            RawMode::Chat => RawMode::Json,
            RawMode::Json => RawMode::Yaml,
            RawMode::Yaml => RawMode::Chat,
        }
    }

    /// Its name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            RawMode::Chat => "chat",
            RawMode::Json => "json",
            RawMode::Yaml => "yaml",
        }
    }
}

/// A table's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sort {
    /// The column.
    pub column: ColumnId,
    /// Largest first.
    pub descending: bool,
}

/// What a pane remembers for one subject.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PaneState {
    /// The selected row, by identity.
    pub selected: Option<RowId>,
    /// Where the selection was last seen: the position it falls back to
    /// when its row goes away.
    pub index: usize,
    /// The first row (or line) drawn.
    pub offset: usize,
    /// The order, when one was chosen.
    pub sort: Option<Sort>,
    /// The filter in force, as typed (it parsed when it was applied).
    pub filter: Option<String>,
    /// Stage tree: the stages whose slots are shown.
    pub expanded: BTreeSet<String>,
    /// Conversation: the tool calls shown with arguments and results, by
    /// (step, call).
    pub unfolded: BTreeSet<(usize, usize)>,
}

/// Which subject a pane's memory belongs to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Subject {
    /// The project.
    Project,
    /// A run.
    Run(RunId),
    /// An attempt stage of a run.
    Stage(RunId, String),
    /// A trial.
    Trial(TrialKey),
    /// A training stage of a run.
    Training(RunId, String),
    /// An object a detail pane follows (a task, a capability), by its row.
    Object(RowId),
    /// Nothing chosen yet.
    Nothing,
}

/// A message on the status bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Notice {
    /// What it says.
    pub text: String,
    /// Whether it reports a failure.
    pub error: bool,
    /// When it goes.
    pub until: Instant,
}

/// The interface's whole state.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// The view and what it shows.
    pub location: Location,
    /// The pane keys go to.
    pub focus: Pane,
    /// Each pane's memory, per subject.
    pub panes: BTreeMap<(Pane, Subject), PaneState>,
    /// Back and forward.
    pub history: History,
    /// What the keyboard is doing.
    pub mode: Mode,
    /// Keys of a binding typed so far.
    pub pending: Vec<Key>,
    /// Where each splitter sits, in thousandths.
    pub splits: BTreeMap<SplitId, u16>,
    /// The terminal's columns and rows.
    pub size: (u16, u16),
    /// How the conversation is shown.
    pub raw: RawMode,
    /// What the training view's x axis is.
    pub axis: XAxis,
    /// Which records of a dataset are shown.
    pub record_split: RecordSplit,
    /// The offset of the page of records shown, per dataset.
    pub record_offsets: BTreeMap<(RunId, String), u64>,
    /// The offset of the Trajectories view's page.
    pub trajectory_offset: u64,
    /// The status bar's message.
    pub notice: Option<Notice>,
    /// The last search.
    pub search: Option<String>,
    /// The reads running for the views on screen.
    pub subscriptions: BTreeSet<Subscription>,
    /// Actions that change anything are refused.
    pub read_only: bool,
    /// A run just started, selected once the run list holds it.
    pub awaiting: Option<RunId>,
    /// A task just written, as its collection (file or name) and id,
    /// selected in the Tasks view once the inventory lists it.
    pub awaiting_task: Option<(String, String)>,
    /// A row a view was opened on, selected in its pane once the pane
    /// lists it (its read may still be under way).
    pub awaiting_row: Option<(Pane, RowId)>,
    /// Something changed since the last frame.
    pub dirty: bool,
    /// The text last cut or copied in an editor of the workbench, what a
    /// paste puts in; it never leaves the process.
    pub clipboard: String,
    /// The runs marked for a comparison.
    pub marked: BTreeSet<RunId>,
    /// The trials marked for a derivation.
    pub marked_trials: BTreeSet<TrialKey>,
    /// The tasks marked to run together, by their rows.
    pub marked_tasks: BTreeSet<RowId>,
    /// The messages marked in the conversation viewer, by identifier.
    pub marked_messages: BTreeSet<MessageId>,
    /// Whether the conversation viewer shows the projected record instead
    /// of the recorded trajectory.
    pub projected: bool,
    /// The dispositions made in this session that undo can still reverse,
    /// latest last; a trial's go when it is committed.
    pub undo: Vec<Undo>,
    /// A curation proposal's change being made in the conversation viewer.
    pub curation_draft: Option<CurationDraft>,
}

impl State {
    /// A fresh session on the runs view.
    #[must_use]
    pub fn new(read_only: bool) -> Self {
        Self {
            location: Location::start(),
            focus: Pane::Runs,
            panes: BTreeMap::new(),
            history: History::default(),
            mode: Mode::Normal,
            pending: Vec::new(),
            splits: BTreeMap::new(),
            size: (80, 24),
            raw: RawMode::Chat,
            axis: XAxis::Step,
            record_split: RecordSplit::Train,
            record_offsets: BTreeMap::new(),
            trajectory_offset: 0,
            notice: None,
            search: None,
            subscriptions: BTreeSet::new(),
            read_only,
            awaiting: None,
            awaiting_task: None,
            awaiting_row: None,
            dirty: true,
            clipboard: String::new(),
            marked: BTreeSet::new(),
            marked_trials: BTreeSet::new(),
            marked_tasks: BTreeSet::new(),
            marked_messages: BTreeSet::new(),
            projected: false,
            undo: Vec::new(),
            curation_draft: None,
        }
    }

    /// The view on screen.
    #[must_use]
    pub fn view(&self) -> View {
        self.location.view
    }

    /// Whose memory `pane` shows now.
    #[must_use]
    pub fn subject(&self, pane: Pane) -> Subject {
        let loc = &self.location;
        match pane {
            Pane::Runs
            | Pane::Verdicts
            | Pane::Findings
            | Pane::Jobs
            | Pane::Job
            | Pane::Tasks
            | Pane::Proposals
            | Pane::Capabilities
            | Pane::Attempts
            | Pane::Trajectories
            | Pane::Policies
            | Pane::Next => Subject::Project,
            // The selected policy's queue; below it, the selected proposal,
            // or the policy itself while the policies have the focus.
            Pane::Queue => self.object(Pane::Policies),
            Pane::Curated => {
                let queued = self
                    .panes
                    .get(&(Pane::Queue, self.object(Pane::Policies)))
                    .and_then(|p| p.selected.clone());
                match queued {
                    Some(row) if self.focus != Pane::Policies => Subject::Object(row),
                    _ => self.object(Pane::Policies),
                }
            }
            // The selected task's or capability's: each keeps its own
            // selection and scroll.
            Pane::TaskAttempts => self.object(Pane::Tasks),
            Pane::Evidence => self.object(Pane::Capabilities),
            Pane::Live => self.object(Pane::Attempts),
            Pane::Evaluations
            | Pane::Evaluation
            | Pane::Models
            | Pane::Lineage
            | Pane::Datasets => loc.run.clone().map_or(Subject::Nothing, Subject::Run),
            // The selected dataset's: each keeps its own unfolded reasons
            // and scroll.
            Pane::Waterfall | Pane::Records => match (&loc.run, self.dataset_selected()) {
                (Some(run), Some(stage)) => Subject::Stage(run.clone(), stage),
                _ => Subject::Nothing,
            },
            Pane::Stages | Pane::Events => loc.run.clone().map_or(Subject::Nothing, Subject::Run),
            Pane::Trials | Pane::Preview => match (&loc.run, &loc.stage) {
                (Some(run), Some(stage)) => Subject::Stage(run.clone(), stage.clone()),
                _ => Subject::Nothing,
            },
            Pane::Conversation => loc.trial.clone().map_or(Subject::Nothing, Subject::Trial),
            Pane::Series | Pane::Plot => match (&loc.run, &loc.training) {
                (Some(run), Some(stage)) => Subject::Training(run.clone(), stage.clone()),
                _ => Subject::Nothing,
            },
        }
    }

    /// The object selected in the project-wide table `pane`.
    fn object(&self, pane: Pane) -> Subject {
        self.panes
            .get(&(pane, Subject::Project))
            .and_then(|p| p.selected.clone())
            .map_or(Subject::Nothing, Subject::Object)
    }

    /// The dataset or snapshot selected in the datasets table of the run in
    /// focus, as the key its panes keep their state under.
    fn dataset_selected(&self) -> Option<String> {
        let run = self.location.run.clone()?;
        self.panes
            .get(&(Pane::Datasets, Subject::Run(run)))?
            .selected
            .as_ref()?
            .dataset_key()
    }

    /// What `pane` remembers for its current subject.
    #[must_use]
    pub fn pane(&self, pane: Pane) -> PaneState {
        self.panes
            .get(&(pane, self.subject(pane)))
            .cloned()
            .unwrap_or_default()
    }

    /// What `pane` remembers for its current subject, to change.
    pub fn pane_mut(&mut self, pane: Pane) -> &mut PaneState {
        let key = (pane, self.subject(pane));
        self.panes.entry(key).or_default()
    }

    /// Where `split` sits, in thousandths.
    #[must_use]
    pub fn split(&self, split: SplitId) -> u16 {
        self.splits
            .get(&split)
            .copied()
            .unwrap_or_else(|| split.default_permille())
    }

    /// Shows `text` on the status bar until `until`.
    pub fn notify(&mut self, text: impl Into<String>, error: bool, until: Instant) {
        self.notice = Some(Notice {
            text: text.into(),
            error,
            until,
        });
        self.dirty = true;
    }
}
