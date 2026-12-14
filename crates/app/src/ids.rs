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
    /// The project: what each run needs, and the findings with their
    /// evidence.
    Overview,
    /// The project's tasks, independently of runs, and each one's attempts
    /// across runs.
    Tasks,
    /// The project's capabilities, each with where it stands and why.
    Capabilities,
    /// The attempts running now across runs, and the selected one followed
    /// live.
    Attempts,
    /// Every recorded trajectory of the project, across runs, filtered and
    /// paged.
    Trajectories,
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
    /// One run's evaluations.
    Evaluations,
    /// One run's candidates and releases, with their lineage.
    Models,
    /// The state root's jobs.
    Jobs,
    /// One run's datasets: the filtering waterfall and the records.
    Datasets,
    /// The project's curation: its policies, each curation policy's review
    /// queue, and the selected proposal beside its trajectory.
    Curation,
}

impl View {
    /// Every view, in tab order.
    pub const ALL: [View; 15] = [
        View::Overview,
        View::Capabilities,
        View::Tasks,
        View::Attempts,
        View::Trajectories,
        View::Runs,
        View::Trials,
        View::Conversation,
        View::Events,
        View::Training,
        View::Evaluations,
        View::Models,
        View::Jobs,
        View::Datasets,
        View::Curation,
    ];

    /// The key that shows it, as its tab is labelled.
    #[must_use]
    pub fn key(self) -> char {
        match self {
            View::Overview => '0',
            View::Tasks => 't',
            View::Capabilities => 'a',
            View::Attempts => 'A',
            View::Trajectories => 'y',
            View::Runs => '1',
            View::Trials => '2',
            View::Conversation => '3',
            View::Events => '4',
            View::Training => '5',
            View::Evaluations => '6',
            View::Models => '7',
            View::Jobs => '8',
            View::Datasets => '9',
            View::Curation => 'u',
        }
    }

    /// The tab's title.
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            View::Runs => "Runs",
            View::Trials => "Trials",
            View::Conversation => "Conversation",
            View::Events => "Events",
            View::Training => "Training",
            View::Overview => "Overview",
            View::Tasks => "Tasks",
            View::Capabilities => "Capabilities",
            View::Attempts => "Attempts",
            View::Trajectories => "Trajectories",
            View::Evaluations => "Evaluations",
            View::Models => "Models",
            View::Jobs => "Jobs",
            View::Datasets => "Datasets",
            View::Curation => "Curation",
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
            View::Overview => "overview",
            View::Tasks => "tasks",
            View::Capabilities => "capabilities",
            View::Attempts => "attempts",
            View::Trajectories => "trajectories",
            View::Evaluations => "evaluations",
            View::Models => "models",
            View::Jobs => "jobs",
            View::Datasets => "datasets",
            View::Curation => "curation",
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
            View::Overview => &[Pane::Verdicts, Pane::Findings, Pane::Next],
            View::Tasks => &[Pane::Tasks, Pane::TaskAttempts, Pane::Proposals],
            View::Capabilities => &[Pane::Capabilities, Pane::Evidence],
            View::Attempts => &[Pane::Attempts, Pane::Live],
            View::Trajectories => &[Pane::Trajectories],
            View::Evaluations => &[Pane::Evaluations],
            View::Models => &[Pane::Models],
            View::Jobs => &[Pane::Jobs],
            View::Datasets => &[Pane::Datasets, Pane::Waterfall, Pane::Records],
            View::Curation => &[Pane::Policies, Pane::Queue, Pane::Curated],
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
    /// The overview's runs and what each needs.
    Verdicts,
    /// The overview's findings.
    Findings,
    /// A run's evaluations.
    Evaluations,
    /// The selected evaluation in detail.
    Evaluation,
    /// A run's candidates and releases.
    Models,
    /// The selected model's lineage.
    Lineage,
    /// The state root's jobs.
    Jobs,
    /// The selected job in detail.
    Job,
    /// A run's datasets.
    Datasets,
    /// The selected dataset's filtering waterfall.
    Waterfall,
    /// A page of the selected dataset's records.
    Records,
    /// The project's tasks.
    Tasks,
    /// The selected task's attempts across runs.
    TaskAttempts,
    /// The tasks proposed to the project, inspected then admitted or
    /// rejected.
    Proposals,
    /// The overview's project: what it holds and what can be done next.
    Next,
    /// The project's capabilities.
    Capabilities,
    /// The selected capability's evidence.
    Evidence,
    /// The attempts running now.
    Attempts,
    /// The selected running attempt's session, followed live.
    Live,
    /// The project's recorded trajectories.
    Trajectories,
    /// The project's grading and curation policies.
    Policies,
    /// The selected curation policy's review queue.
    Queue,
    /// The selected proposal beside its trajectory, or the selected
    /// policy's problems and calibrations.
    Curated,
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
            Pane::Verdicts => "Runs",
            Pane::Findings => "Findings",
            Pane::Evaluations => "Evaluations",
            Pane::Evaluation => "Evaluation",
            Pane::Models => "Candidates and releases",
            Pane::Lineage => "Lineage",
            Pane::Jobs => "Jobs",
            Pane::Job => "Job",
            Pane::Datasets => "Datasets",
            Pane::Waterfall => "Waterfall",
            Pane::Records => "Records",
            Pane::Tasks => "Tasks",
            Pane::TaskAttempts => "Attempts",
            Pane::Proposals => "Proposed tasks",
            Pane::Next => "Project",
            Pane::Capabilities => "Capabilities",
            Pane::Evidence => "Evidence",
            Pane::Attempts => "Running attempts",
            Pane::Live => "Live session",
            Pane::Trajectories => "Trajectories",
            Pane::Policies => "Policies",
            Pane::Queue => "Review queue",
            Pane::Curated => "Proposal",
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
    /// A finding: its run, its rule, the stage of its evidence.
    Finding(RunId, String, String),
    /// An evaluation stage.
    Evaluation(String),
    /// A candidate's or a release's stage.
    Model(String),
    /// A job, by its identity.
    Job(String),
    /// A dataset stage.
    Dataset(String),
    /// A dataset snapshot, by its content address.
    Snapshot(String),
    /// An exclusion reason of a dataset.
    Exclusion(String),
    /// A trial a dataset excluded: its pass and slot.
    Excluded(String),
    /// A dataset's record, by its line.
    Record(u64),
    /// A task: its collection and its identifier there.
    Task(String, String),
    /// A task proposed to the project, by its digest's hex.
    Proposal(String),
    /// A line of the overview's project, by its name.
    Next(&'static str),
    /// A capability, by name.
    Capability(String),
    /// A piece of a capability's evidence, by its position.
    Evidence(usize),
    /// A running attempt: its run and its name in the run.
    Attempt(RunId, String),
    /// A policy file, by name.
    Policy(String),
    /// A trajectory in a curation policy's queue: the policy and the
    /// trace's hex.
    Queued(String, String),
    /// A line of a pane that holds text, not objects.
    Line(usize),
}

impl RowId {
    /// The key the waterfall and records panes keep their state under for
    /// the dataset or snapshot this row names; `None` for any other row.
    #[must_use]
    pub fn dataset_key(&self) -> Option<String> {
        match self {
            RowId::Dataset(stage) => Some(stage.clone()),
            RowId::Snapshot(id) => Some(format!("snapshot {id}")),
            _ => None,
        }
    }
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
    /// Between the overview's runs and its findings.
    Overview,
    /// Between the evaluations and the one in detail.
    Evaluations,
    /// Between the models and the lineage.
    Models,
    /// Between the jobs and the one in detail.
    Jobs,
    /// Between the datasets and the selected one's waterfall and records.
    Datasets,
    /// Between the tasks and the selected one's attempts.
    Tasks,
    /// Between the capabilities and the selected one's evidence.
    Capabilities,
    /// Between the running attempts and the followed session.
    Attempts,
    /// Between the policies and queue and the selected proposal.
    Curation,
}

impl SplitId {
    /// Where the border sits by default, in thousandths of its layout.
    #[must_use]
    pub fn default_permille(self) -> u16 {
        match self {
            SplitId::Runs => 450,
            SplitId::Trials => 700,
            SplitId::Training => 450,
            SplitId::Overview => 400,
            SplitId::Evaluations | SplitId::Models => 500,
            SplitId::Jobs => 650,
            SplitId::Datasets => 300,
            SplitId::Tasks => 600,
            SplitId::Capabilities => 450,
            SplitId::Attempts => 400,
            SplitId::Curation => 450,
        }
    }
}

/// A table column, named as the filter language and `:sort` name it.
pub type ColumnId = &'static str;
