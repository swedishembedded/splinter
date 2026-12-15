// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research tools that show every action an
// object supports, and say why one is unavailable, for its clients. If your
// team needs expertise in discoverable interfaces, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A context menu: the actions the selected object supports. An action the
//! workbench cannot perform here is listed disabled, with why and with the
//! command that performs it, so the menu also teaches the command line.

/// What a menu item does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    /// What Enter does on the selection.
    Open,
    /// The run's event trail.
    ShowEvents,
    /// The stage's trials.
    ShowTrials,
    /// The training stage's curves.
    ShowTraining,
    /// Training: curves by step or by wall clock.
    CycleAxis,
    /// Conversation: chat, raw JSON, YAML.
    CycleRaw,
    /// Fold or unfold the selection.
    ToggleFold,
    /// Continue the run as a detached job.
    Resume,
    /// Stop the run, once confirmed.
    Cancel,
    /// Start a run on a changed recipe reusing this one's products.
    Fork,
    /// Start this run's recipe again with every seed drawn anew.
    Replicate,
    /// Check every product against its digest.
    Verify,
    /// Write the run as one bundle.
    Export,
    /// Retry what failed: a failed stage by continuing its run, a failed
    /// job by `jobs retry`.
    Retry,
    /// Approve the selection.
    Approve,
    /// Reject the selection.
    Reject,
    /// Write a note about the selection.
    Note,
    /// Approve the selected trial's task.
    ApproveTask,
    /// Reject the selected trial's task.
    RejectTask,
    /// Play the selected trial's task in its interactive stage.
    Play,
    /// Start a new run.
    NewRun,
    /// Write a new task.
    NewTask,
    /// Revise the selected task.
    EditTask,
    /// Validate the marked tasks, else the selected one.
    Validate,
    /// Run the marked tasks, else the selected one.
    RunTasks,
    /// Import tasks as proposals.
    ImportTasks,
    /// Generate variants of the selected task.
    Vary,
    /// Train a candidate on the selected dataset, from a form.
    Train,
    /// Build a dataset across runs from the run, or the trials marked or
    /// selected, in the dataset builder.
    BuildDataset,
    /// Show the dataset the selected candidate trained on.
    ShowDataset,
    /// Export the selected snapshot for brain (the command line, on its
    /// command).
    SnapshotExport,
    /// Export the selected release's adapter (the command line, on its
    /// command).
    ReleaseExport,
    /// Merge the selected release into its base through brain.
    ReleaseMerge,
    /// Export the selected release as a quantized GGUF through brain.
    ReleaseGguf,
    /// Publish the selected release to a model repository.
    ReleasePublish,
    /// Roll an alias back to the selected stored release.
    ReleaseRollback,
    /// Evaluate the selected candidate on a capability (or the selected
    /// capability's newest candidate) and promote it by its requirements.
    Evaluate,
    /// Attach to the selected running attempt in sven's own interface.
    Attach,
    /// Type a correction for the selected running attempt.
    Steer,
    /// Accept the selected curation proposal as it stands.
    AcceptProposal,
    /// Change the selected curation proposal's dispositions in the
    /// conversation viewer.
    ChangeInConversation,
    /// Accept every proposal of the policy no person must review.
    AcceptRoutine,
    /// Run a batch of proposals or grades.
    CurationBatch,
    /// Grade the selected trajectory as a person.
    Grade,
    /// The selected trajectory's conversation.
    ShowConversation,
    /// The run of the newest curation batch, in the Runs view.
    ShowBatchRun,
}

/// One line of a menu.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuItem {
    /// What it says.
    pub label: String,
    /// What it does.
    pub action: MenuAction,
    /// Why it cannot be done here, when it cannot.
    pub disabled: Option<String>,
}

/// An open context menu.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Menu {
    /// What it is for.
    pub title: String,
    /// Its items.
    pub items: Vec<MenuItem>,
    /// The highlighted item.
    pub selected: usize,
}

impl Menu {
    /// The highlighted item moved by `by`, skipping nothing (disabled items
    /// can be highlighted, to read why).
    pub fn step(&mut self, by: isize) {
        let len = self.items.len();
        if len > 0 {
            self.selected = (self.selected as isize + by).rem_euclid(len as isize) as usize;
        }
    }
}
