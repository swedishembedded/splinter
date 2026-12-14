// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches where the tasks a
// model learns from are first-class objects beside the runs that used them,
// for its clients. If your team needs expertise in authoring agent tasks,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Tasks view's tables: the project's tasks independently of runs, and
//! the selected task's attempts across runs, each filtered and sorted as
//! every table is.

use super::cells::{self, Cell, Tone};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind, Unit};
use crate::ids::{Pane, RowId};
use crate::model::{
    Decision, Inventory, Model, ProposalRow, ProposalStanding, TaskAttempt, TaskRow,
};
use crate::state::State;

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

const fn number(name: &'static str, unit: Unit) -> Field {
    Field {
        name,
        kind: FieldKind::Number(unit),
    }
}

/// A task's row identity.
#[must_use]
pub fn task_id(t: &TaskRow) -> RowId {
    RowId::Task(t.collection.clone(), t.id.clone())
}

fn task_cell(t: &TaskRow, column: &str) -> Cell {
    match column {
        "task" => Cell::new(t.id.clone(), Tone::Plain),
        "family" => t.family.clone().map_or_else(
            || Cell::new("none", Tone::Dim),
            |f| Cell::new(f, Tone::Plain),
        ),
        "split" => t
            .split
            .clone()
            .map_or_else(|| Cell::new("none", Tone::Dim), |s| Cell::new(s, Tone::Dim)),
        "collection" => Cell::new(t.collection.clone(), Tone::Dim),
        "revision" => Cell::new(t.revision.clone(), Tone::Dim),
        "valid" => match &t.validation {
            None => Cell::new("none", Tone::Dim),
            Some(v) if !v.current => Cell::new("stale", Tone::Warn),
            Some(v) if v.valid => Cell::new("yes", Tone::Good),
            Some(_) => Cell::new("no", Tone::Bad),
        },
        "attempts" => cells::reading(&t.attempts, |n| cells::count(*n)),
        "passes" => cells::reading(&t.passes, |n| cells::count(*n)),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The project's tasks.
pub const TASKS: Spec<TaskRow> = Spec {
    pane: Pane::Tasks,
    columns: &[
        flex("task", "task", 14),
        col("family", "family", 10, 2),
        col("split", "split", 6, 4),
        col("collection", "collection", 10, 3),
        col("revision", "revision", 12, 5),
        col("valid", "valid", 5, 1),
        col("attempts", "tries", 6, 0),
        col("passes", "passed", 6, 1),
    ],
    fields: &[
        text("task"),
        text("family"),
        text("split"),
        text("collection"),
        text("revision"),
        text("valid"),
        number("attempts", Unit::Count),
        number("passes", Unit::Count),
    ],
    id: task_id,
    cell: task_cell,
    number: |t, c| match c {
        "attempts" => t.attempts.value().map(|n| *n as f64),
        "passes" => t.passes.value().map(|n| *n as f64),
        _ => None,
    },
};

fn review_cell(review: Option<Decision>) -> Cell {
    match review {
        Some(Decision::Approved) => Cell::new("approved", Tone::Good),
        Some(Decision::Rejected) => Cell::new("rejected", Tone::Bad),
        Some(Decision::Note) => Cell::new("note", Tone::Accent),
        None => Cell::new("none", Tone::Dim),
    }
}

fn attempt_cell(a: &TaskAttempt, column: &str) -> Cell {
    match column {
        "run" => Cell::new(a.trial.run.0.clone(), Tone::Plain),
        "stage" => Cell::new(
            if a.interactive {
                format!("{} (played)", a.trial.stage)
            } else {
                a.trial.stage.clone()
            },
            Tone::Dim,
        ),
        "slot" => Cell::new(format!("#{}.{}", a.trial.slot, a.trial.attempt), Tone::Dim),
        "status" => Cell::new(
            a.status.clone(),
            if a.status == "graded" {
                Tone::Plain
            } else {
                Tone::Warn
            },
        ),
        "passed" => match a.passed {
            Some(true) => Cell::new("yes", Tone::Good),
            Some(false) => Cell::new("no", Tone::Bad),
            None => Cell::new("n/c", Tone::Dim),
        },
        "review" => review_cell(a.review),
        _ => Cell::new("", Tone::Plain),
    }
}

/// A task's attempts across runs.
pub const ATTEMPTS: Spec<TaskAttempt> = Spec {
    pane: Pane::TaskAttempts,
    columns: &[
        flex("run", "run", 12),
        col("stage", "stage", 14, 1),
        col("slot", "slot", 6, 2),
        col("status", "status", 12, 3),
        col("passed", "pass", 4, 0),
        col("review", "review", 8, 2),
    ],
    fields: &[
        text("run"),
        text("stage"),
        text("status"),
        text("passed"),
        text("review"),
    ],
    id: |a| RowId::Trial(a.trial.clone()),
    cell: attempt_cell,
    number: |a, c| match c {
        "slot" => Some(f64::from(a.trial.slot)),
        _ => None,
    },
};

fn proposal_cell(p: &ProposalRow, column: &str) -> Cell {
    match column {
        "proposal" => Cell::new(p.proposal.chars().take(12).collect::<String>(), Tone::Dim),
        "task" => Cell::new(p.id.clone(), Tone::Plain),
        "family" => p.family.clone().map_or_else(
            || Cell::new("none", Tone::Dim),
            |f| Cell::new(f, Tone::Plain),
        ),
        "state" => match &p.standing {
            ProposalStanding::Proposed => Cell::new("proposed", Tone::Accent),
            ProposalStanding::Admitted(task) => Cell::new(format!("admitted {task}"), Tone::Good),
            ProposalStanding::Rejected(why) => Cell::new(format!("rejected: {why}"), Tone::Dim),
        },
        "from" => Cell::new(p.origin.clone(), Tone::Dim),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The tasks proposed to the project.
pub const PROPOSALS: Spec<ProposalRow> = Spec {
    pane: Pane::Proposals,
    columns: &[
        flex("task", "task", 12),
        col("state", "state", 10, 0),
        col("family", "family", 8, 2),
        col("proposal", "proposal", 12, 3),
        col("from", "from", 12, 4),
    ],
    fields: &[
        text("task"),
        text("state"),
        text("family"),
        text("proposal"),
        text("from"),
    ],
    id: |p| RowId::Proposal(p.proposal.clone()),
    cell: proposal_cell,
    number: |_, _| None,
};

/// The proposal selected in the proposed tasks' table.
#[must_use]
pub fn selected_proposal<'a>(state: &State, model: &'a Model) -> Option<&'a ProposalRow> {
    let inventory = inventory(model)?;
    super::selected_in(state, Pane::Proposals, &PROPOSALS, &inventory.proposals)
}

/// The project's inventory, as delivered.
#[must_use]
pub fn inventory(model: &Model) -> Option<&Inventory> {
    model.inventory.value()
}

/// The task selected in the tasks table.
#[must_use]
pub fn selected<'a>(state: &State, model: &'a Model) -> Option<&'a TaskRow> {
    let inventory = inventory(model)?;
    super::selected_in(state, Pane::Tasks, &TASKS, &inventory.tasks)
}

/// The attempts of the task selected in the tasks table.
#[must_use]
pub fn attempts<'a>(state: &State, model: &'a Model) -> &'a [TaskAttempt] {
    match (inventory(model), selected(state, model)) {
        (Some(inventory), Some(task)) => inventory.attempts_of(&task.id),
        _ => &[],
    }
}
