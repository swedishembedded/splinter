// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that tell a person
// what a project holds and what can be done next, for its clients. If your
// team needs expertise in operator interfaces for learning pipelines, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The overview's project: what it holds (its capabilities, its tasks, the trajectories
//! awaiting a decision, its configuration), each leading where it is kept,
//! and the next steps a person can take from an empty project on (create a
//! task, import tasks, learn from a recorded session, learn from
//! documents), each enabled or saying why it is not.

use splinter_sdk::factory::stdlib;

use super::cells::{Cell, Tone, PENDING, UNMEASURED};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind};
use crate::ids::{Pane, RowId};
use crate::model::{AttemptRow, LiveState, Model};
use crate::state::State;
use crate::value::{Reading, Slot};

/// The standard workflow that learns from recorded sessions.
pub const SESSIONS_WORKFLOW: &str = "learning.sessions@1";
/// The standard workflow that learns from documents.
pub const DOCUMENTS_WORKFLOW: &str = "learning.documents@1";

/// One line of the overview's project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NextRow {
    /// Its name.
    pub id: &'static str,
    /// What it is.
    pub what: &'static str,
    /// What it holds, or what taking it does.
    pub state: String,
    /// How its state reads.
    pub tone: Tone,
    /// Why it cannot be taken here, when it cannot.
    pub disabled: Option<String>,
}

fn row(id: &'static str, what: &'static str, state: String, tone: Tone) -> NextRow {
    NextRow {
        id,
        what,
        state,
        tone,
        disabled: None,
    }
}

/// `row`, refused in a read-only session with the command that does it.
fn acting(state: &State, mut row: NextRow, command: &str) -> NextRow {
    if state.read_only {
        row.disabled = Some(format!("read-only session; {command}"));
    }
    row
}

/// The new-run form on the standard workflow `name`, or why there is none.
fn workflow(state: &State, id: &'static str, what: &'static str, name: &str) -> NextRow {
    let started = row(
        id,
        what,
        format!(
            "the new-run form on {}{name}: its inputs, models and parameters",
            stdlib::PREFIX
        ),
        Tone::Plain,
    );
    let mut row = acting(
        state,
        started,
        &format!(
            "`splinter run {}{name} --out DIR --detach` starts it",
            stdlib::PREFIX
        ),
    );
    if stdlib::workflow(name).is_none() {
        row.disabled = Some(format!("this build has no {}{name}", stdlib::PREFIX));
    }
    row
}

/// The proposed tasks waiting for a decision, as a clause; nothing when
/// none waits.
fn waiting(inventory: &crate::model::Inventory) -> String {
    let n = inventory
        .proposals
        .iter()
        .filter(|p| p.standing == crate::model::ProposalStanding::Proposed)
        .count();
    if n == 0 {
        String::new()
    } else {
        format!(", {n} proposed to admit or reject")
    }
}

/// `what` of the attempts in `state` with their distinct reasons, as a
/// clause; nothing when there are none.
fn clause(attempts: &[AttemptRow], what: &str, state: LiveState) -> Option<String> {
    let of: Vec<&AttemptRow> = attempts.iter().filter(|a| a.state == state).collect();
    if of.is_empty() {
        return None;
    }
    let mut reasons: Vec<&str> = of.iter().filter_map(|a| a.reason.as_deref()).collect();
    reasons.sort_unstable();
    reasons.dedup();
    Some(if reasons.is_empty() {
        format!("{} {what}", of.len())
    } else {
        format!("{} {what} ({})", of.len(), reasons.join("; "))
    })
}

/// The overview's line of the attempts running now: how many, how many
/// can be followed, and the ones gone or without a live view, each with why.
fn running(attempts: &[AttemptRow]) -> NextRow {
    if attempts.is_empty() {
        return row(
            "attempts",
            "Running attempts",
            "none running (A shows them)".into(),
            Tone::Dim,
        );
    }
    let followable = attempts.iter().filter(|a| a.state.reachable()).count();
    let mut parts = vec![format!("{followable} live")];
    parts.extend(clause(attempts, "gone", LiveState::Gone));
    parts.extend(clause(attempts, "no live view", LiveState::Unavailable));
    row(
        "attempts",
        "Running attempts",
        format!(
            "{} running: {} (A shows them)",
            attempts.len(),
            parts.join(", ")
        ),
        if attempts.iter().any(|a| a.state == LiveState::Gone) {
            Tone::Warn
        } else {
            Tone::Accent
        },
    )
}

/// The overview's project lines.
#[must_use]
pub fn rows(state: &State, model: &Model) -> Vec<NextRow> {
    let tasks = match &model.inventory {
        Slot::Pending => row("tasks", "Tasks", PENDING.into(), Tone::Missing),
        Slot::Failed(why) => row("tasks", "Tasks", why.clone(), Tone::Bad),
        Slot::Ready(i) | Slot::Stale(i, _) if i.tasks.is_empty() => row(
            "tasks",
            "Tasks",
            format!("no task yet: create one, or import them{}", waiting(i)),
            Tone::Warn,
        ),
        Slot::Ready(i) | Slot::Stale(i, _) => {
            let valid = i
                .tasks
                .iter()
                .filter(|t| t.validation.as_ref().is_some_and(|v| v.valid && v.current))
                .count();
            row(
                "tasks",
                "Tasks",
                format!(
                    "{} tasks in {} collection{}, {valid} valid{} (t shows them)",
                    i.tasks.len(),
                    i.collections.len(),
                    if i.collections.len() == 1 { "" } else { "s" },
                    waiting(i)
                ),
                Tone::Plain,
            )
        }
    };
    let review = match model.inventory.value().map(|i| &i.awaiting_review) {
        None => row("review", "Awaiting review", PENDING.into(), Tone::Missing),
        Some(Reading::Measured(n)) => row(
            "review",
            "Awaiting review",
            format!("{n} trajectories of attempts no decision stands on"),
            if *n == 0 { Tone::Dim } else { Tone::Accent },
        ),
        Some(Reading::Unknown(why)) => row("review", "Awaiting review", why.clone(), Tone::Missing),
        Some(_) => row(
            "review",
            "Awaiting review",
            UNMEASURED.into(),
            Tone::Missing,
        ),
    };
    let attempts = match &model.attempts {
        Slot::Pending => row(
            "attempts",
            "Running attempts",
            PENDING.into(),
            Tone::Missing,
        ),
        Slot::Failed(why) => row("attempts", "Running attempts", why.clone(), Tone::Missing),
        Slot::Ready(a) | Slot::Stale(a, _) => running(a),
    };
    let capabilities = match &model.capabilities {
        Slot::Pending => row(
            "capabilities",
            "Capabilities",
            PENDING.into(),
            Tone::Missing,
        ),
        Slot::Failed(why) => row("capabilities", "Capabilities", why.clone(), Tone::Missing),
        Slot::Ready(c) | Slot::Stale(c, _) if c.is_empty() => row(
            "capabilities",
            "Capabilities",
            "none yet: capabilities/NAME.yaml states what a model should learn".into(),
            Tone::Dim,
        ),
        Slot::Ready(c) | Slot::Stale(c, _) => {
            let met = c
                .iter()
                .filter(|c| c.status.as_deref() == Some("acceptance-criteria-met"))
                .count();
            row(
                "capabilities",
                "Capabilities",
                format!(
                    "{} capabilities, {met} meeting their acceptance criteria (a shows them)",
                    c.len()
                ),
                Tone::Plain,
            )
        }
    };
    vec![
        capabilities,
        tasks,
        review,
        attempts,
        row(
            "configuration",
            "Configuration",
            "splinter.yaml as a form beside its YAML (p)".into(),
            Tone::Plain,
        ),
        acting(
            state,
            row(
                "create-task",
                "Create a task",
                "its splinter.task/v1 document as a form beside its YAML (T)".into(),
                Tone::Plain,
            ),
            "`splinter tasks new ID --spec FILE` writes one",
        ),
        acting(
            state,
            row(
                "import-tasks",
                "Import tasks",
                "Harbor task folders or a run's generated tasks, proposed to admit or reject (I)"
                    .into(),
                Tone::Plain,
            ),
            "`splinter tasks import DIR...` proposes tasks",
        ),
        workflow(
            state,
            "learn-sessions",
            "Learn from a recorded session",
            SESSIONS_WORKFLOW,
        ),
        workflow(
            state,
            "learn-documents",
            "Learn from documents",
            DOCUMENTS_WORKFLOW,
        ),
    ]
}

fn next_cell(r: &NextRow, column: &str) -> Cell {
    match (column, &r.disabled) {
        ("what", None) => Cell::new(r.what, Tone::Plain),
        ("what", Some(_)) => Cell::new(r.what, Tone::Dim),
        ("state", None) => Cell::new(r.state.clone(), r.tone),
        ("state", Some(why)) => Cell::new(why.clone(), Tone::Dim),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The overview's project lines, as a table.
pub const NEXT: Spec<NextRow> = Spec {
    pane: Pane::Next,
    columns: &[col("what", "what", 30, 0), flex("state", "", 20)],
    fields: &[
        Field {
            name: "what",
            kind: FieldKind::Text,
        },
        Field {
            name: "state",
            kind: FieldKind::Text,
        },
    ],
    id: |r| RowId::Next(r.id),
    cell: next_cell,
    number: |_, _| None,
};
