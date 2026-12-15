// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Trajectories view: every recorded trajectory of the project, across
//! runs, a page at a time. Its filter is the SDK's (`KEY=VALUE` terms over
//! task, family, capability, agent, model, status, verification, review,
//! dataset, intervention and refinement), applied to the whole project
//! before paging, so the pane filters nothing itself.

use super::cells::{Cell, Tone, UNKNOWN};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind};
use crate::ids::{Pane, RowId};
use crate::model::{BatchRow, Model, TrajectoriesAt, TrajectoryPage, TrajectoryRow};
use crate::state::State;
use crate::value::Slot;

/// How many trajectories a page holds.
pub const PAGE: u64 = 200;

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

fn listed(items: &[String]) -> Cell {
    if items.is_empty() {
        Cell::new("none", Tone::Missing)
    } else {
        Cell::new(items.join(", "), Tone::Dim)
    }
}

fn row_cell(t: &TrajectoryRow, column: &str) -> Cell {
    match column {
        "run" => Cell::new(t.key.run.0.clone(), Tone::Dim),
        "task" => Cell::new(t.key.task.clone(), Tone::Plain),
        "trial" => Cell::new(t.key.label(), Tone::Plain),
        "family" => t.family.clone().map_or_else(
            || Cell::new(UNKNOWN, Tone::Missing),
            |f| Cell::new(f, Tone::Dim),
        ),
        "capability" => listed(&t.capabilities),
        "agent" => Cell::new(t.agent.clone(), Tone::Dim),
        "model" => t.model.clone().map_or_else(
            || Cell::new(UNKNOWN, Tone::Missing),
            |m| Cell::new(m, Tone::Dim),
        ),
        "status" => Cell::new(t.status.clone(), Tone::Plain),
        "verification" => Cell::new(
            t.verification.clone(),
            match t.verification.as_str() {
                "passed" => Tone::Good,
                "failed" => Tone::Bad,
                _ => Tone::Missing,
            },
        ),
        "review" => t.review.clone().map_or_else(
            || Cell::new("unreviewed", Tone::Missing),
            |r| Cell::new(r, Tone::Accent),
        ),
        "dataset" => listed(&t.datasets),
        "intervention" => match t.interventions {
            None => Cell::new(UNKNOWN, Tone::Missing),
            Some(0) => Cell::new("no", Tone::Dim),
            Some(n) => Cell::new(format!("{n}"), Tone::Warn),
        },
        "refinement" => Cell::new(
            t.refinement.clone(),
            match t.refinement.as_str() {
                "original" => Tone::Dim,
                "verified" => Tone::Good,
                "stale" => Tone::Warn,
                _ => Tone::Accent,
            },
        ),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The project's recorded trajectories.
pub const TRAJECTORIES: Spec<TrajectoryRow> = Spec {
    pane: Pane::Trajectories,
    columns: &[
        flex("trial", "trial", 18),
        col("run", "run", 12, 3),
        col("verification", "verified", 10, 0),
        col("refinement", "refinement", 10, 1),
        col("review", "review", 10, 2),
        col("dataset", "dataset", 10, 4),
        col("model", "model", 14, 5),
        col("agent", "agent", 8, 7),
        col("family", "family", 10, 6),
        col("capability", "capability", 10, 8),
        col("intervention", "interv.", 7, 9),
        col("status", "status", 10, 10),
    ],
    fields: &[
        text("task"),
        text("family"),
        text("capability"),
        text("agent"),
        text("model"),
        text("status"),
        text("verification"),
        text("review"),
        text("dataset"),
        text("intervention"),
        text("refinement"),
    ],
    id: |t| RowId::Trial(t.key.clone()),
    cell: row_cell,
    number: |_, _| None,
};

/// Which page the view shows: the pane's filter, at the offset the state
/// keeps.
#[must_use]
pub fn at(state: &State) -> TrajectoriesAt {
    TrajectoriesAt {
        filter: state
            .pane(Pane::Trajectories)
            .filter
            .clone()
            .unwrap_or_default(),
        offset: state.trajectory_offset,
    }
}

/// The page on screen, as delivered.
#[must_use]
pub fn page<'a>(state: &State, model: &'a Model) -> Option<&'a Slot<TrajectoryPage>> {
    model.trajectories.get(&at(state))
}

/// The rows of the page on screen.
#[must_use]
pub fn rows<'a>(state: &State, model: &'a Model) -> &'a [TrajectoryRow] {
    page(state, model)
        .and_then(Slot::value)
        .map_or(&[], |p| p.rows.as_slice())
}

/// The selected trajectory.
#[must_use]
pub fn selected<'a>(state: &State, model: &'a Model) -> Option<&'a TrajectoryRow> {
    let Some(RowId::Trial(key)) = state.pane(Pane::Trajectories).selected.clone() else {
        return None;
    };
    rows(state, model).iter().find(|t| t.key == key)
}

/// How many digits of a batch's identity its line shows.
const BATCH_ID_SHOWN: usize = 8;

/// The counterfactual batches of the page on screen that are not finished,
/// each as a line of its items done, total and failed and where it stands
/// (as the Curation view draws curation batches), its identity cut to
/// [`BATCH_ID_SHOWN`] digits so the line fits a title.
#[must_use]
pub fn batch_lines(state: &State, model: &Model) -> Vec<super::curation::BatchLine> {
    let Some(page) = page(state, model).and_then(Slot::value) else {
        return Vec::new();
    };
    let cut: Vec<_> = page
        .batches
        .iter()
        .map(|b| BatchRow {
            id: b.id.chars().take(BATCH_ID_SHOWN).collect(),
            ..b.clone()
        })
        .collect();
    super::curation::lines_of("cf batch", &cut)
}

/// Where the page lies among them all, in words: `1-200 of 950`.
#[must_use]
pub fn position(state: &State, model: &Model) -> Option<String> {
    let page = page(state, model)?.value()?;
    if page.total == 0 {
        return Some("no trajectory matches".into());
    }
    Some(format!(
        "{}-{} of {}",
        page.offset + 1,
        page.offset + page.rows.len() as u64,
        page.total
    ))
}
