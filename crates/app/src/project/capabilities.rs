// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Capabilities view's tables: each capability with where it stands and
//! why, and the selected one's evidence, each piece naming the run and
//! stage it is in.

use super::cells::{Cell, Tone};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind};
use crate::ids::{Pane, RowId};
use crate::model::{CapabilityEvidence, CapabilityRow, EvidenceKind, Model};
use crate::state::State;

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

/// A status's cell.
#[must_use]
pub fn status(status: Option<&str>) -> Cell {
    match status {
        None => Cell::new("?", Tone::Missing),
        Some(s) => Cell::new(
            s,
            match s {
                "acceptance-criteria-met" => Tone::Good,
                "improvement-measured" => Tone::Accent,
                "regression-found" => Tone::Bad,
                "in-development" | "baseline-measured" => Tone::Warn,
                _ => Tone::Dim,
            },
        ),
    }
}

fn capability_cell(c: &CapabilityRow, column: &str) -> Cell {
    match column {
        "capability" => Cell::new(c.name.clone(), Tone::Plain),
        "status" => status(c.status.as_deref()),
        "why" => Cell::new(c.why.clone(), Tone::Dim),
        "about" => c.description.clone().map_or_else(
            || Cell::new("refused", Tone::Bad),
            |d| Cell::new(d, Tone::Plain),
        ),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The project's capabilities.
pub const CAPABILITIES: Spec<CapabilityRow> = Spec {
    pane: Pane::Capabilities,
    columns: &[
        col("capability", "capability", 18, 0),
        col("status", "status", 23, 0),
        flex("why", "why", 20),
        col("about", "what a model should do", 30, 2),
    ],
    fields: &[
        text("capability"),
        text("status"),
        text("why"),
        text("about"),
    ],
    id: |c| RowId::Capability(c.name.clone()),
    cell: capability_cell,
    number: |_, _| None,
};

/// A piece of evidence with its position, as the evidence table holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceRow {
    /// Its position in the capability's evidence.
    pub index: usize,
    /// The evidence.
    pub evidence: CapabilityEvidence,
}

fn evidence_cell(row: &EvidenceRow, column: &str) -> Cell {
    let e = &row.evidence;
    match column {
        "kind" => Cell::new(
            e.kind.as_str(),
            match e.kind {
                EvidenceKind::Candidate | EvidenceKind::Release => Tone::Accent,
                EvidenceKind::Unread | EvidenceKind::Requirement { met: false } => Tone::Bad,
                EvidenceKind::Requirement { met: true } => Tone::Good,
                _ => Tone::Plain,
            },
        ),
        "run" => e.run.as_ref().map_or_else(
            || Cell::new("", Tone::Dim),
            |r| Cell::new(r.0.clone(), Tone::Plain),
        ),
        "stage" => Cell::new(e.stage.clone(), Tone::Dim),
        "shows" => Cell::new(e.text.clone(), Tone::Plain),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The selected capability's evidence.
pub const EVIDENCE: Spec<EvidenceRow> = Spec {
    pane: Pane::Evidence,
    columns: &[
        col("kind", "kind", 10, 0),
        col("run", "run", 16, 1),
        col("stage", "stage", 16, 2),
        flex("shows", "what it shows", 20),
    ],
    fields: &[text("kind"), text("run"), text("stage"), text("shows")],
    id: |e| RowId::Evidence(e.index),
    cell: evidence_cell,
    number: |_, _| None,
};

/// The project's capabilities, as delivered.
#[must_use]
pub fn capabilities(model: &Model) -> &[CapabilityRow] {
    model.capabilities.value().map_or(&[], Vec::as_slice)
}

/// The capability selected in the capabilities table.
#[must_use]
pub fn selected<'a>(state: &State, model: &'a Model) -> Option<&'a CapabilityRow> {
    super::selected_in(
        state,
        Pane::Capabilities,
        &CAPABILITIES,
        capabilities(model),
    )
}

/// The evidence of the selected capability.
#[must_use]
pub fn evidence(state: &State, model: &Model) -> Vec<EvidenceRow> {
    selected(state, model).map_or_else(Vec::new, |c| {
        c.evidence
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, evidence)| EvidenceRow { index, evidence })
            .collect()
    })
}
