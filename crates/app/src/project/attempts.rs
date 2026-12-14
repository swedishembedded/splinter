// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The Attempts view's tables: the attempts running now across the
//! project's runs, and the selected one's session followed live, each
//! filtered and sorted as every table is.

use super::cells::{self, Cell, Tone, UNKNOWN};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind, Unit};
use crate::ids::{Pane, RowId};
use crate::model::{AttemptRow, LiveKey, LiveLine, LiveState, LiveView, LiveWho, Model};
use crate::state::State;
use crate::value::Slot;

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

fn optional(value: Option<&String>) -> Cell {
    value.map_or_else(
        || Cell::new(UNKNOWN, Tone::Missing),
        |v| Cell::new(v.clone(), Tone::Dim),
    )
}

fn attempt_cell(a: &AttemptRow, column: &str) -> Cell {
    match column {
        "attempt" => Cell::new(a.name.clone(), Tone::Plain),
        "run" => Cell::new(a.run.0.clone(), Tone::Dim),
        "state" => Cell::new(
            a.state.as_str(),
            match a.state {
                LiveState::Running => Tone::Accent,
                LiveState::Idle | LiveState::Live => Tone::Good,
                LiveState::Gone => Tone::Bad,
                LiveState::Unavailable => Tone::Warn,
            },
        ),
        "elapsed" => cells::reading(&a.elapsed, |s| cells::seconds(*s)),
        "model" => optional(a.model.as_ref()),
        "environment" => optional(a.environment.as_ref()),
        "why" => a.reason.clone().map_or_else(
            || Cell::new("", Tone::Plain),
            |why| Cell::new(why, Tone::Dim),
        ),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The attempts running now.
pub const ATTEMPTS: Spec<AttemptRow> = Spec {
    pane: Pane::Attempts,
    columns: &[
        flex("attempt", "attempt", 18),
        col("run", "run", 12, 2),
        col("state", "state", 12, 0),
        col("elapsed", "elapsed", 8, 1),
        col("model", "model", 14, 3),
        col("environment", "environment", 12, 4),
        col("why", "why", 20, 5),
    ],
    fields: &[
        text("attempt"),
        text("run"),
        text("state"),
        Field {
            name: "elapsed",
            kind: FieldKind::Number(Unit::Seconds),
        },
        text("model"),
        text("environment"),
        text("why"),
    ],
    id: |a| RowId::Attempt(a.run.clone(), a.name.clone()),
    cell: attempt_cell,
    number: |a, c| match c {
        "elapsed" => a.elapsed.value().copied(),
        _ => None,
    },
};

fn line_cell(l: &LiveLine, column: &str) -> Cell {
    match column {
        "who" => Cell::new(
            l.who.as_str(),
            match l.who {
                LiveWho::User => Tone::Accent,
                LiveWho::Correction => Tone::Warn,
                LiveWho::Assistant => Tone::Good,
                LiveWho::Tool => Tone::Dim,
                LiveWho::ToolFailed | LiveWho::Error => Tone::Bad,
            },
        ),
        "what" => Cell::new(l.text.clone(), Tone::Plain),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The followed session's lines.
pub const LIVE: Spec<LiveLine> = Spec {
    pane: Pane::Live,
    columns: &[col("who", "who", 10, 0), flex("what", "what", 20)],
    fields: &[text("who"), text("what")],
    id: |l| RowId::Line(l.index),
    cell: line_cell,
    number: |_, _| None,
};

/// The attempts running now, as delivered.
#[must_use]
pub fn attempts(model: &Model) -> &[AttemptRow] {
    model.attempts.value().map_or(&[], Vec::as_slice)
}

/// The attempt selected in the attempts table.
#[must_use]
pub fn selected<'a>(state: &State, model: &'a Model) -> Option<&'a AttemptRow> {
    super::selected_in(state, Pane::Attempts, &ATTEMPTS, attempts(model))
}

/// The key the selected attempt is followed by, when its session can be
/// reached.
#[must_use]
pub fn followed(state: &State, model: &Model) -> Option<LiveKey> {
    selected(state, model)
        .filter(|a| a.state.reachable())
        .map(|a| LiveKey {
            run: a.run.clone(),
            attempt: a.name.clone(),
        })
}

/// The selected attempt's session, as delivered.
#[must_use]
pub fn live<'a>(state: &State, model: &'a Model) -> Option<&'a Slot<LiveView>> {
    model.live.get(&followed(state, model)?)
}

/// The lines of the selected attempt's session.
#[must_use]
pub fn lines<'a>(state: &State, model: &'a Model) -> &'a [LiveLine] {
    live(state, model)
        .and_then(Slot::value)
        .map_or(&[], |v| v.lines.as_slice())
}

/// What the live pane says above its lines: the session, its state, the
/// answer being written, tokens, corrections, and whether what is held is
/// incomplete or why following stopped.
#[must_use]
pub fn summary(state: &State, model: &Model) -> Vec<(String, Tone)> {
    let Some(attempt) = selected(state, model) else {
        return vec![("no attempt is running".into(), Tone::Missing)];
    };
    let mut out = vec![(
        format!(
            "{} of {}: {}{}",
            attempt.name,
            attempt.run.0,
            attempt.state.as_str(),
            attempt
                .reason
                .as_deref()
                .map(|r| format!(" ({r})"))
                .unwrap_or_default()
        ),
        Tone::Plain,
    )];
    if !attempt.state.reachable() {
        out.push((
            "no live view: its finished trial shows its trajectory".into(),
            Tone::Dim,
        ));
        return out;
    }
    let Some(slot) = live(state, model) else {
        return out;
    };
    let view = match slot {
        Slot::Pending => {
            out.push((format!("following {}", cells::PENDING), Tone::Missing));
            return out;
        }
        Slot::Failed(error) => {
            out.push((format!("not followed: {error}"), Tone::Bad));
            return out;
        }
        Slot::Stale(view, error) => {
            out.push((format!("following stopped: {error}"), Tone::Bad));
            view
        }
        Slot::Ready(view) => view,
    };
    let tokens = |n: Option<u64>| n.map_or_else(|| "unmeasured".to_owned(), |n| n.to_string());
    out.push((
        format!(
            "session {} - {} - tokens in {} out {} - {} correction(s)",
            view.session_id.as_deref().unwrap_or(UNKNOWN),
            view.state.as_deref().unwrap_or(UNKNOWN),
            tokens(view.input_tokens),
            tokens(view.output_tokens),
            view.corrections
        ),
        Tone::Dim,
    ));
    if let Some(writing) = &view.writing {
        out.push((format!("writing: {writing}"), Tone::Accent));
    }
    if view.incomplete || view.earlier > 0 {
        out.push((
            format!(
                "incomplete: {} earlier line(s) let go of{}",
                view.earlier,
                if view.incomplete { ", events lost" } else { "" }
            ),
            Tone::Warn,
        ));
    }
    if let Some(ended) = &view.ended {
        out.push((format!("following stopped: {ended}"), Tone::Dim));
    }
    out
}
