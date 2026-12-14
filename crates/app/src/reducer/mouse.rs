// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The mouse, as the commands the keys run, on the identities the frame
//! drew.

use std::time::Instant;

use super::{commands, focusable, menu, normal};
use crate::bindings::Cmd;
use crate::geometry::clamp_permille;
use crate::ids::{Pane, RowId};
use crate::input::{Hit, MouseAction};
use crate::state::{Mode, State};
use crate::{Effect, Model};

pub(super) fn mouse(
    state: &mut State,
    model: &Model,
    action: MouseAction,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match (&state.mode, &action) {
        (
            Mode::Menu(_),
            MouseAction::Click(Hit::MenuItem(i)) | MouseAction::DoubleClick(Hit::MenuItem(i)),
        ) => {
            menu::activate(state, model, *i, now, effects);
            return;
        }
        (Mode::Menu(_), _) => {
            normal(state);
            return;
        }
        (Mode::Help { scroll }, MouseAction::Scroll { lines, .. }) => {
            let scroll = (*scroll as i64 + i64::from(*lines)).max(0) as usize;
            state.mode = Mode::Help { scroll };
            return;
        }
        (Mode::Help { .. }, _) => {
            normal(state);
            return;
        }
        // A click leaves a prompt; a filter typed so far stays applied.
        (Mode::Search { .. } | Mode::Command { .. } | Mode::Filter { .. }, _) => normal(state),
        (Mode::Report(report), MouseAction::Scroll { lines, .. }) => {
            let mut report = report.clone();
            report.scroll = (report.scroll as i64 + i64::from(*lines)).max(0) as usize;
            state.mode = Mode::Report(report);
            return;
        }
        (Mode::Report(_), _) => {
            normal(state);
            return;
        }
        // The form's document takes the cursor and a selection from the
        // mouse; anything else in a form, or a question, is answered with
        // keys, so a stray click loses nothing typed.
        (Mode::Form(_), _) => {
            super::form::mouse(state, action);
            return;
        }
        (Mode::Document(_), _) => {
            super::document::mouse(state, action);
            return;
        }
        (Mode::Confirm(_) | Mode::Note(_) | Mode::Reason(_), _) => return,
        (Mode::Normal, _) => {}
    }
    match action {
        MouseAction::Click(hit) => click(state, model, hit, now, effects),
        MouseAction::DoubleClick(hit) => {
            let opens = matches!(hit, Hit::Row { .. });
            click(state, model, hit, now, effects);
            if opens {
                commands::run(state, model, Cmd::Open, now, effects);
            }
        }
        MouseAction::RightClick(hit) => {
            if let Hit::Row { pane, row } = hit {
                select(state, pane, row);
            }
            commands::run(state, model, Cmd::Menu, now, effects);
        }
        MouseAction::Scroll { pane, lines } => {
            let pane = pane.filter(|p| focusable(state, *p)).unwrap_or(state.focus);
            commands::scroll(state, model, pane, lines);
        }
        MouseAction::Resize { split, permille } => {
            state.splits.insert(split, clamp_permille(permille));
        }
        MouseAction::ResetSplit(split) => {
            state.splits.remove(&split);
        }
        MouseAction::MarkToggle(Hit::Row {
            pane: Pane::Conversation,
            row: RowId::Step(index),
        }) if focusable(state, Pane::Conversation) => {
            state.focus = Pane::Conversation;
            super::refine::toggle_at(state, model, index, now);
        }
        MouseAction::MarkRange(Hit::Row {
            pane: Pane::Conversation,
            row: RowId::Step(index),
        }) if focusable(state, Pane::Conversation) => {
            state.focus = Pane::Conversation;
            super::refine::mark_range(state, model, index, now);
        }
        // Elsewhere a click with ctrl or shift is a click.
        MouseAction::MarkToggle(hit) | MouseAction::MarkRange(hit) => {
            click(state, model, hit, now, effects);
        }
        MouseAction::Drag(_) | MouseAction::Dismiss => {}
    }
}

fn click(state: &mut State, model: &Model, hit: Hit, now: Instant, effects: &mut Vec<Effect>) {
    match hit {
        Hit::Tab(view) => commands::run(state, model, Cmd::View(view), now, effects),
        Hit::Pane(pane) => {
            if focusable(state, pane) {
                state.focus = pane;
            }
        }
        Hit::Row { pane, row } => select(state, pane, row),
        Hit::Header { pane, column } => {
            if focusable(state, pane) {
                state.focus = pane;
                commands::sort_by(state, column, None, now);
            }
        }
        Hit::Fold { step, call } => {
            if focusable(state, Pane::Conversation) {
                state.focus = Pane::Conversation;
                commands::toggle_call(state, step, call);
            }
        }
        Hit::MenuItem(_) | Hit::Text { .. } => {}
    }
}

/// Focuses `pane` and selects `row` in it.
fn select(state: &mut State, pane: Pane, row: RowId) {
    if focusable(state, pane) {
        state.focus = pane;
        state.pane_mut(pane).selected = Some(row);
    }
}
