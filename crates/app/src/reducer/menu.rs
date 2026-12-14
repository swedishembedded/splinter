// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The context menu of the selection: what it supports, and for each
//! action the workbench does not perform here, why and the command that
//! does.

use std::time::Instant;

use super::{commands, normal, NOTICE_FOR};
use crate::bindings::Cmd;
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::project;
use crate::state::{Mode, State};
use crate::value::Slot;
use crate::{Effect, Model};

fn item(label: &str, action: MenuAction) -> MenuItem {
    MenuItem {
        label: label.to_owned(),
        action,
        disabled: None,
    }
}

/// An action that changes the project: refused in a read-only session, and
/// not performed by the workbench yet in any other; `command` performs it.
fn control(state: &State, label: &str, action: MenuAction, command: &str) -> MenuItem {
    let why = if state.read_only {
        format!("read-only session; `{command}` does it")
    } else {
        format!("not performed from the workbench yet; `{command}` does it")
    };
    MenuItem {
        label: label.to_owned(),
        action,
        disabled: Some(why),
    }
}

/// The menu of the focused pane's selection, if it has one.
fn build(state: &State, model: &Model) -> Option<Menu> {
    let run = state
        .location
        .run
        .as_ref()
        .map(|r| r.0.clone())
        .unwrap_or_default();
    match (state.focus, state.pane(state.focus).selected?) {
        (Pane::Runs, RowId::Run(id)) => Some(Menu {
            title: format!("run {}", id.0),
            items: vec![
                item("Show its stages", MenuAction::Open),
                item("Show its events", MenuAction::ShowEvents),
                control(
                    state,
                    "Resume",
                    MenuAction::Resume,
                    &format!("splinter resume {}", id.0),
                ),
                control(
                    state,
                    "Cancel",
                    MenuAction::Cancel,
                    &format!("splinter cancel {}", id.0),
                ),
                control(
                    state,
                    "Fork",
                    MenuAction::Fork,
                    &format!("splinter fork {} --recipe RECIPE --out RUN", id.0),
                ),
                control(
                    state,
                    "Verify",
                    MenuAction::Verify,
                    &format!("splinter verify {}", id.0),
                ),
            ],
            selected: 0,
        }),
        (Pane::Stages, RowId::Stage(key) | RowId::Slots(key, _)) => {
            let stage = model
                .stages_of(state.location.run.as_ref()?)
                .and_then(Slot::value)?
                .iter()
                .find(|s| s.key == key)?;
            let mut trials = item("Show its trials", MenuAction::ShowTrials);
            if !stage.has_trials {
                trials.disabled = Some("the stage holds no trials".into());
            }
            let mut curves = item("Show its training curves", MenuAction::ShowTraining);
            if !stage.trains() {
                curves.disabled = Some("the stage trains nothing".into());
            }
            let stages = model
                .stages_of(state.location.run.as_ref()?)
                .and_then(Slot::value)?;
            let parts = stages.iter().any(|s| s.key.starts_with(&format!("{key}/")));
            let mut fold = item("Fold or unfold its parts and slots", MenuAction::ToggleFold);
            if stage.slots.is_empty() && !parts {
                fold.disabled = Some("the stage has no parts and no rollout slots".into());
            }
            Some(Menu {
                title: format!("stage {key}"),
                items: vec![
                    trials,
                    curves,
                    fold,
                    control(
                        state,
                        "Retry",
                        MenuAction::Retry,
                        &format!("splinter resume {run}"),
                    ),
                ],
                selected: 0,
            })
        }
        (Pane::Trials, RowId::Trial(key)) => {
            let mut open = item("Open its conversation", MenuAction::Open);
            if project::selected_trial(state, model).is_some_and(|t| !t.has_trace) {
                open.disabled = Some("the trial recorded no trajectory".into());
            }
            Some(Menu {
                title: format!("trial {}", key.label()),
                items: vec![
                    open,
                    control(
                        state,
                        "Retry its slot",
                        MenuAction::Retry,
                        &format!("splinter resume {run}"),
                    ),
                    control(
                        state,
                        "Review",
                        MenuAction::Review,
                        &format!("splinter view {run} --reviews FILE"),
                    ),
                ],
                selected: 0,
            })
        }
        (Pane::Series, RowId::Series(name)) => Some(Menu {
            title: format!("series {name}"),
            items: vec![item("Plot by step or by wall clock", MenuAction::CycleAxis)],
            selected: 0,
        }),
        (Pane::Conversation, RowId::Step(step)) => Some(Menu {
            title: format!("step {}", step + 1),
            items: vec![
                item("Fold or unfold its tool calls", MenuAction::ToggleFold),
                item("Show as chat, JSON or YAML", MenuAction::CycleRaw),
            ],
            selected: 0,
        }),
        _ => None,
    }
}

pub(super) fn open(state: &mut State, model: &Model, now: Instant) {
    match build(state, model) {
        Some(menu) => state.mode = Mode::Menu(menu),
        None => state.notify("nothing selected has actions", false, now + NOTICE_FOR),
    }
}

/// Performs the menu's item `index`, or says why it cannot.
pub(super) fn activate(
    state: &mut State,
    model: &Model,
    index: usize,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let Mode::Menu(menu) = &state.mode else {
        return;
    };
    let Some(chosen) = menu.items.get(index).cloned() else {
        return;
    };
    normal(state);
    if let Some(why) = chosen.disabled {
        state.notify(format!("{}: {why}", chosen.label), false, now + NOTICE_FOR);
        return;
    }
    match chosen.action {
        MenuAction::Open => commands::run(state, model, Cmd::Open, now, effects),
        MenuAction::ShowEvents => {
            commands::run(state, model, Cmd::View(View::Events), now, effects)
        }
        MenuAction::ShowTrials => {
            if let Some(RowId::Stage(key) | RowId::Slots(key, _)) =
                state.pane(Pane::Stages).selected
            {
                commands::open_stage(state, model, &key, now);
            }
        }
        MenuAction::ShowTraining => {
            if let Some(RowId::Stage(key) | RowId::Slots(key, _)) =
                state.pane(Pane::Stages).selected
            {
                commands::open_training(state, &key);
            }
        }
        MenuAction::CycleRaw => commands::run(state, model, Cmd::CycleRaw, now, effects),
        MenuAction::CycleAxis => commands::run(state, model, Cmd::CycleAxis, now, effects),
        MenuAction::ToggleFold => commands::toggle_fold(state, model, now),
        MenuAction::Resume
        | MenuAction::Cancel
        | MenuAction::Fork
        | MenuAction::Verify
        | MenuAction::Retry
        | MenuAction::Review => {}
    }
}
