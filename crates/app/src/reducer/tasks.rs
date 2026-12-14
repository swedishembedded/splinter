// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches where the tasks a
// model learns from are first-class objects beside the runs that used them,
// for its clients. If your team needs expertise in authoring agent tasks,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Tasks view's commands: a task opens its attempts across runs, an
//! attempt its conversation; a task's menu, with why each action that
//! cannot be taken cannot; playing a task where a run's interactive stage
//! holds it.

use std::time::Instant;

use super::{commands, control, NOTICE_FOR};
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::{Model, TaskAttempt, Verdict};
use crate::nav::Location;
use crate::project::tasks;
use crate::state::State;
use crate::Effect;

/// Opens the selection of the Tasks view's focused pane; whether it was
/// one of the view's.
pub(super) fn open(state: &mut State, model: &Model, now: Instant) -> bool {
    match (state.focus, state.pane(state.focus).selected) {
        (Pane::Tasks, Some(RowId::Task(..))) => state.focus = Pane::TaskAttempts,
        (Pane::TaskAttempts, Some(RowId::Trial(key))) => {
            let traced = tasks::attempts(state, model)
                .iter()
                .find(|a| a.trial == key)
                .is_none_or(|a| a.has_trace);
            if traced {
                let to = Location {
                    view: View::Conversation,
                    run: Some(key.run.clone()),
                    stage: Some(key.stage.clone()),
                    trial: Some(key),
                    training: None,
                };
                commands::navigate(state, to);
            } else {
                state.notify(
                    "this attempt recorded no trajectory",
                    false,
                    now + NOTICE_FOR,
                );
            }
        }
        _ => return false,
    }
    true
}

/// The attempt of the selected task a session is played on: the last one
/// in an interactive stage whose run no controller runs; else why none is.
fn playable<'m>(state: &State, model: &'m Model) -> Result<&'m TaskAttempt, String> {
    let attempts = tasks::attempts(state, model);
    let interactive: Vec<&TaskAttempt> = attempts.iter().filter(|a| a.interactive).collect();
    let Some(last) = interactive.last() else {
        return Err(
            "no run's interactive stage holds it (`interactive: true` in the recipe)".into(),
        );
    };
    interactive
        .iter()
        .rev()
        .find(|a| control::verdict(model, &a.trial.run) != Some(Verdict::Running))
        .copied()
        .ok_or_else(|| {
            format!(
                "its controller is running {}: a session is played while no controller holds \
                 the run",
                last.trial.run.0
            )
        })
}

/// The menu of the selected task.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    let task = tasks::selected(state, model)?;
    let mut open = MenuItem {
        label: "Show its attempts across runs".into(),
        action: MenuAction::Open,
        disabled: None,
    };
    if tasks::attempts(state, model).is_empty() {
        open.disabled = Some("no run attempted it yet".into());
    }
    let play = playable(state, model);
    let command = match &play {
        Ok(a) => format!(
            "splinter play {} --stage {} --task {}",
            a.trial.run.0, a.trial.stage, task.id
        ),
        Err(_) => format!("splinter play RUN --stage STAGE --task {}", task.id),
    };
    Some(Menu {
        title: format!("task {}", task.id),
        items: vec![
            open,
            control::item(
                state,
                "Play it in Sven here",
                MenuAction::Play,
                &command,
                play.err(),
            ),
        ],
        selected: 0,
    })
}

/// Plays the selected task where a run's interactive stage holds it.
pub(super) fn play(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    match playable(state, model) {
        Ok(attempt) => effects.push(Effect::Play {
            run: attempt.trial.run.clone(),
            stage: attempt.trial.stage.clone(),
            task: attempt.trial.task.clone(),
        }),
        Err(why) => state.notify(why, false, now + NOTICE_FOR),
    }
}
