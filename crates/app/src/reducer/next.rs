// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that tell a person
// what a project holds and what can be done next, for its clients. If your
// team needs expertise in operator interfaces for learning pipelines, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The overview's project lines: each opens where what it names is kept,
//! or takes the next step it names (the new-task form, the new-run form on
//! a standard learning workflow), or says why it cannot.

use std::time::Instant;

use splinter_sdk::factory::stdlib;

use super::{commands, control, NOTICE_FOR};
use crate::bindings::Cmd;
use crate::document::DocumentKind;
use crate::form::Purpose;
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::Model;
use crate::project::next::{self, NextRow, DOCUMENTS_WORKFLOW, SESSIONS_WORKFLOW};
use crate::state::{Mode, State};
use crate::Effect;

/// The selected project line.
fn selected(state: &State, model: &Model) -> Option<NextRow> {
    let RowId::Next(id) = state.pane(Pane::Next).selected? else {
        return None;
    };
    next::rows(state, model).into_iter().find(|r| r.id == id)
}

/// Takes the selected project line.
pub(super) fn open(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(row) = selected(state, model) else {
        return;
    };
    if let Some(why) = row.disabled {
        state.notify(format!("{}: {why}", row.what), false, now + NOTICE_FOR);
        return;
    }
    let workflow = |name: &str| format!("{}{name}", stdlib::PREFIX);
    match row.id {
        "tasks" | "review" => commands::run(state, model, Cmd::View(View::Tasks), now, effects),
        "capabilities" => commands::run(state, model, Cmd::View(View::Capabilities), now, effects),
        "attempts" => commands::run(state, model, Cmd::View(View::Attempts), now, effects),
        "configuration" => super::document::open(state, DocumentKind::ProjectConfig, effects),
        "create-task" => super::tasks::new_task(state, now, effects),
        "import-tasks" => super::tasks::import_tasks(state, now, effects),
        "learn-sessions" => start(state, model, workflow(SESSIONS_WORKFLOW), now, effects),
        "learn-documents" => start(state, model, workflow(DOCUMENTS_WORKFLOW), now, effects),
        _ => {}
    }
}

/// The new-run form, its recipe `recipe` once the recipes are listed.
fn start(
    state: &mut State,
    model: &Model,
    recipe: String,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    control::open_form(state, model, Purpose::New, now, effects);
    if let Mode::Form(form) = &mut state.mode {
        form.wanted = Some(recipe);
    }
}

/// The menu of the selected project line: the one thing it does.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    let row = selected(state, model)?;
    Some(Menu {
        title: row.what.to_owned(),
        items: vec![MenuItem {
            label: row.what.to_owned(),
            action: MenuAction::Open,
            disabled: row.disabled,
        }],
        selected: 0,
    })
}
