// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches where the tasks a model
// learns from are first-class objects beside the runs that used them, for its
// clients. If your team needs expertise in research tooling on the command
// line, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Tasks view: the project's tasks independently of runs, a marked
//! task's first column saying so, and the selected task's attempts across
//! runs below; and the overview's project, what it holds and what can be
//! done next.

use ratatui::Frame;
use splinter_app::geometry::Area;
use splinter_app::model::{Model, TaskRow};
use splinter_app::project::cells::Tone;
use splinter_app::project::{next, tasks};

use super::project::{draw, note, TablePane};
use crate::hits::HitMap;

pub(super) fn tasks(
    frame: &mut Frame<'_>,
    state: &splinter_app::state::State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let inventory = tasks::inventory(model);
    let rows = inventory.map_or(&[][..], |i| i.tasks.as_slice());
    let mut notes = Vec::new();
    if let Some(inventory) = inventory {
        for collection in &inventory.collections {
            if let Some(error) = &collection.error {
                notes.push(note(format!("{}: {error}", collection.file), Tone::Bad));
            }
        }
        if inventory.collections.is_empty() {
            notes.push(note(
                "the project has no task collection".to_owned(),
                Tone::Missing,
            ));
        }
        if !state.marked_tasks.is_empty() {
            notes.push(note(
                format!("{} marked", state.marked_tasks.len()),
                Tone::Accent,
            ));
        }
    }
    let marked = |t: &TaskRow| state.marked_tasks.contains(&tasks::task_id(t));
    draw(
        frame,
        state,
        TablePane {
            spec: &tasks::TASKS,
            items: rows,
            slot: Some(&model.inventory),
            title: "Tasks",
            notes,
            marked: Some(&marked),
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn attempts(
    frame: &mut Frame<'_>,
    state: &splinter_app::state::State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let title = tasks::selected(state, model).map_or_else(
        || "Attempts".to_owned(),
        |t| format!("Attempts at {} across runs", t.id),
    );
    let mut notes = Vec::new();
    // What its last validation found wanting.
    if let Some(v) = tasks::selected(state, model).and_then(|t| t.validation.as_ref()) {
        if !v.valid {
            notes.push(note(
                format!("not valid: {}", v.failed.join("; ")),
                Tone::Bad,
            ));
        }
    }
    if let Some(inventory) = tasks::inventory(model) {
        for (run, why) in &inventory.unread {
            notes.push(note(format!("{} unread: {why}", run.0), Tone::Missing));
        }
    }
    draw(
        frame,
        state,
        TablePane {
            spec: &tasks::ATTEMPTS,
            items: tasks::attempts(state, model),
            slot: Some(&model.inventory),
            title: &title,
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn next(
    frame: &mut Frame<'_>,
    state: &splinter_app::state::State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let rows = next::rows(state, model);
    draw(
        frame,
        state,
        TablePane {
            spec: &next::NEXT,
            items: &rows,
            slot: Some(&model.inventory),
            title: "Project and what can be done next",
            notes: vec![note("Enter takes it".to_owned(), Tone::Dim)],
            marked: None,
        },
        area,
        focused,
        hits,
    );
}
