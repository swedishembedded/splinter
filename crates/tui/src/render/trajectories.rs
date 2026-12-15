// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Trajectories view: every recorded trajectory of the project, across
//! runs, a page at a time, where the page lies among them in the title.

use ratatui::Frame;
use splinter_app::geometry::Area;
use splinter_app::model::{Model, TrajectoryRow};
use splinter_app::project::cells::Tone;
use splinter_app::project::trajectories;
use splinter_app::state::State;

use super::project::{draw, note, TablePane};
use crate::hits::HitMap;

pub(super) fn trajectories(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let mut notes = Vec::new();
    if let Some(position) = trajectories::position(state, model) {
        notes.push(note(format!("{position};"), Tone::Dim));
    }
    for line in trajectories::batch_lines(state, model) {
        notes.push(note(line.text, line.tone));
    }
    notes.push(note(
        "Enter opens, ] and [ page, f filters by KEY=VALUE".to_owned(),
        Tone::Dim,
    ));
    let marked = |t: &TrajectoryRow| state.marked_trials.contains(&t.key);
    draw(
        frame,
        state,
        TablePane {
            spec: &trajectories::TRAJECTORIES,
            items: trajectories::rows(state, model),
            slot: trajectories::page(state, model),
            title: "Trajectories",
            notes,
            marked: Some(&marked),
        },
        area,
        focused,
        hits,
    );
}
