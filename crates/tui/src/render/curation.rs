// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Curation view: the project's policies with their problems and
//! calibration beside the selected curation policy's review queue, its
//! group counts in the title, and below them the selected proposal beside
//! its trajectory (or the selected policy while the policies have the
//! focus).

use ratatui::Frame;
use splinter_app::geometry::Area;
use splinter_app::ids::Pane;
use splinter_app::model::Model;
use splinter_app::project::cells::Tone;
use splinter_app::project::curation;
use splinter_app::state::State;

use super::project::{draw, note, TablePane};
use crate::hits::HitMap;

pub(super) fn policies(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let notes = if curation::empty(model) {
        vec![note(
            "none yet: policies/NAME.yaml states how to grade or curate".to_owned(),
            Tone::Missing,
        )]
    } else {
        Vec::new()
    };
    draw(
        frame,
        state,
        TablePane {
            spec: &curation::POLICIES,
            items: curation::policies(model),
            slot: Some(&model.curation),
            title: "Policies",
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn queue(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let shown = curation::shown_policy(state, model);
    let title = shown.map_or_else(
        || "Review queue".to_owned(),
        |p| format!("Review queue of {}", p.name),
    );
    let mut notes = Vec::new();
    if let Some(policy) = shown {
        notes.push(note(curation::counts(policy, false), Tone::Dim));
    }
    if let Some(c) = curation::curation(model) {
        if c.imported > 0 {
            notes.push(note(
                format!("{} stored from a batch", c.imported),
                Tone::Accent,
            ));
        }
        for problem in &c.problems {
            notes.push(note(problem.clone(), Tone::Bad));
        }
    }
    for line in curation::batch_lines(model) {
        notes.push(note(line.text, line.tone));
    }
    let rows = curation::queue(state, model);
    draw(
        frame,
        state,
        TablePane {
            spec: &curation::QUEUE,
            items: rows,
            slot: Some(&model.curation),
            title: &title,
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn curated(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let on_policy = state.focus == Pane::Policies;
    let title = if on_policy {
        curation::selected_policy(state, model)
            .map_or_else(|| "Policy".to_owned(), |p| format!("Policy {}", p.name))
    } else {
        curation::selected_entry(state, model).map_or_else(
            || "Proposal".to_owned(),
            |e| format!("Proposal for {}", e.trial.task),
        )
    };
    let hint = if on_policy {
        "Enter edits it; Y accepts the routine proposals; B runs a batch"
    } else {
        "Enter on the queue: accept, reject or change; K accepts; Enter on a message opens it"
    };
    let rows = curation::curated(state, model);
    draw(
        frame,
        state,
        TablePane {
            spec: &curation::CURATED,
            items: &rows,
            slot: Some(&model.curation),
            title: &title,
            notes: vec![note(hint.to_owned(), Tone::Dim)],
            marked: None,
        },
        area,
        focused,
        hits,
    );
}
