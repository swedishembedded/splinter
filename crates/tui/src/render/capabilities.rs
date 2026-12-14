// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Capabilities view: each capability with where it stands and why,
//! and the selected one's evidence below, each piece naming its run and
//! stage.

use ratatui::Frame;
use splinter_app::geometry::Area;
use splinter_app::model::Model;
use splinter_app::project::capabilities;
use splinter_app::project::cells::Tone;
use splinter_app::state::State;

use super::project::{draw, note, TablePane};
use crate::hits::HitMap;

pub(super) fn capabilities(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let rows = capabilities::capabilities(model);
    let notes = match model.capabilities.value() {
        Some(all) if all.is_empty() => vec![note(
            "none yet: capabilities/NAME.yaml states what a model should learn".to_owned(),
            Tone::Missing,
        )],
        _ => Vec::new(),
    };
    draw(
        frame,
        state,
        TablePane {
            spec: &capabilities::CAPABILITIES,
            items: rows,
            slot: Some(&model.capabilities),
            title: "Capabilities",
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn evidence(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let selected = capabilities::selected(state, model);
    let title = selected.map_or_else(
        || "Evidence".to_owned(),
        |c| format!("Evidence for {}", c.name),
    );
    let notes = selected
        .map(|c| {
            let measured_on = if c.evaluations.is_empty() {
                String::new()
            } else {
                format!("measured on {}; ", c.evaluations.join(", "))
            };
            vec![note(
                format!("{measured_on}Enter opens the stage"),
                Tone::Dim,
            )]
        })
        .unwrap_or_default();
    let rows = capabilities::evidence(state, model);
    draw(
        frame,
        state,
        TablePane {
            spec: &capabilities::EVIDENCE,
            items: &rows,
            slot: Some(&model.capabilities),
            title: &title,
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}
