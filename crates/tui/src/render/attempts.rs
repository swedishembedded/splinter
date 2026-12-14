// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The Attempts view: the attempts running now across the project's runs,
//! and the selected one's session followed live below, its state, tokens
//! and corrections in the title.

use ratatui::Frame;
use splinter_app::geometry::Area;
use splinter_app::model::Model;
use splinter_app::project::attempts;
use splinter_app::project::cells::Tone;
use splinter_app::state::State;

use super::project::{draw, note, TablePane};
use crate::hits::HitMap;

pub(super) fn attempts(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let notes = match model.attempts.value() {
        Some(all) if all.is_empty() => vec![note(
            "none running: an attempt stage's attempts show here while they work".to_owned(),
            Tone::Missing,
        )],
        _ => vec![note(
            "Enter follows, e attaches, s corrects".to_owned(),
            Tone::Dim,
        )],
    };
    draw(
        frame,
        state,
        TablePane {
            spec: &attempts::ATTEMPTS,
            items: attempts::attempts(model),
            slot: Some(&model.attempts),
            title: "Running attempts",
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn live(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let notes = attempts::summary(state, model)
        .into_iter()
        .map(|(text, tone)| note(format!("{text};"), tone))
        .collect();
    draw(
        frame,
        state,
        TablePane {
            spec: &attempts::LIVE,
            items: attempts::lines(state, model),
            slot: attempts::live(state, model),
            title: "Live session",
            notes,
            marked: None,
        },
        area,
        focused,
        hits,
    );
}
