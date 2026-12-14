// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What the Trajectories view does: a trajectory opens in the conversation
//! viewer, and `]` and `[` move a page on or back.

use std::time::Instant;

use super::{commands, NOTICE_FOR};
use crate::ids::View;
use crate::model::Model;
use crate::nav::Location;
use crate::project::trajectories;
use crate::state::State;
use crate::value::Slot;

/// Opens the selected trajectory in the conversation viewer.
pub(super) fn open(state: &mut State, model: &Model, now: Instant) {
    let Some(row) = trajectories::selected(state, model) else {
        return;
    };
    if !row.has_trace {
        state.notify("this trial recorded no trajectory", false, now + NOTICE_FOR);
        return;
    }
    let key = row.key.clone();
    let to = Location {
        view: View::Conversation,
        run: Some(key.run.clone()),
        stage: Some(key.stage.clone()),
        trial: Some(key),
        training: None,
    };
    commands::navigate(state, to);
}

/// Moves the page on (`forward`) or back.
pub(super) fn page(state: &mut State, model: &Model, forward: bool, now: Instant) {
    let total = trajectories::page(state, model)
        .and_then(Slot::value)
        .map(|p| p.total);
    let size = trajectories::PAGE;
    let at = state.trajectory_offset;
    state.trajectory_offset = if forward {
        match total {
            Some(total) if at + size < total => at + size,
            _ => {
                state.notify("the last page of trajectories", false, now + NOTICE_FOR);
                return;
            }
        }
    } else {
        at.saturating_sub(size)
    };
}
