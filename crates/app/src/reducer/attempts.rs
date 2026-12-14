// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The Attempts view's commands: attach to the selected running attempt
//! (the terminal handed to sven's own interface, as Play hands it to a
//! played session), and correct it with one line that steers its turn.
//! Each is refused with the reason when the attempt cannot be reached, and
//! for an attempt read through a run's status endpoint, which only reads: it
//! is followed here and corrected or attached to on the host it runs on.

use std::time::Instant;

use super::NOTICE_FOR;
use crate::control::Request;
use crate::event::Effect;
use crate::ids::View;
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::{AttemptRow, Model};
use crate::project::attempts;
use crate::state::{Mode, State};

/// How `attempt` stands, and why when it says.
fn standing(attempt: &AttemptRow) -> String {
    format!(
        "{} is {}{}",
        attempt.name,
        attempt.state.as_str(),
        attempt
            .reason
            .as_deref()
            .map(|r| format!(": {r}"))
            .unwrap_or_default()
    )
}

/// The selected running attempt whose session this host can act on, or why
/// there is none.
fn reachable<'m>(state: &State, model: &'m Model) -> Result<&'m AttemptRow, String> {
    if state.view() != View::Attempts {
        return Err("choose a running attempt in the Attempts view (A)".into());
    }
    if state.read_only {
        return Err("this session cannot act on the project".into());
    }
    let attempt =
        attempts::selected(state, model).ok_or_else(|| "no attempt is running".to_owned())?;
    if let Some(endpoint) = &attempt.endpoint {
        return Err(format!(
            "{} runs on another host and is read through its status endpoint ({endpoint}), which \
             only reads: correct it or attach to it on that host (`splinter attempts correct|attach`)",
            attempt.name
        ));
    }
    if attempt.state.reachable() {
        Ok(attempt)
    } else {
        Err(standing(attempt))
    }
}

/// Hands the terminal to the selected running attempt's session.
pub(super) fn attach(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    match reachable(state, model) {
        Ok(attempt) => effects.push(Effect::Attach {
            run: attempt.run.clone(),
            attempt: attempt.name.clone(),
        }),
        Err(why) => state.notify(why, true, now + NOTICE_FOR),
    }
}

/// Opens the command line on `steer `, for a correction of the selected
/// running attempt.
pub(super) fn open_steer(state: &mut State, model: &Model, now: Instant) {
    match reachable(state, model) {
        Ok(_) => {
            state.mode = Mode::Command {
                text: "steer ".into(),
            }
        }
        Err(why) => state.notify(why, true, now + NOTICE_FOR),
    }
}

/// Sends `text` to the selected running attempt as a correction.
pub(super) fn steer(
    state: &mut State,
    model: &Model,
    text: String,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match reachable(state, model) {
        Ok(attempt) => effects.push(Effect::Control(Request::Steer {
            run: attempt.run.clone(),
            attempt: attempt.name.clone(),
            text,
        })),
        Err(why) => state.notify(why, true, now + NOTICE_FOR),
    }
}

/// The menu of the selected running attempt: each action, or why it cannot
/// be taken.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    let attempt = attempts::selected(state, model)?;
    let disabled = reachable(state, model).err();
    // Following is read-only: an attempt read through an endpoint is followed.
    let followable = (!attempt.state.reachable()).then(|| standing(attempt));
    let item = |label: &str, action| MenuItem {
        label: label.to_owned(),
        action,
        disabled: disabled.clone(),
    };
    Some(Menu {
        title: format!("attempt {} of {}", attempt.name, attempt.run.0),
        items: vec![
            MenuItem {
                label: "Follow it live".into(),
                action: MenuAction::Open,
                disabled: followable,
            },
            item("Attach in sven (detach to come back)", MenuAction::Attach),
            item("Send a correction", MenuAction::Steer),
        ],
        selected: 0,
    })
}
