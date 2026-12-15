// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Models view's release actions: the release a selected row names (a
//! run's release stage as `RUN#STAGE`, a stored release by its id), its
//! menu, and the commands that export, merge, export as a GGUF, publish and
//! roll back; and a candidate's evaluation on a capability (`:evaluate
//! CAPABILITY`), promoted by its requirements.

use std::time::Instant;

use super::NOTICE_FOR;
use crate::command::ReleaseCmd;
use crate::control::capabilities::EvaluateAsk;
use crate::control::releases::ReleaseAsk;
use crate::control::Request;
use crate::ids::{Pane, RowId};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::{Model, ModelKind};
use crate::state::{Mode, State};
use crate::{project, Effect};

/// The release the selected row of the Models view names, or why it names
/// none.
pub(super) fn selected_release(state: &State, model: &Model) -> Result<String, String> {
    let Some(RowId::Model(stage)) = state.pane(Pane::Models).selected else {
        return Err("select a release in the Models view (7)".into());
    };
    let row = project::observation(state, model)
        .and_then(|o| o.models.iter().find(|m| m.stage == stage))
        .ok_or("the selected model is not listed yet")?;
    let run = state
        .location
        .run
        .as_ref()
        .ok_or("choose a run to act on its releases")?;
    match row.kind {
        ModelKind::Candidate => Err(format!(
            "{stage} is a candidate: it is released by a promotion first, then its release \
             leaves Splinter"
        )),
        ModelKind::Release => Ok(format!("{}#{stage}", run.0)),
        ModelKind::Stored => stage
            .strip_prefix("release ")
            .map(str::to_owned)
            .ok_or_else(|| format!("{stage} names no stored release")),
    }
}

/// The release actions of the selected row, each opening the command line
/// on its command (a candidate's say why they are not offered).
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    let Some(RowId::Model(stage)) = state.pane(Pane::Models).selected else {
        return None;
    };
    let named = selected_release(state, model);
    let why = named.as_ref().err().cloned();
    let item = |label: &str, action: MenuAction, why: Option<String>| MenuItem {
        label: label.to_owned(),
        action,
        disabled: why,
    };
    let stored = matches!(&named, Ok(n) if !n.contains('#'));
    let candidate = project::observation(state, model)
        .and_then(|o| o.models.iter().find(|m| m.stage == stage))
        .filter(|m| m.kind == ModelKind::Candidate);
    let mut items = vec![item("Show what trained it", MenuAction::Open, None)];
    items.push(item(
        "Evaluate it on a capability and promote it by its requirements (:evaluate CAPABILITY)",
        MenuAction::Evaluate,
        selected_candidate(state, model).err(),
    ));
    if let Some(m) = candidate {
        let trained_on = m
            .candidate
            .as_ref()
            .and_then(|c| c.datasets.first())
            .is_some();
        items.push(item(
            "Show the dataset it trained on",
            MenuAction::ShowDataset,
            (!trained_on).then(|| "its training recorded no dataset".to_owned()),
        ));
    }
    items.extend([
        item(
            "Export its adapter, served by brain alone (:release-export DIR)",
            MenuAction::ReleaseExport,
            why.clone(),
        ),
        item(
            "Merge it into its base through brain (:release-merge DIR)",
            MenuAction::ReleaseMerge,
            why.clone(),
        ),
        item(
            "Publish it to a model repository, private (:publish REPO)",
            MenuAction::ReleasePublish,
            why.clone(),
        ),
        item(
            "Roll an alias back to it (:rollback ALIAS)",
            MenuAction::ReleaseRollback,
            why.or_else(|| {
                (!stored)
                    .then(|| "an alias of the release store moves; a run's release has none".into())
            }),
        ),
    ]);
    Some(Menu {
        title: format!("model {stage}"),
        items,
        selected: 0,
    })
}

/// The candidate the selected row of the Models view names, as `RUN#STAGE`,
/// or why it names none.
fn selected_candidate(state: &State, model: &Model) -> Result<String, String> {
    let Some(RowId::Model(stage)) = state.pane(Pane::Models).selected else {
        return Err("select a candidate in the Models view (7)".into());
    };
    let row = project::observation(state, model)
        .and_then(|o| o.models.iter().find(|m| m.stage == stage))
        .ok_or("the selected model is not listed yet")?;
    if row.kind != ModelKind::Candidate {
        return Err(format!(
            "{stage} is not a candidate: a candidate is evaluated, then released"
        ));
    }
    let run = state
        .location
        .run
        .as_ref()
        .ok_or("choose a run to evaluate its candidates")?;
    Ok(format!("{}#{stage}", run.0))
}

/// Opens the command line on `evaluate`, with the project's capability when
/// it has only one.
pub(super) fn open_evaluate(state: &mut State, model: &Model) {
    let capabilities = project::capabilities::capabilities(model);
    let text = match capabilities {
        [only] => format!("evaluate {}", only.name),
        _ => "evaluate ".to_owned(),
    };
    state.mode = Mode::Command { text };
}

/// Evaluates the candidate selected in the Models view on `capability`.
pub(super) fn evaluate(
    state: &mut State,
    model: &Model,
    capability: String,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match selected_candidate(state, model) {
        Ok(candidate) => ask_evaluation(
            state,
            EvaluateAsk {
                capability,
                candidate,
            },
            now,
            effects,
        ),
        Err(why) => state.notify(why, true, now + NOTICE_FOR),
    }
}

/// Asks for `ask`, or says its command in a read-only session.
pub(super) fn ask_evaluation(
    state: &mut State,
    ask: EvaluateAsk,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if state.read_only {
        state.notify(
            format!("read-only session; {}", ask.command()),
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    effects.push(Effect::Control(Request::Evaluate(Box::new(ask))));
}

/// Opens the command line on the command of `action`.
pub(super) fn open_command(state: &mut State, action: MenuAction) {
    let text = match action {
        MenuAction::ReleaseExport => "release-export ",
        MenuAction::ReleaseMerge => "release-merge ",
        MenuAction::ReleaseGguf => "release-gguf Q8_0 ",
        MenuAction::ReleasePublish => "publish ",
        _ => "rollback ",
    };
    state.mode = Mode::Command { text: text.into() };
}

/// Performs the release command `cmd` on the selected release.
pub(super) fn run(
    state: &mut State,
    model: &Model,
    cmd: ReleaseCmd,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let release = match (&cmd, selected_release(state, model)) {
        (_, Ok(release)) => release,
        // A rollback without a stored release selected moves the alias to
        // the release its current one was trained from.
        (ReleaseCmd::Rollback { .. }, Err(_)) => String::new(),
        (_, Err(why)) => {
            state.notify(why, true, now + NOTICE_FOR);
            return;
        }
    };
    let ask = match cmd {
        ReleaseCmd::Export(out) => ReleaseAsk::Export { release, out },
        ReleaseCmd::Merge(out) => ReleaseAsk::Merge { release, out },
        ReleaseCmd::Gguf { tier, out } => ReleaseAsk::Gguf { release, tier, out },
        ReleaseCmd::Publish {
            repo,
            public,
            license,
            token_file,
            endpoint,
        } => ReleaseAsk::Publish {
            release,
            repo,
            license,
            public,
            token_file,
            endpoint,
            approved: None,
        },
        ReleaseCmd::Rollback { alias } => ReleaseAsk::Rollback {
            alias,
            to: (!release.is_empty() && !release.contains('#')).then_some(release),
            approved: None,
        },
    };
    if state.read_only {
        state.notify(
            format!("read-only session; {}", ask.command()),
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    effects.push(Effect::Control(Request::Release(Box::new(ask))));
}
