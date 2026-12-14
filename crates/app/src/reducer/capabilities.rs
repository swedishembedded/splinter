// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Capabilities view's commands: a capability opens its evidence, and a
//! piece of evidence the stage it is in (an evaluation among its run's, a
//! candidate's training curves, a baseline's trials).

use std::time::Instant;

use super::{commands, NOTICE_FOR};
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::{Evidence, EvidenceKind, Model};
use crate::nav::Location;
use crate::project::capabilities;
use crate::state::State;

/// Opens the selection of the Capabilities view's focused pane.
pub(super) fn open(state: &mut State, model: &Model, now: Instant) {
    match (state.focus, state.pane(state.focus).selected) {
        (Pane::Capabilities, Some(RowId::Capability(_))) => state.focus = Pane::Evidence,
        (Pane::Evidence, Some(RowId::Evidence(index))) => {
            let found = capabilities::evidence(state, model)
                .into_iter()
                .find(|e| e.index == index)
                .map(|e| e.evidence);
            let Some(found) = found else {
                return;
            };
            let stage = found.stage.clone();
            let evidence = match found.kind {
                EvidenceKind::Evaluation => Evidence::Evaluation(stage),
                EvidenceKind::Candidate | EvidenceKind::Training => Evidence::Training(stage),
                EvidenceKind::Baseline => Evidence::Attempts(stage),
                EvidenceKind::Release => Evidence::Release(stage),
                EvidenceKind::Dataset => {
                    if let Some(run) = found.run {
                        let to = Location {
                            view: View::Datasets,
                            run: Some(run),
                            stage: None,
                            trial: None,
                            training: None,
                        };
                        commands::navigate(state, to);
                        state.focus = Pane::Datasets;
                        state.awaiting_row = Some((Pane::Datasets, RowId::Dataset(stage)));
                    }
                    return;
                }
                EvidenceKind::Unread => {
                    state.notify(found.text, false, now + NOTICE_FOR);
                    return;
                }
                // A requirement not met leads to where its next learning
                // operation starts: the run's datasets, where a new
                // revision is built and a candidate trained on it.
                EvidenceKind::Requirement { met } => {
                    let Some(run) = found.run else {
                        return;
                    };
                    if !met {
                        let to = Location {
                            view: View::Datasets,
                            run: Some(run),
                            stage: None,
                            trial: None,
                            training: None,
                        };
                        commands::navigate(state, to);
                        state.focus = Pane::Datasets;
                        state.notify(found.text, false, now + NOTICE_FOR);
                    } else {
                        commands::follow(state, run, &Evidence::Training(stage));
                    }
                    return;
                }
            };
            if let Some(run) = found.run {
                commands::follow(state, run, &evidence);
            }
        }
        _ => {}
    }
}

/// The menu of the selected capability or piece of evidence.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    let item = |label: &str| MenuItem {
        label: label.to_owned(),
        action: MenuAction::Open,
        disabled: None,
    };
    match (state.focus, state.pane(state.focus).selected?) {
        (Pane::Capabilities, RowId::Capability(name)) => {
            let mut show = item("Show its evidence");
            if capabilities::selected(state, model).is_some_and(|c| c.evidence.is_empty()) {
                show.disabled = Some("nothing measured it yet".into());
            }
            Some(Menu {
                title: format!("capability {name}"),
                items: vec![show],
                selected: 0,
            })
        }
        (Pane::Evidence, RowId::Evidence(_)) => Some(Menu {
            title: "evidence".into(),
            items: vec![item("Open the stage it is in")],
            selected: 0,
        }),
        _ => None,
    }
}
