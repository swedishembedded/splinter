// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Curation view's commands: a policy opens beside its YAML; a queued
//! proposal opens the verdict's form (accept, reject with the reason, or
//! change, its decision prefilled), is accepted with `K`, graded by a
//! person, or followed to its conversation; the routine proposals of a
//! policy are accepted with `Y`, its calibration shown on the menu; and a
//! batch over the marked trials (else the trajectory selected in the
//! Trajectories view, else the stage in view) starts from a form with `B`.

use std::time::Instant;

use super::{commands, document, NOTICE_FOR};
use crate::control::Request;
use crate::document::{BatchScope, DocumentKind};
use crate::event::Effect;
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction};
use crate::model::{Model, PolicyKind};
use crate::nav::Location;
use crate::project::curation;
use crate::state::State;

fn refused_read_only(state: &mut State, command: &str, now: Instant) -> bool {
    if state.read_only {
        state.notify(
            format!("read-only session; `{command}` does it"),
            false,
            now + NOTICE_FOR,
        );
    }
    state.read_only
}

/// Opens the selection of the Curation view's focused pane.
pub(super) fn open(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    match (state.focus, state.pane(state.focus).selected) {
        (Pane::Policies, Some(RowId::Policy(_))) => {
            let Some(policy) = curation::selected_policy(state, model) else {
                return;
            };
            let file = policy.file.clone();
            if refused_read_only(state, &format!("splinter curation check {file}"), now) {
                return;
            }
            document::open(state, DocumentKind::Policy { file }, effects);
        }
        (Pane::Queue, Some(RowId::Queued(..))) => decide(state, model, now, effects),
        (Pane::Curated, Some(RowId::Line(index))) => {
            let step = curation::curated(state, model)
                .into_iter()
                .find(|l| l.index == index)
                .and_then(|l| l.step);
            if step.is_some() {
                conversation(state, model, step);
            }
        }
        _ => {}
    }
}

/// Shows the selected queued trajectory's conversation, at `step`.
fn conversation(state: &mut State, model: &Model, step: Option<usize>) {
    let Some(entry) = curation::selected_entry(state, model) else {
        return;
    };
    let to = Location {
        view: View::Conversation,
        run: Some(entry.trial.run.clone()),
        stage: Some(entry.trial.stage.clone()),
        trial: Some(entry.trial.clone()),
        training: None,
    };
    commands::navigate(state, to);
    if let Some(step) = step {
        state.awaiting_row = Some((Pane::Conversation, RowId::Step(step)));
    }
}

/// Opens the verdict's form on the selected proposal.
fn decide(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(entry) = curation::selected_entry(state, model).cloned() else {
        return;
    };
    let Some(proposal) = entry.proposal else {
        state.notify(
            "no proposal yet: run a batch (B) to ask the decision model",
            false,
            now + NOTICE_FOR,
        );
        return;
    };
    let command = format!("splinter curation accept|reject|change {}", proposal.id);
    if refused_read_only(state, &command, now) {
        return;
    }
    let kind = DocumentKind::CurationDecision {
        proposal: proposal.id,
        task: entry.trial.task,
    };
    document::open(state, kind, effects);
}

/// Accepts the selected proposal as it stands.
pub(super) fn accept(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let proposal = (state.view() == View::Curation)
        .then(|| curation::selected_entry(state, model))
        .flatten()
        .and_then(|e| e.proposal.clone());
    let Some(proposal) = proposal else {
        state.notify(
            "select a proposal in the review queue to accept it",
            false,
            now + NOTICE_FOR,
        );
        return;
    };
    if proposal.admission.is_none() {
        state.notify(
            "the proposal holds no decision: change it instead (Enter)",
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    let command = format!("splinter curation accept {}", proposal.id);
    if refused_read_only(state, &command, now) {
        return;
    }
    effects.push(Effect::Control(Request::AcceptProposal {
        proposal: proposal.id,
    }));
}

/// Accepts every routine proposal of the policy whose queue is shown.
pub(super) fn accept_routine(
    state: &mut State,
    model: &Model,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let Some(policy) = curation::shown_policy(state, model).map(|p| p.name.clone()) else {
        state.notify("no curation policy to accept for", false, now + NOTICE_FOR);
        return;
    };
    let command = format!("splinter curation accept --routine --policy {policy}");
    if refused_read_only(state, &command, now) {
        return;
    }
    effects.push(Effect::Control(Request::AcceptRoutine { policy }));
}

/// Opens a batch's form over the marked trials, else the stage in view.
pub(super) fn batch(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    if refused_read_only(
        state,
        "splinter curation propose --policy POLICY --run RUN --stage STAGE",
        now,
    ) {
        return;
    }
    let marked: Vec<_> = state.marked_trials.iter().cloned().collect();
    let (run, stage, trials) = match marked.first() {
        Some(first) => {
            let same = marked
                .iter()
                .all(|k| k.run == first.run && k.stage == first.stage);
            if !same {
                state.notify(
                    "the marked trials are of several stages: a batch is over one stage",
                    false,
                    now + NOTICE_FOR,
                );
                return;
            }
            (Some(first.run.0.clone()), Some(first.stage.clone()), marked)
        }
        // The trajectory selected in the Trajectories view, else the
        // stage in view.
        None => match (
            state.view(),
            crate::project::trajectories::selected(state, model),
        ) {
            (View::Trajectories, Some(row)) => (
                Some(row.key.run.0.clone()),
                Some(row.key.stage.clone()),
                vec![row.key.clone()],
            ),
            _ => (
                state.location.run.as_ref().map(|r| r.0.clone()),
                state.location.stage.clone(),
                Vec::new(),
            ),
        },
    };
    let policy = curation::shown_policy(state, model).map(|p| p.name.clone());
    let kind = DocumentKind::CurationBatch(Box::new(BatchScope {
        policy,
        run,
        stage,
        trials,
    }));
    document::open(state, kind, effects);
}

/// Opens a person's grade's form on the selected queued trajectory.
fn grade(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(entry) = curation::selected_entry(state, model) else {
        return;
    };
    let kind = DocumentKind::PersonGrade {
        run: entry.trial.run.0.clone(),
        stage: entry.trial.stage.clone(),
        slot: entry.slot.clone(),
    };
    if refused_read_only(state, &kind.command(), now) {
        return;
    }
    document::open(state, kind, effects);
}

/// Performs a curation menu item.
pub(super) fn activate(
    state: &mut State,
    model: &Model,
    action: MenuAction,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match action {
        MenuAction::AcceptProposal => accept(state, model, now, effects),
        MenuAction::AcceptRoutine => accept_routine(state, model, now, effects),
        MenuAction::CurationBatch => batch(state, model, now, effects),
        MenuAction::Grade => grade(state, model, now, effects),
        MenuAction::ShowConversation => conversation(state, model, None),
        MenuAction::ShowBatchRun => {
            if let Some(batch) = curation::newest_batch(model) {
                commands::show_run(state, batch.run.clone());
            }
        }
        _ => {}
    }
}

/// The menu of the selected policy or queued trajectory.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    use super::control::item;
    match (state.focus, state.pane(state.focus).selected?) {
        (Pane::Policies, RowId::Policy(name)) => {
            let policy = curation::selected_policy(state, model)?;
            let mut items = vec![item(
                state,
                "Edit it beside its YAML",
                MenuAction::Open,
                &format!("splinter curation check {}", policy.file),
                None,
            )];
            if policy.kind == PolicyKind::Curation {
                let calibration = policy.calibrations.last().map_or_else(
                    || "uncalibrated: every proposal goes to a person".to_owned(),
                    curation::verdict,
                );
                items.push(item(
                    state,
                    &format!(
                        "Accept its {} routine proposals ({calibration})",
                        policy.routine
                    ),
                    MenuAction::AcceptRoutine,
                    &format!("splinter curation accept --routine --policy {name}"),
                    (policy.routine == 0)
                        .then(|| "no proposal may be accepted without a person".to_owned()),
                ));
            }
            let newest = curation::newest_batch(model);
            items.push(item(
                state,
                "Run a batch of proposals or grades",
                MenuAction::CurationBatch,
                &format!("splinter curation propose --policy {name} --run RUN --stage STAGE"),
                None,
            ));
            items.push(item(
                state,
                &newest.map_or_else(
                    || "Show the run of the newest batch".to_owned(),
                    |b| {
                        format!(
                            "Show the run of batch {} ({})",
                            b.id,
                            curation::state_word(b)
                        )
                    },
                ),
                MenuAction::ShowBatchRun,
                "splinter query stages RUN",
                newest.is_none().then(|| "no batch was started".to_owned()),
            ));
            Some(Menu {
                title: format!("policy {name}"),
                items,
                selected: 0,
            })
        }
        (Pane::Queue, RowId::Queued(..)) => {
            let entry = curation::selected_entry(state, model)?;
            let id = entry
                .proposal
                .as_ref()
                .map_or_else(String::new, |p| p.id.clone());
            let undecided = entry.proposal.as_ref().map_or_else(
                || Some("no proposal yet".to_owned()),
                |p| {
                    p.admission
                        .is_none()
                        .then(|| "it holds no decision: change it".to_owned())
                },
            );
            Some(Menu {
                title: format!("{} ({})", entry.trial.task, entry.group),
                items: vec![
                    item(
                        state,
                        "Accept the proposal as it stands",
                        MenuAction::AcceptProposal,
                        &format!("splinter curation accept {id}"),
                        undecided,
                    ),
                    item(
                        state,
                        "Reject or change it, its decision prefilled",
                        MenuAction::Open,
                        &format!("splinter curation change {id} --decision FILE"),
                        entry
                            .proposal
                            .is_none()
                            .then(|| "no proposal yet".to_owned()),
                    ),
                    item(
                        state,
                        "Grade the trajectory as a person",
                        MenuAction::Grade,
                        "splinter curation person-grade",
                        None,
                    ),
                    item(
                        state,
                        "Open its conversation",
                        MenuAction::ShowConversation,
                        "splinter query trial",
                        None,
                    ),
                ],
                selected: 0,
            })
        }
        _ => None,
    }
}
