// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The actions that change the project: whether each may be taken on the
//! selection and why not, the dialogs that ask before one is, and what the
//! workbench does with what came of it. Every action leaves as an
//! [`Effect::Control`] request; nothing here performs one.

use std::time::Instant;

use splinter_sdk::review::Decision;

use super::{commands, normal, NOTICE_FOR};
use crate::control::{Outcome, Request};
use crate::form::{Purpose, RunForm};
use crate::ids::{Pane, RowId, View};
use crate::menu::{MenuAction, MenuItem};
use crate::model::{RunId, RunProgress, Stage, Verdict, SEALED};
use crate::state::{Confirm, Mode, Note, Report, State};
use crate::value::Slot;
use crate::{Effect, Model};

/// An action that changes the project, with the command that performs it.
pub(super) fn item(
    state: &State,
    label: &str,
    action: MenuAction,
    command: &str,
    why_not: Option<String>,
) -> MenuItem {
    let disabled = if state.read_only && mutates(action) {
        Some(format!("read-only session; `{command}` does it"))
    } else {
        why_not
    };
    MenuItem {
        label: label.to_owned(),
        action,
        disabled,
    }
}

/// Whether `action` changes the project (a verification only reads).
fn mutates(action: MenuAction) -> bool {
    !matches!(
        action,
        MenuAction::Verify | MenuAction::ShowConversation | MenuAction::ShowBatchRun
    )
}

/// What the project's status says `run` needs, when it was read.
pub(super) fn verdict(model: &Model, run: &RunId) -> Option<Verdict> {
    model
        .overview
        .value()?
        .runs
        .iter()
        .find(|r| &r.id == run)?
        .verdict
}

fn progress<'m>(model: &'m Model, run: &RunId) -> Option<&'m RunProgress> {
    model
        .runs
        .value()?
        .iter()
        .find(|r| &r.id == run)
        .map(|r| &r.progress)
}

/// Why `run` cannot be continued now, if it cannot.
pub(super) fn why_not_resume(model: &Model, run: &RunId) -> Option<String> {
    match verdict(model, run) {
        Some(Verdict::Running) => Some("its controller is running it".into()),
        Some(Verdict::Complete) => Some("the run is complete".into()),
        Some(Verdict::Changed) => Some(
            "its recipe or pinned tasks changed since it started: Fork carries the change".into(),
        ),
        Some(_) => None,
        None => match progress(model, run) {
            Some(RunProgress::Finished) => Some("the run is complete".into()),
            Some(RunProgress::Unknown(why)) => Some(format!("its records cannot be read: {why}")),
            _ => None,
        },
    }
}

/// Why `run` cannot be cancelled, if it cannot.
pub(super) fn why_not_cancel(model: &Model, run: &RunId) -> Option<String> {
    match verdict(model, run) {
        Some(Verdict::Running) => None,
        Some(other) => Some(format!("no controller runs it (it is {})", other.as_str())),
        None => match progress(model, run) {
            Some(RunProgress::Unfinished) => None,
            _ => Some("no controller runs it".into()),
        },
    }
}

/// Why `run`'s records cannot be acted on (forked, verified, exported).
fn why_not_read(model: &Model, run: &RunId) -> Option<String> {
    match progress(model, run) {
        Some(RunProgress::Unknown(why)) => Some(format!("its records cannot be read: {why}")),
        None => Some("the run is not listed".into()),
        _ => None,
    }
}

/// The control actions of the run `id`.
pub(super) fn run_items(state: &State, model: &Model, id: &RunId) -> Vec<MenuItem> {
    let run = &id.0;
    vec![
        item(
            state,
            "Resume",
            MenuAction::Resume,
            &format!("splinter resume {run} --detach"),
            why_not_resume(model, id),
        ),
        item(
            state,
            "Cancel",
            MenuAction::Cancel,
            &format!("splinter cancel {run}"),
            why_not_cancel(model, id),
        ),
        item(
            state,
            "Fork with a changed recipe or bindings",
            MenuAction::Fork,
            &format!("splinter fork {run} --recipe RECIPE --out DIR --detach"),
            why_not_read(model, id),
        ),
        item(
            state,
            "Replicate with new seeds",
            MenuAction::Replicate,
            &format!("splinter fork {run} --replicate --out DIR --detach"),
            why_not_read(model, id),
        ),
        item(
            state,
            "Verify its products",
            MenuAction::Verify,
            &format!("splinter verify {run}"),
            why_not_read(model, id),
        ),
        item(
            state,
            "Export as a bundle",
            MenuAction::Export,
            &format!("splinter export {run} --out FILE"),
            why_not_read(model, id),
        ),
        item(
            state,
            "New run",
            MenuAction::NewRun,
            "splinter run RECIPE --out DIR --detach",
            None,
        ),
    ]
}

/// The stage `key` of the run in focus.
pub(super) fn stage<'m>(state: &State, model: &'m Model, key: &str) -> Option<&'m Stage> {
    model
        .stages_of(state.location.run.as_ref()?)
        .and_then(Slot::value)?
        .iter()
        .find(|s| s.key == key)
}

/// The review and play actions of a trial of `stage`.
pub(super) fn trial_items(
    state: &State,
    model: &Model,
    run: &RunId,
    stage: Option<&Stage>,
    task: &str,
) -> Vec<MenuItem> {
    let sealed = stage.is_some_and(|s| s.sealed).then(|| SEALED.to_owned());
    let reviews = format!("splinter view {} --reviews reviews/decisions.jsonl", run.0);
    let review = |label: &str, action| item(state, label, action, &reviews, sealed.clone());
    let key = stage.map_or("STAGE", |s| s.key.as_str());
    let play_why = sealed.clone().or_else(|| match stage {
        Some(s) if !s.interactive => {
            Some("the stage is not interactive (`interactive: true` in the recipe)".into())
        }
        None => Some("its stage is not listed".into()),
        _ => (verdict(model, run) == Some(Verdict::Running)).then(|| {
            "its controller is running it: a session is played while no controller holds the run"
                .to_owned()
        }),
    });
    vec![
        review("Approve this trial", MenuAction::Approve),
        review("Reject this trial", MenuAction::Reject),
        review("Note on this trial", MenuAction::Note),
        review("Approve its task", MenuAction::ApproveTask),
        review("Reject its task", MenuAction::RejectTask),
        item(
            state,
            "Play its task here",
            MenuAction::Play,
            &format!("splinter play {} --stage {key} --task {task}", run.0),
            play_why,
        ),
    ]
}

/// The run `new` names when it is free among the project's runs, else
/// `new-2`, `new-3`, ...
pub(super) fn free_name(model: &Model, new: &str) -> String {
    let taken = |name: &str| {
        model
            .runs
            .value()
            .is_some_and(|runs| runs.iter().any(|r| r.id.0 == name))
    };
    if !taken(new) {
        return new.to_owned();
    }
    (2..)
        .map(|n| format!("{new}-{n}"))
        .find(|name| !taken(name))
        .unwrap_or_else(|| new.to_owned())
}

/// Opens the form a run is started or forked from.
pub(super) fn open_form(
    state: &mut State,
    model: &Model,
    purpose: Purpose,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if state.read_only {
        state.notify(
            "read-only session; `splinter run RECIPE --out DIR --detach` starts a run",
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    let out = match &purpose {
        Purpose::New => free_name(model, "runs/new"),
        Purpose::Fork(from) => free_name(model, &format!("{}-fork", from.0)),
    };
    state.mode = Mode::Form(Box::new(RunForm::new(purpose, out)));
    effects.push(Effect::Control(Request::Recipes));
}

/// What is done when the menu's control `action` is chosen on the
/// selection (it was enabled).
pub(super) fn activate(
    state: &mut State,
    model: &Model,
    action: MenuAction,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let run = state.location.run.clone();
    match (action, run) {
        (MenuAction::NewRun, _) => open_form(state, model, Purpose::New, now, effects),
        (MenuAction::Fork, Some(run)) => open_form(state, model, Purpose::Fork(run), now, effects),
        (MenuAction::Resume | MenuAction::Retry, Some(run)) if state.focus != Pane::Jobs => {
            effects.push(Effect::Control(Request::Resume { run }));
        }
        (MenuAction::Retry, _) => effects.push(Effect::Control(Request::Retry)),
        (MenuAction::Verify, Some(run)) => effects.push(Effect::Control(Request::Verify { run })),
        (MenuAction::Cancel, Some(run)) => {
            state.mode = Mode::Confirm(Confirm {
                title: format!("Cancel run {}?", run.0),
                lines: vec![
                    "Its controller stops and kills the attempts it runs.".into(),
                    "What is committed stays; Resume continues it.".into(),
                    "y cancels it, n or Esc keeps it running.".into(),
                ],
                request: Request::Cancel { run: run.clone() },
                drawn: run,
            });
        }
        (MenuAction::Replicate, Some(run)) => {
            let out = free_name(model, &format!("{}-replicate", run.0));
            state.mode = Mode::Confirm(Confirm {
                title: format!("Replicate run {}?", run.0),
                lines: vec![
                    format!("Its recipe runs again into {out} with every seed drawn anew."),
                    "What a seed reaches is new work; the rest is reused.".into(),
                    "y starts it as a detached job, n or Esc does nothing.".into(),
                ],
                request: Request::Replicate {
                    from: run.clone(),
                    out,
                },
                drawn: run,
            });
        }
        (MenuAction::Export, Some(run)) => {
            let name = run.0.rsplit('/').next().unwrap_or(&run.0).to_owned();
            let out = format!("exports/{name}.tar.zst");
            state.mode = Mode::Confirm(Confirm {
                title: format!("Export run {}?", run.0),
                lines: vec![
                    format!("Its products, views, state and record are written to {out}."),
                    "y writes it, n or Esc does nothing.".into(),
                ],
                request: Request::Export {
                    run: run.clone(),
                    out,
                },
                drawn: run,
            });
        }
        (
            MenuAction::Approve
            | MenuAction::Reject
            | MenuAction::Note
            | MenuAction::ApproveTask
            | MenuAction::RejectTask,
            Some(run),
        ) => review(state, model, action, run, effects),
        (MenuAction::Play, Some(run)) => {
            if let Some(trial) = crate::project::selected_trial(state, model) {
                effects.push(Effect::Play {
                    run,
                    stage: trial.key.stage.clone(),
                    task: trial.key.task.clone(),
                });
            }
        }
        _ => {}
    }
}

/// What a review action on the selection is about.
fn target(state: &State, model: &Model, task: bool) -> Option<String> {
    match (state.focus, state.pane(state.focus).selected?) {
        (Pane::Trials, RowId::Trial(key)) if task => Some(format!("task:{}", key.task)),
        (Pane::Trials, RowId::Trial(key)) => Some(format!("trial:{}:{}", key.stage, key.label())),
        (Pane::Records, RowId::Record(line)) => {
            let at = crate::project::datasets::records_at(state, model)?;
            Some(format!(
                "record:{}:{}:{line}",
                at.dataset,
                at.split.as_str()
            ))
        }
        _ => None,
    }
}

fn review(
    state: &mut State,
    model: &Model,
    action: MenuAction,
    run: RunId,
    effects: &mut Vec<Effect>,
) {
    let task = matches!(action, MenuAction::ApproveTask | MenuAction::RejectTask);
    let Some(target) = target(state, model, task) else {
        return;
    };
    // A rejected trial is excluded from later datasets by its trace.
    if let (MenuAction::Reject, Pane::Trials, Some(RowId::Trial(trial))) =
        (action, state.focus, state.pane(state.focus).selected)
    {
        effects.push(Effect::Control(Request::Exclude {
            trial: Box::new(trial),
            reason: String::new(),
        }));
        return;
    }
    let decision = match action {
        MenuAction::Approve | MenuAction::ApproveTask => Decision::Approved,
        MenuAction::Reject | MenuAction::RejectTask => Decision::Rejected,
        _ => {
            state.mode = Mode::Note(Note {
                run,
                target,
                text: String::new(),
            });
            return;
        }
    };
    effects.push(Effect::Control(Request::Review {
        run,
        target,
        decision,
        note: String::new(),
    }));
}

/// The yes of a confirmation: done only when the run in focus is still the
/// one the dialog was opened on and the project still lists it.
pub(super) fn confirm(
    state: &mut State,
    model: &Model,
    confirm: Confirm,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    normal(state);
    let listed = model
        .runs
        .value()
        .is_some_and(|runs| runs.iter().any(|r| r.id == confirm.drawn));
    if state.location.run.as_ref() != Some(&confirm.drawn) || !listed {
        state.notify(
            format!(
                "the selection changed since the dialog named {}; nothing was done",
                confirm.drawn.0
            ),
            true,
            now + NOTICE_FOR,
        );
        return;
    }
    effects.push(Effect::Control(confirm.request));
}

/// What came of a request.
pub(super) fn outcome(
    state: &mut State,
    model: &Model,
    outcome: Outcome,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match outcome {
        Outcome::Recipes(_) | Outcome::Described { .. } | Outcome::Checked { .. } => {
            super::form::outcome(state, model, outcome, effects);
        }
        Outcome::DocumentOpened { .. }
        | Outcome::DocumentChecked { .. }
        | Outcome::DocumentSaved { .. } => super::document::outcome(state, outcome, now, effects),
        Outcome::Started { run, notice } => {
            if matches!(state.mode, Mode::Form(_) | Mode::Document(_)) {
                normal(state);
            }
            state.awaiting = Some(run.clone());
            let to = crate::nav::Location {
                view: View::Runs,
                run: Some(run),
                stage: None,
                trial: None,
                training: None,
            };
            commands::navigate(state, to);
            state.focus = Pane::Runs;
            state.notify(notice, false, now + NOTICE_FOR);
        }
        Outcome::Ask {
            title,
            lines,
            request,
        } => match state.location.run.clone() {
            Some(drawn) => {
                state.mode = Mode::Confirm(Confirm {
                    title,
                    lines,
                    request,
                    drawn,
                });
            }
            None => state.notify(
                format!("{title}: choose the run again, nothing was done"),
                true,
                now + NOTICE_FOR,
            ),
        },
        Outcome::Trial {
            run,
            stage,
            task,
            slot,
            notice,
        } => {
            normal(state);
            commands::show_trial_of(state, run, stage, &task, slot.as_deref());
            state.notify(notice, false, now + NOTICE_FOR);
        }
        Outcome::Refined {
            trial,
            notice,
            undo,
            committed,
        } => {
            if committed {
                state.undo.retain(|u| u.trial != trial);
                state.marked_messages.clear();
            }
            state.undo.extend(undo);
            state.notify(notice, false, now + NOTICE_FOR);
        }
        Outcome::Done(notice) => state.notify(notice, false, now + NOTICE_FOR),
        Outcome::Report {
            title,
            lines,
            failed,
        } => {
            state.mode = Mode::Report(Report {
                title,
                lines,
                failed,
                scroll: 0,
            });
        }
        Outcome::Failed { what, error } => {
            state.notify(format!("{what}: {error}"), true, now + NOTICE_FOR);
        }
    }
}

/// Selects the run just started once the run list holds it.
pub(super) fn select_awaited(state: &mut State, model: &Model) {
    let Some(run) = state.awaiting.clone() else {
        return;
    };
    let listed = model
        .runs
        .value()
        .is_some_and(|runs| runs.iter().any(|r| r.id == run));
    if listed {
        state.awaiting = None;
        state.location.run = Some(run.clone());
        state.pane_mut(Pane::Runs).selected = Some(RowId::Run(run));
    }
}
