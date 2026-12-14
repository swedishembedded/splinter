// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches where the tasks a
// model learns from are first-class objects beside the runs that used them,
// for its clients. If your team needs expertise in authoring agent tasks,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Tasks view's commands: a task opens its attempts across runs, an
//! attempt its conversation; a task's menu, with why each action that
//! cannot be taken cannot; playing a task where a run's interactive stage
//! holds it.

use std::time::Instant;

use splinter_sdk::authoring::DEFAULT_COLLECTION;

use super::{commands, control, NOTICE_FOR};
use crate::control::Request;
use crate::document::DocumentKind;
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::{Model, ProposalStanding, TaskAttempt, Verdict};
use crate::nav::Location;
use crate::project::tasks;
use crate::state::State;
use crate::Effect;

/// Opens the selection of the Tasks view's focused pane; whether it was
/// one of the view's.
pub(super) fn open(
    state: &mut State,
    model: &Model,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> bool {
    match (state.focus, state.pane(state.focus).selected) {
        (Pane::Tasks, Some(RowId::Task(..))) => state.focus = Pane::TaskAttempts,
        (Pane::Proposals, Some(RowId::Proposal(_))) => decide(state, model, now, effects),
        (Pane::TaskAttempts, Some(RowId::Trial(key))) => {
            let traced = tasks::attempts(state, model)
                .iter()
                .find(|a| a.trial == key)
                .is_none_or(|a| a.has_trace);
            if traced {
                let to = Location {
                    view: View::Conversation,
                    run: Some(key.run.clone()),
                    stage: Some(key.stage.clone()),
                    trial: Some(key),
                    training: None,
                };
                commands::navigate(state, to);
            } else {
                state.notify(
                    "this attempt recorded no trajectory",
                    false,
                    now + NOTICE_FOR,
                );
            }
        }
        _ => return false,
    }
    true
}

/// The attempt of the selected task a session is played on: the last one
/// in an interactive stage whose run no controller runs; else why none is.
fn playable<'m>(state: &State, model: &'m Model) -> Result<&'m TaskAttempt, String> {
    let attempts = tasks::attempts(state, model);
    let interactive: Vec<&TaskAttempt> = attempts.iter().filter(|a| a.interactive).collect();
    let Some(last) = interactive.last() else {
        return Err(
            "no run's interactive stage holds it (`interactive: true` in the recipe)".into(),
        );
    };
    interactive
        .iter()
        .rev()
        .find(|a| control::verdict(model, &a.trial.run) != Some(Verdict::Running))
        .copied()
        .ok_or_else(|| {
            format!(
                "its controller is running {}: a session is played while no controller holds \
                 the run",
                last.trial.run.0
            )
        })
}

/// The menu of the selected task.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    let task = tasks::selected(state, model)?;
    let mut open = MenuItem {
        label: "Show its attempts across runs".into(),
        action: MenuAction::Open,
        disabled: None,
    };
    if tasks::attempts(state, model).is_empty() {
        open.disabled = Some("no run attempted it yet".into());
    }
    let play = playable(state, model);
    let command = match &play {
        Ok(a) => format!(
            "splinter play {} --stage {} --task {}",
            a.trial.run.0, a.trial.stage, task.id
        ),
        Err(_) => format!("splinter play RUN --stage STAGE --task {}", task.id),
    };
    let edit_why = task.manifest.is_none().then(|| {
        "it is a Harbor task folder: its files are changed where they are, not as one document"
            .to_owned()
    });
    let reference = format!("{}:{}", task.collection_file, task.id);
    Some(Menu {
        title: format!("task {}", task.id),
        items: vec![
            open,
            control::item(
                state,
                "Edit it as a new revision",
                MenuAction::EditTask,
                &format!(
                    "edit {}",
                    task.manifest.as_deref().unwrap_or(reference.as_str())
                ),
                edit_why,
            ),
            control::item(
                state,
                &match chosen(state, model).len() {
                    1 => "Validate it".to_owned(),
                    n => format!("Validate the {n} marked tasks"),
                },
                MenuAction::Validate,
                &format!("splinter tasks validate {reference}"),
                None,
            ),
            control::item(
                state,
                &match chosen(state, model).len() {
                    1 => "Run it".to_owned(),
                    n => format!("Run the {n} marked tasks"),
                },
                MenuAction::RunTasks,
                &format!("splinter tasks run {reference} --agent PROFILE --detach"),
                None,
            ),
            control::item(
                state,
                "New task",
                MenuAction::NewTask,
                "splinter tasks new ID --spec FILE",
                None,
            ),
            control::item(
                state,
                "Generate variants of it",
                MenuAction::Vary,
                &format!("splinter tasks vary {reference} --author REF"),
                None,
            ),
            control::item(
                state,
                "Import tasks",
                MenuAction::ImportTasks,
                "splinter tasks import DIR...",
                None,
            ),
            control::item(
                state,
                "Play it in Sven here",
                MenuAction::Play,
                &command,
                play.err(),
            ),
        ],
        selected: 0,
    })
}

/// The tasks an action takes: the marked ones, else the selected one, each
/// as `COLLECTION:ID`.
fn chosen(state: &State, model: &Model) -> Vec<String> {
    let reference = |t: &crate::model::TaskRow| format!("{}:{}", t.collection_file, t.id);
    let marked: Vec<String> = tasks::inventory(model)
        .map(|i| {
            i.tasks
                .iter()
                .filter(|t| state.marked_tasks.contains(&tasks::task_id(t)))
                .map(reference)
                .collect()
        })
        .unwrap_or_default();
    if marked.is_empty() {
        tasks::selected(state, model)
            .map(reference)
            .into_iter()
            .collect()
    } else {
        marked
    }
}

/// Validates the marked tasks, else the selected one.
pub(super) fn validate(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let tasks = chosen(state, model);
    if state.read_only {
        state.notify(
            "read-only session; `splinter tasks validate` validates tasks",
            false,
            now + NOTICE_FOR,
        );
    } else if tasks.is_empty() {
        state.notify(
            "choose a task in the Tasks view (t)",
            false,
            now + NOTICE_FOR,
        );
    } else {
        state.notify(
            format!(
                "validating {} task(s) on the execution worker; the result opens when it ends",
                tasks.len()
            ),
            false,
            now + NOTICE_FOR,
        );
        effects.push(Effect::Control(Request::Validate { tasks }));
    }
}

/// Opens the form the marked tasks, else the selected one, are run from.
pub(super) fn run_tasks(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let tasks = chosen(state, model);
    if state.read_only {
        state.notify(
            "read-only session; `splinter tasks run TASK... --agent PROFILE --detach` runs tasks",
            false,
            now + NOTICE_FOR,
        );
    } else if tasks.is_empty() {
        state.notify(
            "choose a task in the Tasks view (t)",
            false,
            now + NOTICE_FOR,
        );
    } else {
        super::document::open(state, DocumentKind::TaskRun { tasks }, effects);
    }
}

/// Opens the form tasks are imported from as proposals.
pub(super) fn import_tasks(state: &mut State, now: Instant, effects: &mut Vec<Effect>) {
    if state.read_only {
        state.notify(
            "read-only session; `splinter tasks import DIR...` proposes tasks",
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    super::document::open(state, DocumentKind::ImportTasks, effects);
}

/// Opens the form the selected task's variants are generated from.
pub(super) fn vary(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(task) = tasks::selected(state, model) else {
        state.notify(
            "choose a task in the Tasks view (t)",
            false,
            now + NOTICE_FOR,
        );
        return;
    };
    let task = format!("{}:{}", task.collection_file, task.id);
    if state.read_only {
        state.notify(
            format!("read-only session; `splinter tasks vary {task} --author REF` generates them"),
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    super::document::open(state, DocumentKind::TaskVariants { task }, effects);
}

/// Opens the selected proposal's form: the task as proposed, to inspect,
/// and the decision on it.
fn decide(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(proposal) = tasks::selected_proposal(state, model) else {
        return;
    };
    if state.read_only {
        let short: String = proposal.proposal.chars().take(12).collect();
        state.notify(
            format!("read-only session; `splinter tasks admit {short}` admits it"),
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    let kind = DocumentKind::Proposal {
        proposal: proposal.proposal.clone(),
        id: proposal.id.clone(),
    };
    super::document::open(state, kind, effects);
}

/// The menu of the selected proposal.
pub(super) fn proposal_menu(state: &State, model: &Model) -> Option<Menu> {
    let proposal = tasks::selected_proposal(state, model)?;
    let short: String = proposal.proposal.chars().take(12).collect();
    let decided = match &proposal.standing {
        ProposalStanding::Admitted(task) => Some(format!(
            "it is the task {task} already; change the task instead"
        )),
        _ => None,
    };
    Some(Menu {
        title: format!("proposed task {}", proposal.id),
        items: vec![
            control::item(
                state,
                "Inspect it, then admit or reject it",
                MenuAction::Open,
                &format!("splinter tasks admit {short} --as ID"),
                decided,
            ),
            control::item(
                state,
                "Import tasks",
                MenuAction::ImportTasks,
                "splinter tasks import DIR...",
                None,
            ),
        ],
        selected: 0,
    })
}

/// Shows the tasks just proposed, waiting under Proposed tasks.
pub(super) fn show_proposed(state: &mut State) {
    let to = Location {
        view: View::Tasks,
        ..state.location.clone()
    };
    commands::navigate(state, to);
    state.focus = Pane::Proposals;
}

/// Opens the form a new task is written from.
pub(super) fn new_task(state: &mut State, now: Instant, effects: &mut Vec<Effect>) {
    if state.read_only {
        state.notify(
            "read-only session; `splinter tasks new ID --spec FILE` writes a task",
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    super::document::open(state, DocumentKind::NewTask(String::new()), effects);
}

/// Opens the selected task's document, to write its new revision.
pub(super) fn edit_task(state: &mut State, model: &Model, effects: &mut Vec<Effect>) {
    let Some(task) = tasks::selected(state, model) else {
        return;
    };
    if let Some(manifest) = &task.manifest {
        let kind = DocumentKind::Task {
            collection: task.collection_file.clone(),
            id: task.id.clone(),
            manifest: manifest.clone(),
        };
        super::document::open(state, kind, effects);
    }
}

/// Shows the Tasks view with the task `reference` (`ID` of the default
/// collection, or `COLLECTION:ID`) just written, selected once the
/// inventory lists it.
pub(super) fn show_written(state: &mut State, reference: &str) {
    let (collection, id) = reference
        .trim()
        .split_once(':')
        .unwrap_or((DEFAULT_COLLECTION, reference.trim()));
    state.awaiting_task = Some((collection.to_owned(), id.to_owned()));
    let to = Location {
        view: View::Tasks,
        ..state.location.clone()
    };
    commands::navigate(state, to);
    state.focus = Pane::Tasks;
}

/// Selects the task just written once the inventory lists it.
pub(super) fn select_awaited(state: &mut State, model: &Model) {
    let Some((collection, id)) = &state.awaiting_task else {
        return;
    };
    let written = tasks::inventory(model).and_then(|i| {
        i.tasks.iter().find(|t| {
            &t.id == id && (&t.collection_file == collection || &t.collection == collection)
        })
    });
    if let Some(task) = written {
        state.pane_mut(Pane::Tasks).selected = Some(tasks::task_id(task));
        state.awaiting_task = None;
    }
}

/// Plays the selected task where a run's interactive stage holds it.
pub(super) fn play(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    match playable(state, model) {
        Ok(attempt) => effects.push(Effect::Play {
            run: attempt.trial.run.clone(),
            stage: attempt.trial.stage.clone(),
            task: attempt.trial.task.clone(),
        }),
        Err(why) => state.notify(why, false, now + NOTICE_FOR),
    }
}
