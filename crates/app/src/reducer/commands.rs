// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! What each command does, whichever key, click or typed line invoked it.

use std::time::Instant;

use super::{control, focusable, menu, page, NOTICE_FOR};
use crate::bindings::Cmd;
use crate::control::Request;
use crate::document::DocumentKind;
use crate::form::Purpose;
use crate::ids::{Pane, RowId, View};
use crate::model::{Evidence, Model, ModelKind, RecordSplit, RunId};
use crate::nav::Location;
use crate::project;
use crate::state::{Mode, Sort, State, Subject};
use crate::value::Slot;
use crate::Effect;

pub(super) fn run(
    state: &mut State,
    model: &Model,
    cmd: Cmd,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let focus = state.focus;
    match cmd {
        Cmd::View(view) => {
            let to = Location {
                view,
                ..state.location.clone()
            };
            navigate(state, to);
            // The overview opens on its runs, or on what can be done next in
            // a project that has none.
            if view == View::Overview && !has_runs(model) {
                state.focus = Pane::Next;
            }
        }
        Cmd::Down => step(state, model, focus, 1),
        Cmd::Up => step(state, model, focus, -1),
        Cmd::Top => step(state, model, focus, isize::MIN / 2),
        Cmd::Bottom => step(state, model, focus, isize::MAX / 2),
        Cmd::HalfPageDown => scroll(state, model, focus, (page(state, focus) / 2).max(1) as i32),
        Cmd::HalfPageUp => scroll(
            state,
            model,
            focus,
            -((page(state, focus) / 2).max(1) as i32),
        ),
        Cmd::PageDown => scroll(state, model, focus, page(state, focus) as i32),
        Cmd::PageUp => scroll(state, model, focus, -(page(state, focus) as i32)),
        Cmd::FocusNext | Cmd::FocusPrev => {
            let panes = state.view().panes();
            if let Some(at) = panes.iter().position(|p| *p == focus) {
                let by = if cmd == Cmd::FocusNext {
                    1
                } else {
                    panes.len() - 1
                };
                state.focus = panes[(at + by) % panes.len()];
            }
        }
        Cmd::Open => open(state, model, now, effects),
        Cmd::ToggleFold => toggle_fold(state, model, now),
        Cmd::UnfoldAll => fold_all(state, model, true),
        Cmd::FoldAll => fold_all(state, model, false),
        Cmd::CycleAxis => {
            state.axis = state.axis.next();
            state.notify(
                format!("training curves by {}", state.axis.name()),
                false,
                now + NOTICE_FOR,
            );
        }
        Cmd::NextPage | Cmd::PrevPage if focus == Pane::Trajectories => {
            super::trajectories::page(state, model, cmd == Cmd::NextPage, now);
        }
        Cmd::NextPage | Cmd::PrevPage => page_records(state, model, cmd == Cmd::NextPage, now),
        Cmd::CycleSplit => {
            state.record_split = match state.record_split {
                RecordSplit::Train => RecordSplit::Validation,
                RecordSplit::Validation => RecordSplit::Train,
            };
            state.notify(
                format!("{} records", state.record_split.as_str()),
                false,
                now + NOTICE_FOR,
            );
        }
        Cmd::CycleRaw => {
            state.raw = state.raw.next();
            state.notify(
                format!("conversation as {}", state.raw.name()),
                false,
                now + NOTICE_FOR,
            );
        }
        Cmd::Back => {
            let current = state.location.clone();
            match state.history.back(current) {
                Some(to) => arrive(state, to),
                None => state.notify("nothing to go back to", false, now + NOTICE_FOR),
            }
        }
        Cmd::Forward => {
            let current = state.location.clone();
            match state.history.forward(current) {
                Some(to) => arrive(state, to),
                None => state.notify("nothing to go forward to", false, now + NOTICE_FOR),
            }
        }
        Cmd::Menu => menu::open(state, model, now),
        Cmd::NewRun => control::open_form(state, model, Purpose::New, now, effects),
        Cmd::NewTask => super::tasks::new_task(state, now, effects),
        Cmd::Validate => super::tasks::validate(state, model, now, effects),
        Cmd::RunTasks => super::tasks::run_tasks(state, model, now, effects),
        Cmd::ImportTasks => super::tasks::import_tasks(state, now, effects),
        Cmd::Attach => super::attempts::attach(state, model, now, effects),
        Cmd::Steer => super::attempts::open_steer(state, model, now),
        Cmd::Accept => super::curation::accept(state, model, now, effects),
        Cmd::AcceptRoutine => super::curation::accept_routine(state, model, now, effects),
        Cmd::CurationBatch => super::curation::batch(state, model, now, effects),
        Cmd::ProjectConfig => super::document::open(state, DocumentKind::ProjectConfig, effects),
        Cmd::Mark => match (state.focus, state.pane(state.focus).selected) {
            (Pane::Runs, Some(RowId::Run(run))) => toggle(&mut state.marked, run),
            (Pane::Trials | Pane::Trajectories, Some(RowId::Trial(trial))) => {
                toggle(&mut state.marked_trials, trial);
            }
            (Pane::Tasks, Some(task @ RowId::Task(..))) => toggle(&mut state.marked_tasks, task),
            (Pane::Conversation, Some(RowId::Step(_))) => super::refine::mark(state, model, now),
            _ => {}
        },
        Cmd::Refine(cmd) => super::refine::run(state, model, cmd, now, effects),
        Cmd::Compare => {
            if state.marked.len() < 2 {
                state.notify(
                    "mark two runs or more with c to compare them",
                    false,
                    now + NOTICE_FOR,
                );
            } else {
                effects.push(Effect::Control(Request::Compare {
                    runs: state.marked.iter().cloned().collect(),
                }));
            }
        }
        Cmd::Search => {
            state.mode = Mode::Search {
                text: String::new(),
            }
        }
        Cmd::NextMatch | Cmd::PrevMatch => match state.search.clone() {
            Some(text) => find(state, model, &text, cmd == Cmd::NextMatch, true, now),
            None => state.notify("no search yet: / searches", false, now + NOTICE_FOR),
        },
        Cmd::Filter => {
            if project::fields(focus).is_empty() {
                state.notify(
                    "this pane has nothing to filter by",
                    false,
                    now + NOTICE_FOR,
                );
            } else {
                let before = state.pane(focus).filter;
                state.mode = Mode::Filter {
                    text: before.clone().unwrap_or_default(),
                    error: None,
                    before,
                };
            }
        }
        Cmd::ClearFilter => state.pane_mut(focus).filter = None,
        Cmd::SortNext => {
            let columns = project::columns(focus);
            match columns.len() {
                0 => state.notify("this pane is not sorted", false, now + NOTICE_FOR),
                n => {
                    let at = state
                        .pane(focus)
                        .sort
                        .and_then(|s| columns.iter().position(|c| c.id == s.column))
                        .map_or(0, |i| (i + 1) % n);
                    state.pane_mut(focus).sort = Some(Sort {
                        column: columns[at].id,
                        descending: false,
                    });
                }
            }
        }
        Cmd::SortReverse => {
            let first = project::columns(focus).first().map(|c| c.id);
            let ps = state.pane_mut(focus);
            ps.sort = match (ps.sort, first) {
                (Some(s), _) => Some(Sort {
                    descending: !s.descending,
                    ..s
                }),
                (None, Some(column)) => Some(Sort {
                    column,
                    descending: true,
                }),
                (None, None) => None,
            };
        }
        Cmd::CommandLine => {
            state.mode = Mode::Command {
                text: String::new(),
            }
        }
        Cmd::Help => state.mode = Mode::Help { scroll: 0 },
        // A key sequence begun is dropped first; with none, Esc goes back as
        // `Ctrl+o` does (an overlay or a prompt closes in its own mode).
        Cmd::Cancel if !state.pending.is_empty() => {
            state.pending.clear();
            state.notice = None;
        }
        Cmd::Cancel => {
            state.notice = None;
            run(state, model, Cmd::Back, now, effects);
        }
        Cmd::Quit | Cmd::ForceQuit => effects.push(Effect::Quit),
        Cmd::Suspend => effects.push(Effect::Suspend),
    }
}

/// Sorts the focused pane by `column`: in the order given, or the same
/// column again reversed.
pub(super) fn sort_by(state: &mut State, column: &str, descending: Option<bool>, now: Instant) {
    let focus = state.focus;
    let Some(found) = project::columns(focus).iter().find(|c| c.id == column) else {
        let names: Vec<&str> = project::columns(focus).iter().map(|c| c.id).collect();
        let what = if names.is_empty() {
            "this pane is not sorted".to_owned()
        } else {
            format!("no column `{column}` here ({})", names.join(", "))
        };
        state.notify(what, true, now + NOTICE_FOR);
        return;
    };
    let ps = state.pane_mut(focus);
    let descending = descending.unwrap_or_else(|| {
        ps.sort
            .is_some_and(|s| s.column == found.id && !s.descending)
    });
    ps.sort = Some(Sort {
        column: found.id,
        descending,
    });
}

/// Leaves the location on screen for `to`, remembering it for back.
pub(super) fn navigate(state: &mut State, to: Location) {
    if to != state.location {
        let from = state.location.clone();
        state.history.leave(from);
        arrive(state, to);
    }
}

/// Whether the project lists a run.
pub(super) fn has_runs(model: &Model) -> bool {
    model.runs.value().is_some_and(|runs| !runs.is_empty())
}

/// Shows `to`, the focus on its first pane unless it is one of its own.
fn arrive(state: &mut State, to: Location) {
    state.location = to;
    if !focusable(state, state.focus) {
        state.focus = state.view().panes()[0];
    }
}

/// Moves the selection of `pane` by `by` rows (or steps).
fn step(state: &mut State, model: &Model, pane: Pane, by: isize) {
    let rows = project::row_ids(state, model, pane);
    if rows.is_empty() {
        return;
    }
    let ps = state.pane_mut(pane);
    let at = (ps.index as isize)
        .saturating_add(by)
        .clamp(0, rows.len() as isize - 1) as usize;
    ps.index = at;
    ps.selected = Some(rows[at].clone());
}

/// Scrolls `pane` by `lines`, dragging the selection along to stay on
/// screen.
pub(super) fn scroll(state: &mut State, model: &Model, pane: Pane, lines: i32) {
    let page = page(state, pane);
    if pane == Pane::Conversation {
        let drawn = project::conversation_view(state, model);
        let ps = state.pane_mut(pane);
        let max = drawn.len().saturating_sub(page);
        ps.offset = (ps.offset as i64 + i64::from(lines)).clamp(0, max as i64) as usize;
        let visible = |line: usize| line >= ps.offset && line < ps.offset + page;
        let shown = match &ps.selected {
            Some(RowId::Step(s)) => drawn
                .iter()
                .enumerate()
                .any(|(i, l)| l.step == *s && visible(i)),
            _ => false,
        };
        if !shown {
            if let Some(top) = drawn[ps.offset.min(drawn.len().saturating_sub(1))..]
                .iter()
                .find(|l| l.step != usize::MAX)
            {
                ps.selected = Some(RowId::Step(top.step));
            }
        }
        return;
    }
    let rows = project::row_ids(state, model, pane);
    if rows.is_empty() {
        return;
    }
    let ps = state.pane_mut(pane);
    let max = rows.len().saturating_sub(page);
    ps.offset = (ps.offset as i64 + i64::from(lines)).clamp(0, max as i64) as usize;
    ps.index = ps
        .index
        .clamp(ps.offset, (ps.offset + page - 1).min(rows.len() - 1));
    ps.selected = Some(rows[ps.index].clone());
}

/// Inspects the selection of the focused pane.
fn open(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let focus = state.focus;
    let selected = state.pane(focus).selected;
    match (focus, selected) {
        (Pane::Runs, Some(RowId::Run(_))) => state.focus = Pane::Stages,
        (Pane::Stages, Some(RowId::Stage(key) | RowId::Slots(key, _))) => {
            open_stage(state, model, &key, now);
        }
        (Pane::Trials, Some(RowId::Trial(key))) => {
            let traced = project::selected_trial(state, model).is_none_or(|t| t.has_trace);
            if traced {
                let to = Location {
                    view: View::Conversation,
                    trial: Some(key),
                    ..state.location.clone()
                };
                navigate(state, to);
            } else {
                state.notify("this trial recorded no trajectory", false, now + NOTICE_FOR);
            }
        }
        (Pane::Conversation, Some(_)) => toggle_fold(state, model, now),
        (Pane::Next, Some(RowId::Next(_))) => super::next::open(state, model, now, effects),
        (Pane::Capabilities | Pane::Evidence, _) => super::capabilities::open(state, model, now),
        (Pane::Attempts, Some(RowId::Attempt(..))) => state.focus = Pane::Live,
        (Pane::Trajectories, Some(RowId::Trial(_))) => {
            super::trajectories::open(state, model, now);
        }
        (Pane::Policies | Pane::Queue | Pane::Curated, _) => {
            super::curation::open(state, model, now, effects);
        }
        (Pane::Tasks | Pane::TaskAttempts | Pane::Proposals, _) => {
            super::tasks::open(state, model, now, effects);
        }
        (Pane::Verdicts, Some(RowId::Run(run))) => show_run(state, run),
        (Pane::Findings, Some(RowId::Finding(run, rule, stage))) => {
            let evidence = project::overview(model).and_then(|o| {
                o.findings
                    .iter()
                    .find(|f| f.run == run && f.rule == rule && f.evidence.stage() == stage)
                    .map(|f| f.evidence.clone())
            });
            match evidence {
                Some(evidence) => follow(state, run, &evidence),
                None => state.notify("the finding is gone", false, now + NOTICE_FOR),
            }
        }
        (Pane::Evaluations, Some(RowId::Evaluation(stage))) => {
            let arms = project::observation(state, model)
                .and_then(|o| o.evaluations.iter().find(|e| e.stage == stage))
                .map(|e| e.arms.clone())
                .unwrap_or_default();
            // The candidate's arm first: its trials are what was decided on.
            let arm = arms
                .iter()
                .find(|a| a.ends_with("candidate"))
                .or_else(|| arms.first());
            match arm {
                Some(arm) => show_trials(state, arm.clone()),
                None => state.notify(
                    format!("{stage} names no arm whose trials could be read"),
                    false,
                    now + NOTICE_FOR,
                ),
            }
        }
        (Pane::Datasets, Some(RowId::Dataset(_))) => state.focus = Pane::Waterfall,
        (Pane::Waterfall, Some(RowId::Exclusion(reason))) => {
            let ps = state.pane_mut(Pane::Waterfall);
            if !ps.expanded.remove(&reason) {
                ps.expanded.insert(reason);
            }
        }
        (Pane::Waterfall, Some(RowId::Excluded(id))) => {
            let trial = project::datasets::selected(state, model).and_then(|d| {
                d.excluded
                    .iter()
                    .find(|t| format!("{}/{}", t.pass, t.slot) == id)
                    .cloned()
            });
            if let Some(trial) = trial {
                show_task_trials(
                    state,
                    trial.pass,
                    &trial.task,
                    trial.slot.rsplit('/').next(),
                );
            }
        }
        (Pane::Records, Some(RowId::Record(line))) => {
            let record = project::datasets::page(state, model)
                .and_then(Slot::value)
                .and_then(|p| p.records.iter().find(|r| r.line == line))
                .cloned();
            match record.and_then(|r| Some((r.pass?, r.task?, r.slot, r.attempt))) {
                Some((pass, task, slot, attempt)) => {
                    let index = slot.as_deref().and_then(|s| s.rsplit('/').next());
                    show_task_trials(state, pass, &task, index);
                    // The attempt whose trace the record was made from.
                    if let (Some(attempt), Some(filter)) =
                        (attempt, state.pane_mut(Pane::Trials).filter.as_mut())
                    {
                        filter.push_str(&format!(" attempt={attempt}"));
                    }
                }
                None => state.notify(
                    "the dataset recorded no trial for this record",
                    false,
                    now + NOTICE_FOR,
                ),
            }
        }
        (Pane::Models, Some(RowId::Model(stage))) => {
            let row = project::observation(state, model)
                .and_then(|o| o.models.iter().find(|m| m.stage == stage))
                .cloned();
            match row.map(|m| (m.kind, m.trained)) {
                Some((ModelKind::Candidate, _)) => open_training(state, &stage),
                // The dataset the release names, by the stage whose product
                // the run's dataset still is.
                Some((_, Some(Ok(trained)))) => show_dataset(state, trained.dataset),
                Some((_, Some(Err(why)))) => state.notify(why, false, now + NOTICE_FOR),
                _ => state.notify(
                    "a release's lineage is shown below it",
                    false,
                    now + NOTICE_FOR,
                ),
            }
        }
        _ => {}
    }
}

/// Shows the runs view with `run` selected.
pub(super) fn show_run(state: &mut State, run: RunId) {
    state
        .panes
        .entry((Pane::Runs, Subject::Project))
        .or_default()
        .selected = Some(RowId::Run(run.clone()));
    let to = Location {
        view: View::Runs,
        run: Some(run),
        stage: None,
        trial: None,
        training: None,
    };
    navigate(state, to);
}

/// Shows the datasets of the run in focus with the dataset stage `dataset`
/// selected and its records in focus.
fn show_dataset(state: &mut State, dataset: String) {
    let Some(run) = state.location.run.clone() else {
        return;
    };
    state
        .panes
        .entry((Pane::Datasets, Subject::Run(run.clone())))
        .or_default()
        .selected = Some(RowId::Dataset(dataset));
    state.record_split = RecordSplit::Train;
    let to = Location {
        view: View::Datasets,
        run: Some(run),
        stage: None,
        trial: None,
        training: None,
    };
    navigate(state, to);
    state.focus = Pane::Records;
}

/// Shows the trials of the stage `stage` of the run in focus.
fn show_trials(state: &mut State, stage: String) {
    let to = Location {
        view: View::Trials,
        stage: Some(stage),
        trial: None,
        ..state.location.clone()
    };
    navigate(state, to);
}

/// Shows the trials of `pass` filtered to `task` (and the slot `index` when
/// it is a number), where a record or an exclusion came from.
/// Shows the trials of `task` (its slot `index` when known) in the attempt
/// stage `stage` of the run `run`.
pub(super) fn show_trial_of(
    state: &mut State,
    run: RunId,
    stage: String,
    task: &str,
    index: Option<&str>,
) {
    let to = crate::nav::Location {
        view: View::Runs,
        run: Some(run),
        stage: None,
        trial: None,
        training: None,
    };
    navigate(state, to);
    show_task_trials(state, stage, task, index);
}

fn show_task_trials(state: &mut State, pass: String, task: &str, index: Option<&str>) {
    show_trials(state, pass);
    let mut filter = format!("task={task}");
    if let Some(slot) = index.filter(|i| i.parse::<u32>().is_ok()) {
        filter.push_str(&format!(" slot={slot}"));
    }
    state.pane_mut(Pane::Trials).filter = Some(filter);
    state.focus = Pane::Trials;
}

/// Moves the records pane a page on or back.
fn page_records(state: &mut State, model: &Model, forward: bool, now: Instant) {
    let Some(at) = project::datasets::records_at(state, model) else {
        state.notify("no dataset is selected", false, now + NOTICE_FOR);
        return;
    };
    let total = project::datasets::page(state, model)
        .and_then(Slot::value)
        .map(|p| p.total);
    let size = crate::read::RECORD_PAGE;
    let offset = if forward {
        match total {
            Some(total) if at.offset + size < total => at.offset + size,
            _ => {
                state.notify("the last page of records", false, now + NOTICE_FOR);
                return;
            }
        }
    } else {
        at.offset.saturating_sub(size)
    };
    state.record_offsets.insert((at.run, at.dataset), offset);
}

/// Shows where the evidence of a finding of `run` is.
pub(super) fn follow(state: &mut State, run: RunId, evidence: &Evidence) {
    let at = Location {
        run: Some(run.clone()),
        stage: None,
        trial: None,
        training: None,
        ..state.location.clone()
    };
    let (view, row) = match evidence {
        Evidence::Attempts(stage) => {
            let to = Location {
                view: View::Trials,
                stage: Some(stage.clone()),
                ..at
            };
            navigate(state, to);
            return;
        }
        Evidence::Training(stage) => {
            let to = Location {
                view: View::Training,
                training: Some(stage.clone()),
                ..at
            };
            navigate(state, to);
            return;
        }
        Evidence::Evaluation(stage) => (View::Evaluations, RowId::Evaluation(stage.clone())),
        Evidence::Release(stage) => (View::Models, RowId::Model(stage.clone())),
    };
    let pane = if view == View::Evaluations {
        Pane::Evaluations
    } else {
        Pane::Models
    };
    state
        .panes
        .entry((pane, Subject::Run(run)))
        .or_default()
        .selected = Some(row);
    navigate(state, Location { view, ..at });
}

/// Shows the trials of stage `key`, the curves of a training stage, or says
/// why it has neither.
pub(super) fn open_stage(state: &mut State, model: &Model, key: &str, now: Instant) {
    let Some(run) = state.location.run.clone() else {
        return;
    };
    let stage = model
        .stages_of(&run)
        .and_then(Slot::value)
        .and_then(|stages| stages.iter().find(|s| s.key == key));
    match stage {
        Some(stage) if stage.trains() => open_training(state, key),
        Some(stage) if stage.has_trials => {
            let to = Location {
                view: View::Trials,
                stage: Some(key.to_owned()),
                trial: None,
                ..state.location.clone()
            };
            navigate(state, to);
        }
        _ => state.notify(
            format!("stage {key} holds no trials and trains nothing"),
            false,
            now + NOTICE_FOR,
        ),
    }
}

/// Shows the curves of the training stage `key` of the run in focus.
pub(super) fn open_training(state: &mut State, key: &str) {
    let to = Location {
        view: View::Training,
        training: Some(key.to_owned()),
        ..state.location.clone()
    };
    navigate(state, to);
}

/// Folds or unfolds the selection: a stage's slots, a step's tool calls.
pub(super) fn toggle_fold(state: &mut State, model: &Model, now: Instant) {
    let focus = state.focus;
    match (focus, state.pane(focus).selected) {
        (Pane::Stages, Some(RowId::Stage(key) | RowId::Slots(key, _))) => {
            let ps = state.pane_mut(focus);
            if !ps.expanded.remove(&key) {
                ps.expanded.insert(key);
            }
        }
        (Pane::Conversation, Some(RowId::Step(step))) => {
            let calls = calls_of(state, model, step);
            if calls == 0 {
                state.notify("this step made no tool call", false, now + NOTICE_FOR);
                return;
            }
            let ps = state.pane_mut(focus);
            let open = (0..calls).any(|c| ps.unfolded.contains(&(step, c)));
            for c in 0..calls {
                if open {
                    ps.unfolded.remove(&(step, c));
                } else {
                    ps.unfolded.insert((step, c));
                }
            }
        }
        _ => {}
    }
}

/// Folds or unfolds one tool call.
pub(super) fn toggle_call(state: &mut State, step: usize, call: usize) {
    let ps = state.pane_mut(Pane::Conversation);
    ps.selected = Some(RowId::Step(step));
    if !ps.unfolded.remove(&(step, call)) {
        ps.unfolded.insert((step, call));
    }
}

fn calls_of(state: &State, model: &Model, step: usize) -> usize {
    state
        .location
        .trial
        .as_ref()
        .and_then(|key| model.conversations.get(key))
        .and_then(|c| c.steps.get(step))
        .map_or(0, |s| s.calls.len())
}

fn fold_all(state: &mut State, model: &Model, open: bool) {
    let focus = state.focus;
    match focus {
        Pane::Stages => {
            let keys: Vec<String> = state
                .location
                .run
                .as_ref()
                .and_then(|run| model.stages_of(run))
                .and_then(Slot::value)
                .map(|stages| stages.iter().map(|s| s.key.clone()).collect())
                .unwrap_or_default();
            state.pane_mut(focus).expanded = if open {
                keys.into_iter().collect()
            } else {
                Default::default()
            };
        }
        Pane::Conversation => {
            let calls: Vec<(usize, usize)> = state
                .location
                .trial
                .as_ref()
                .and_then(|key| model.conversations.get(key))
                .map(|c| {
                    c.steps
                        .iter()
                        .flat_map(|s| (0..s.calls.len()).map(move |i| (s.index, i)))
                        .collect()
                })
                .unwrap_or_default();
            state.pane_mut(focus).unfolded = if open {
                calls.into_iter().collect()
            } else {
                Default::default()
            };
        }
        _ => {}
    }
}

/// Selects the next (or previous) row of the focused pane whose text holds
/// `text`, from the selection (`skip`: from the row after it).
pub(super) fn find(
    state: &mut State,
    model: &Model,
    text: &str,
    forward: bool,
    skip: bool,
    now: Instant,
) {
    if text.is_empty() {
        return;
    }
    let focus = state.focus;
    let rows = project::row_ids(state, model, focus);
    if rows.is_empty() {
        return;
    }
    let needle = text.to_lowercase();
    let start = state.pane(focus).index;
    let n = rows.len();
    let found = (0..n)
        .map(|i| {
            let i = i + usize::from(skip);
            if forward {
                (start + i) % n
            } else {
                (start + n * 2 - i) % n
            }
        })
        .find(|&i| {
            project::row_text(model, state, &rows[i])
                .to_lowercase()
                .contains(&needle)
        });
    match found {
        Some(i) => {
            let ps = state.pane_mut(focus);
            ps.index = i;
            ps.selected = Some(rows[i].clone());
        }
        None => state.notify(format!("no match for `{text}`"), false, now + NOTICE_FOR),
    }
}

/// Puts `item` in `set`, or takes it out when it was there.
fn toggle<T: Ord>(set: &mut std::collections::BTreeSet<T>, item: T) {
    if !set.remove(&item) {
        set.insert(item);
    }
}
