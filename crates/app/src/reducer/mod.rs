// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interactive tools whose behaviour is a pure
// function a test can replay, for its clients. If your team needs expertise
// in deterministic interface architecture, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The reducer: one event and the model in, the state changed and the
//! effects to perform out. It does no I/O and reads no clock (the time is
//! an argument), so a session replays exactly in a test.
//!
//! Before an input and after every event the state is settled against the
//! model: the run and stage in focus get their defaults, each pane's
//! selection is resolved by identity (or kept at its position when its row
//! went away) and kept on screen, and the reads the views on screen need
//! are asked for when they change.

mod attempts;
mod capabilities;
mod commands;
mod control;
mod counterfactual;
mod curation;
mod datasets;
mod document;
mod form;
mod keys;
mod menu;
mod mouse;
mod next;
mod refine;
mod releases;
mod tasks;
mod trajectories;

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use crate::geometry;
use crate::ids::{Pane, RowId, View};
use crate::model::RunId;
use crate::project;
use crate::project::conversation::{self, LineKind};
use crate::state::{Mode, State};
use crate::value::Slot;
use crate::{Effect, Event, Model, Subscription};

/// How long a status message stays.
pub const NOTICE_FOR: Duration = Duration::from_secs(5);

/// Takes in one event.
pub fn reduce(
    state: &mut State,
    model: &Model,
    event: Event,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match event {
        // An input acts on what is drawn: the model may have changed since
        // the data was last reduced, so the selection is settled first.
        Event::Key(key) => {
            settle(state, model);
            keys::key(state, model, key, now, effects);
            state.dirty = true;
        }
        Event::Mouse(action) => {
            settle(state, model);
            mouse::mouse(state, model, action, now, effects);
            state.dirty = true;
        }
        Event::Resize { width, height } => {
            state.size = (width, height);
            state.dirty = true;
        }
        Event::Data => state.dirty = true,
        Event::Controlled(outcome) => {
            control::outcome(state, model, outcome, now, effects);
            state.dirty = true;
        }
        Event::Tick => {
            if state.notice.as_ref().is_some_and(|n| n.until <= now) {
                state.notice = None;
                state.dirty = true;
            }
        }
    }
    settle(state, model);
    let wanted = subscriptions(state, model);
    if wanted != state.subscriptions {
        state.subscriptions = wanted.clone();
        effects.push(Effect::Subscribe(wanted));
    }
}

/// The reads the views on screen need.
#[must_use]
pub fn subscriptions(state: &State, model: &Model) -> BTreeSet<Subscription> {
    let loc = &state.location;
    let mut wanted = BTreeSet::from([Subscription::Runs]);
    match loc.view {
        View::Overview => {
            wanted.insert(Subscription::Overview);
            wanted.insert(Subscription::Inventory);
            wanted.insert(Subscription::Capabilities);
            wanted.insert(Subscription::Attempts);
        }
        View::Capabilities => {
            wanted.insert(Subscription::Capabilities);
        }
        // The selected proposal is shown beside its trajectory.
        View::Curation => {
            wanted.insert(Subscription::Curation);
            if let Some(entry) = crate::project::curation::selected_entry(state, model) {
                wanted.insert(Subscription::Conversation(entry.trial.clone()));
            }
        }
        // The selected running attempt is followed live while it is shown.
        View::Attempts => {
            wanted.insert(Subscription::Attempts);
            if let Some(key) = crate::project::attempts::followed(state, model) {
                wanted.insert(Subscription::Live(key));
            }
        }
        // A session that may act enables a run's actions by what the
        // project's status says of it.
        View::Runs if !state.read_only => {
            wanted.insert(Subscription::Overview);
        }
        View::Jobs => {
            wanted.insert(Subscription::Jobs);
        }
        View::Trajectories => {
            wanted.insert(Subscription::Trajectories(
                crate::project::trajectories::at(state),
            ));
        }
        // A task is played where a run's interactive stage holds it, while
        // no controller runs that run.
        View::Tasks => {
            wanted.insert(Subscription::Inventory);
            if !state.read_only {
                wanted.insert(Subscription::Overview);
            }
        }
        View::Evaluations | View::Models => {
            if let Some(run) = &loc.run {
                wanted.insert(Subscription::Observation(run.clone()));
            }
        }
        View::Datasets => {
            wanted.insert(Subscription::Snapshots);
            if let Some(run) = &loc.run {
                wanted.insert(Subscription::Datasets(run.clone()));
            }
        }
        _ => {}
    }
    if let Some(run) = &loc.run {
        if loc.view == View::Runs {
            wanted.insert(Subscription::Stages(run.clone()));
        }
        if loc.view == View::Events {
            wanted.insert(Subscription::Events(run.clone()));
        }
        if let (View::Trials | View::Conversation, Some(stage)) = (loc.view, &loc.stage) {
            wanted.insert(Subscription::Trials(run.clone(), stage.clone()));
            // A trial's actions are enabled by its stage: sealed or
            // interactive.
            wanted.insert(Subscription::Stages(run.clone()));
        }
        if loc.view == View::Training {
            // The stages name the training stage shown when none is chosen.
            wanted.insert(Subscription::Stages(run.clone()));
            if let Some(stage) = &loc.training {
                wanted.insert(Subscription::Training(run.clone(), stage.clone()));
            }
        }
    }
    if loc.view == View::Datasets {
        if let Some(at) = project::datasets::records_at(state, model) {
            wanted.insert(Subscription::Records(at));
        }
        if let Some(at) = project::datasets::snapshot_records_at(state, model) {
            wanted.insert(Subscription::SnapshotRecords(at));
        }
    }
    if let (View::Conversation, Some(trial)) = (loc.view, &loc.trial) {
        wanted.insert(Subscription::TrialRecords(trial.clone()));
        wanted.insert(Subscription::Refinement(trial.clone()));
        wanted.insert(Subscription::Conversation(trial.clone()));
        wanted.insert(Subscription::Trials(trial.run.clone(), trial.stage.clone()));
    }
    wanted
}

/// The run and stage in focus get their defaults, and each pane of the view
/// its selection.
fn settle(state: &mut State, model: &Model) {
    control::select_awaited(state, model);
    tasks::select_awaited(state, model);
    select_awaited_row(state, model);
    open_on_next_steps(state, model);
    default_run(state, model);
    default_stage(state, model);
    default_training(state, model);
    for &pane in state.view().panes() {
        resolve(state, model, pane);
    }
    // The run list drives the run in focus while it is on screen.
    if state.view() == View::Runs {
        if let Some(RowId::Run(id)) = state.pane(Pane::Runs).selected {
            focus_run(state, model, id);
        }
    }
}

/// Selects the row a view was opened on once its pane lists it.
fn select_awaited_row(state: &mut State, model: &Model) {
    let Some((pane, row)) = state.awaiting_row.clone() else {
        return;
    };
    if !state.view().panes().contains(&pane) {
        state.awaiting_row = None;
    } else if project::row_ids(state, model, pane).contains(&row) {
        state.pane_mut(pane).selected = Some(row);
        state.awaiting_row = None;
    }
}

/// A session that has gone nowhere yet, over a project found to hold no
/// run, shows the overview's next steps instead of an empty run list.
fn open_on_next_steps(state: &mut State, model: &Model) {
    let untouched =
        state.history.depth() == (0, 0) && state.location == crate::nav::Location::start();
    if untouched && model.runs.value().is_some_and(Vec::is_empty) {
        state.location.view = View::Overview;
        state.focus = Pane::Next;
    }
}

/// Makes `run` the run in focus; another run's stage and trial go.
fn focus_run(state: &mut State, model: &Model, run: RunId) {
    if state.location.run.as_ref() != Some(&run) {
        state.location.run = Some(run);
        state.location.stage = None;
        state.location.trial = None;
        state.location.training = None;
        default_stage(state, model);
        default_training(state, model);
        resolve(state, model, Pane::Stages);
    }
}

fn default_run(state: &mut State, model: &Model) {
    let Some(runs) = model.runs.value() else {
        return;
    };
    let known = |id: &RunId| runs.iter().any(|r| &r.id == id);
    if state.location.run.as_ref().is_none_or(|id| !known(id)) {
        state.location.run = project::runs(model, &state.pane(Pane::Runs))
            .first()
            .map(|r| r.id.clone())
            .or_else(|| runs.first().map(|r| r.id.clone()));
    }
}

fn default_stage(state: &mut State, model: &Model) {
    if state.location.stage.is_some() {
        return;
    }
    let Some(run) = &state.location.run else {
        return;
    };
    if let Some(stages) = model.stages_of(run).and_then(Slot::value) {
        state.location.stage = stages.iter().find(|s| s.has_trials).map(|s| s.key.clone());
    }
}

fn default_training(state: &mut State, model: &Model) {
    if state.location.training.is_some() {
        return;
    }
    let Some(run) = &state.location.run else {
        return;
    };
    if let Some(stages) = model.stages_of(run).and_then(Slot::value) {
        state.location.training = stages.iter().find(|s| s.trains()).map(|s| s.key.clone());
    }
}

/// How many rows (or lines) `pane` shows at once.
pub(crate) fn page(state: &State, pane: Pane) -> usize {
    geometry::pane_area(state.view(), pane, state.size, |id| state.split(id)).map_or(1, |area| {
        usize::from(geometry::rows_area(pane, area).height).max(1)
    })
}

/// The selection of `pane` found among its rows by identity, or kept at its
/// position when its row is gone; then kept on screen.
fn resolve(state: &mut State, model: &Model, pane: Pane) {
    let rows = project::row_ids(state, model, pane);
    let page = page(state, pane);
    let lines = (pane == Pane::Conversation).then(|| project::conversation_view(state, model));
    // The projected record opens on its summary, nothing selected, until a
    // key or a click selects a message.
    let unselected = pane == Pane::Conversation && state.projected;
    let ps = state.pane_mut(pane);
    if unselected && ps.selected.is_none() {
        return;
    }
    match ps
        .selected
        .as_ref()
        .and_then(|s| rows.iter().position(|r| r == s))
    {
        Some(at) => ps.index = at,
        None if rows.is_empty() => {
            ps.selected = None;
            ps.index = 0;
        }
        None => {
            ps.index = ps.index.min(rows.len() - 1);
            ps.selected = Some(rows[ps.index].clone());
        }
    }
    match lines {
        Some(lines) => {
            let max = lines.len().saturating_sub(page);
            ps.offset = ps.offset.min(max);
            if let Some(RowId::Step(step)) = &ps.selected {
                if let Some((_, start)) = conversation::step_starts(&lines)
                    .into_iter()
                    .find(|(s, _)| s == step)
                {
                    let end = lines.iter().rposition(|l| l.step == *step).unwrap_or(start);
                    // The lines above the first step (where a refinement
                    // stands) show with it when they fit.
                    let leading = lines[..start].iter().all(|l| l.kind == LineKind::Notice);
                    let start = if leading && start < page { 0 } else { start };
                    if start < ps.offset || start >= ps.offset + page {
                        // Show the step from its heading, unless the view was
                        // scrolled inside it.
                        if !(ps.offset > start && ps.offset <= end) {
                            ps.offset = start.min(max);
                        }
                    }
                }
            }
        }
        None => {
            if ps.index < ps.offset {
                ps.offset = ps.index;
            } else if ps.index >= ps.offset + page {
                ps.offset = ps.index + 1 - page;
            }
            ps.offset = ps.offset.min(rows.len().saturating_sub(page));
            ps.offset = ps.offset.min(ps.index);
        }
    }
}

/// Whether `pane` takes the focus in the view on screen.
fn focusable(state: &State, pane: Pane) -> bool {
    state.view().panes().contains(&pane)
}

/// The mode after Esc or a finished prompt.
fn normal(state: &mut State) {
    state.mode = Mode::Normal;
    state.pending.clear();
}
