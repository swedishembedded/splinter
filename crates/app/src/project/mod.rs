// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research views that stay fast and honest
// over thousands of trials, for its clients. If your team needs expertise in
// data-heavy terminal interfaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What each pane shows, from the state and the model: rows after filter
//! and sort, by stable identity, and the columns that fit a width. The
//! reducer navigates over the same rows the renderer draws.

pub mod attempts;
pub mod candidates;
pub mod capabilities;
pub mod cells;
pub mod conversation;
pub mod curation;
pub mod datasets;
pub mod next;
pub mod refinement;
pub mod tables;
pub mod tasks;
pub mod training;
pub mod trajectories;
pub mod views;

use std::cmp::Ordering;

use crate::filter::{self, Field, FieldKind, Filter, Filterable, Unit};
use crate::geometry;
use crate::ids::{ColumnId, Pane, RowId};
use crate::model::{
    standing_word, EventRow, Model, ReadSource, RunId, RunSummary, Stage, TrialRow,
};
use crate::state::{PaneState, Sort, State};
use crate::value::Slot;

/// A table column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Column {
    /// Its name (the filter's and `:sort`'s).
    pub id: ColumnId,
    /// Its header.
    pub title: &'static str,
    /// Its width (the least, for the flexible column).
    pub width: u16,
    /// Lower is kept longer as the terminal narrows; 0 is never dropped.
    pub priority: u8,
    /// Takes the width the others leave.
    pub flex: bool,
}

pub(crate) const fn col(id: ColumnId, title: &'static str, width: u16, priority: u8) -> Column {
    Column {
        id,
        title,
        width,
        priority,
        flex: false,
    }
}

pub(crate) const fn flex(id: ColumnId, title: &'static str, width: u16) -> Column {
    Column {
        id,
        title,
        width,
        priority: 0,
        flex: true,
    }
}

/// The run list's columns.
pub const RUN_COLUMNS: &[Column] = &[
    flex("run", "run", 10),
    col("recipe", "recipe", 14, 2),
    col("state", "state", 10, 0),
    col("stages", "stages", 7, 1),
    col("failed", "failed", 6, 3),
    col("from", "from", 8, 4),
];

/// The trials table's columns.
pub const TRIAL_COLUMNS: &[Column] = &[
    flex("task", "task", 12),
    col("slot", "slot", 6, 2),
    col("status", "status", 12, 0),
    col("passed", "pass", 4, 0),
    col("reward", "reward", 7, 1),
    col("review", "review", 8, 2),
    col("time", "time", 8, 2),
    col("tokens", "tokens", 7, 3),
    col("model", "model", 18, 4),
    col("started", "started", 20, 5),
];

/// The event trail's columns.
pub const EVENT_COLUMNS: &[Column] = &[
    col("time", "time (UTC)", 19, 1),
    col("kind", "kind", 16, 0),
    flex("subject", "subject", 12),
    col("detail", "detail", 30, 3),
];

/// The columns of `pane`'s table (none for a pane that is no table).
#[must_use]
pub fn columns(pane: Pane) -> &'static [Column] {
    match pane {
        Pane::Runs => RUN_COLUMNS,
        Pane::Trials => TRIAL_COLUMNS,
        Pane::Events => EVENT_COLUMNS,
        Pane::Series => training::SERIES_COLUMNS,
        other => views::columns(other).unwrap_or(&[]),
    }
}

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

const fn number(name: &'static str, unit: Unit) -> Field {
    Field {
        name,
        kind: FieldKind::Number(unit),
    }
}

const fn flag(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Flag,
    }
}

const RUN_FIELDS: &[Field] = &[
    text("run"),
    text("recipe"),
    text("state"),
    number("failed", Unit::Count),
    number("stages", Unit::Count),
    text("from"),
];

const TRIAL_FIELDS: &[Field] = &[
    text("task"),
    text("review"),
    text("status"),
    text("model"),
    text("agent"),
    flag("passed"),
    flag("trace"),
    number("reward", Unit::Plain),
    number("duration", Unit::Seconds),
    number("tokens", Unit::Count),
    number("slot", Unit::Plain),
    number("attempt", Unit::Plain),
];

const STAGE_FIELDS: &[Field] = &[
    text("key"),
    text("state"),
    text("origin"),
    text("operation"),
    flag("trials"),
];

const EVENT_FIELDS: &[Field] = &[text("kind"), text("subject"), text("detail")];

/// The fields `pane`'s rows can be filtered by.
#[must_use]
pub fn fields(pane: Pane) -> &'static [Field] {
    match pane {
        Pane::Runs => RUN_FIELDS,
        Pane::Trials | Pane::Preview => TRIAL_FIELDS,
        Pane::Stages => STAGE_FIELDS,
        Pane::Events => EVENT_FIELDS,
        Pane::Series | Pane::Plot => training::SERIES_FIELDS,
        other => views::fields(other).unwrap_or(&[]),
    }
}

/// The columns of `columns` that fit `width`, in display order, each with
/// the width it is drawn at (one cell separates them). Columns are kept by
/// priority; the flexible one takes what is left.
#[must_use]
pub fn fit(columns: &'static [Column], width: u16) -> Vec<(Column, u16)> {
    let mut order: Vec<usize> = (0..columns.len()).collect();
    order.sort_by_key(|&i| (columns[i].priority, i));
    let mut kept = vec![false; columns.len()];
    let mut used: u16 = 0;
    for i in order {
        let need = columns[i].width + u16::from(used > 0);
        if used + need <= width || columns[i].priority == 0 && used == 0 {
            kept[i] = true;
            used = used.saturating_add(need);
        }
    }
    let spare = width.saturating_sub(used);
    let mut out: Vec<(Column, u16)> = columns
        .iter()
        .zip(&kept)
        .filter(|(_, k)| **k)
        .map(|(c, _)| (*c, c.width))
        .collect();
    if let Some(slot) = out.iter_mut().find(|(c, _)| c.flex) {
        slot.1 += spare;
    }
    out
}

/// The filter `state` holds, parsed; a filter that no longer parses keeps
/// everything.
pub(crate) fn filter_of(pane: Pane, state: &PaneState) -> Option<Filter> {
    // The SDK applies the Trajectories view's filter to the whole project
    // before paging; its rows are already the ones it keeps.
    if pane == Pane::Trajectories {
        return None;
    }
    let text = state.filter.as_deref()?;
    filter::parse(text, fields(pane)).ok()
}

pub(crate) fn kept<'a, T: Filterable>(
    items: impl Iterator<Item = &'a T>,
    filter: Option<&Filter>,
) -> Vec<&'a T> {
    items
        .filter(|row| filter.is_none_or(|f| f.matches(*row)))
        .collect()
}

/// Absent values last whatever the direction.
pub(crate) fn by<T: PartialOrd>(a: Option<T>, b: Option<T>, descending: bool) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => {
            let o = a.partial_cmp(&b).unwrap_or(Ordering::Equal);
            if descending {
                o.reverse()
            } else {
                o
            }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn sort_trials(rows: &mut [&TrialRow], sort: Sort) {
    let d = sort.descending;
    rows.sort_by(|a, b| match sort.column {
        "task" => by(Some(&a.key.task), Some(&b.key.task), d),
        "slot" => by(
            Some((&a.key.task, a.key.slot, a.key.attempt)),
            Some((&b.key.task, b.key.slot, b.key.attempt)),
            d,
        ),
        "status" => by(Some(&a.status), Some(&b.status), d),
        "passed" => by(a.passed, b.passed, d),
        "reward" => by(a.score.value(), b.score.value(), d),
        "time" => by(a.seconds.value(), b.seconds.value(), d),
        "tokens" => by(a.tokens.value(), b.tokens.value(), d),
        "model" => by(a.model.as_ref(), b.model.as_ref(), d),
        "started" => by(a.started.as_ref(), b.started.as_ref(), d),
        "review" => by(
            Some(standing_word(&a.reviews)),
            Some(standing_word(&b.reviews)),
            d,
        ),
        _ => Ordering::Equal,
    });
}

fn sort_runs(rows: &mut [&RunSummary], sort: Sort) {
    let d = sort.descending;
    rows.sort_by(|a, b| match sort.column {
        "run" => by(Some(&a.id), Some(&b.id), d),
        "recipe" => by(a.recipe.value(), b.recipe.value(), d),
        "state" => by(
            Some(cells::progress(&a.progress).text),
            Some(cells::progress(&b.progress).text),
            d,
        ),
        "stages" => by(Some(a.stages.completed), Some(b.stages.completed), d),
        "failed" => by(Some(a.stages.failed), Some(b.stages.failed), d),
        "from" => by(
            a.source.value().map(ReadSource::name),
            b.source.value().map(ReadSource::name),
            d,
        ),
        _ => Ordering::Equal,
    });
}

/// The run list, filtered and sorted.
#[must_use]
pub fn runs<'a>(model: &'a Model, state: &PaneState) -> Vec<&'a RunSummary> {
    let Some(all) = model.runs.value() else {
        return Vec::new();
    };
    let mut rows = kept(all.iter(), filter_of(Pane::Runs, state).as_ref());
    if let Some(sort) = state.sort {
        sort_runs(&mut rows, sort);
    }
    rows
}

/// The trials of `stage` in `run`, filtered and sorted.
#[must_use]
pub fn trials<'a>(
    model: &'a Model,
    run: &RunId,
    stage: &str,
    state: &PaneState,
) -> Vec<&'a TrialRow> {
    let Some(all) = model.trials_of(run, stage).and_then(Slot::value) else {
        return Vec::new();
    };
    let mut rows = kept(all.iter(), filter_of(Pane::Trials, state).as_ref());
    if let Some(sort) = state.sort {
        sort_trials(&mut rows, sort);
    }
    rows
}

/// The events of `run`, newest last, filtered; each with its position.
#[must_use]
pub fn events<'a>(model: &'a Model, run: &RunId, state: &PaneState) -> Vec<(usize, &'a EventRow)> {
    let Some(all) = model.events.get(run).and_then(Slot::value) else {
        return Vec::new();
    };
    let filter = filter_of(Pane::Events, state);
    let mut rows: Vec<(usize, &EventRow)> = all
        .iter()
        .enumerate()
        .filter(|(_, e)| filter.as_ref().is_none_or(|f| f.matches(*e)))
        .collect();
    if let Some(sort) = state.sort {
        let d = sort.descending;
        rows.sort_by(|(_, a), (_, b)| match sort.column {
            "time" => by(a.at.value(), b.at.value(), d),
            "kind" => by(Some(&a.kind), Some(&b.kind), d),
            "subject" => by(Some(&a.subject), Some(&b.subject), d),
            _ => Ordering::Equal,
        });
    }
    rows
}

/// One row of the stage tree.
#[derive(Clone, Debug, PartialEq)]
pub struct StageRow<'a> {
    /// Its identity.
    pub id: RowId,
    /// The stage.
    pub stage: &'a Stage,
    /// How deep it is drawn: 0 for a stage of the plan, 1 for its parts, one
    /// more for a slot row.
    pub depth: u8,
    /// What the row is called: the stage's key below its parent.
    pub label: &'a str,
    /// For a slot row: a slot state and how many slots are in it.
    pub slots: Option<(&'a str, usize)>,
    /// Whether the row has children to show.
    pub foldable: bool,
    /// Whether they are shown.
    pub expanded: bool,
}

/// The stage tree of `run`: each stage of the plan; under an expanded one
/// its parts and its slots by state.
#[must_use]
pub fn stage_rows<'a>(model: &'a Model, run: &RunId, state: &PaneState) -> Vec<StageRow<'a>> {
    let Some(stages) = model.stages_of(run).and_then(Slot::value) else {
        return Vec::new();
    };
    let filter = filter_of(Pane::Stages, state);
    let kept = |s: &Stage| filter.as_ref().is_none_or(|f| f.matches(s));
    let parts = |root: &str| -> Vec<&'a Stage> {
        stages
            .iter()
            .filter(|s| s.key.split_once('/').is_some_and(|(r, _)| r == root))
            .collect()
    };
    let mut rows = Vec::new();
    let push = |rows: &mut Vec<StageRow<'a>>,
                stage: &'a Stage,
                depth: u8,
                label: &'a str,
                has_parts: bool| {
        let expanded = state.expanded.contains(&stage.key);
        rows.push(StageRow {
            id: RowId::Stage(stage.key.clone()),
            stage,
            depth,
            label,
            slots: None,
            foldable: has_parts || !stage.slots.is_empty(),
            expanded,
        });
        if expanded {
            for (name, n) in &stage.slots {
                rows.push(StageRow {
                    id: RowId::Slots(stage.key.clone(), name.clone()),
                    stage,
                    depth: depth + 1,
                    label: name.as_str(),
                    slots: Some((name.as_str(), *n)),
                    foldable: false,
                    expanded: false,
                });
            }
        }
        expanded
    };
    for stage in stages.iter().filter(|s| !s.key.contains('/')) {
        let children = parts(&stage.key);
        let shown = kept(stage) || children.iter().any(|c| kept(c));
        if !shown {
            continue;
        }
        if push(&mut rows, stage, 0, &stage.key, !children.is_empty()) {
            for child in children.into_iter().filter(|c| kept(c)) {
                let label = child
                    .key
                    .split_once('/')
                    .map_or(child.key.as_str(), |(_, rest)| rest);
                push(&mut rows, child, 1, label, false);
            }
        }
    }
    rows
}

/// The rows of `pane` as the state shows it, by identity, in drawn order.
#[must_use]
pub fn row_ids(state: &State, model: &Model, pane: Pane) -> Vec<RowId> {
    let ps = state.pane(pane);
    let loc = &state.location;
    match pane {
        Pane::Runs => runs(model, &ps)
            .into_iter()
            .map(|r| RowId::Run(r.id.clone()))
            .collect(),
        Pane::Stages => loc.run.as_ref().map_or_else(Vec::new, |run| {
            stage_rows(model, run, &ps)
                .into_iter()
                .map(|r| r.id)
                .collect()
        }),
        Pane::Trials | Pane::Preview => match (&loc.run, &loc.stage) {
            (Some(run), Some(stage)) => trials(model, run, stage, &ps)
                .into_iter()
                .map(|t| RowId::Trial(t.key.clone()))
                .collect(),
            _ => Vec::new(),
        },
        Pane::Events => loc.run.as_ref().map_or_else(Vec::new, |run| {
            events(model, run, &ps)
                .into_iter()
                .map(|(i, _)| RowId::Event(i))
                .collect()
        }),
        Pane::Conversation => loc
            .trial
            .as_ref()
            .and_then(|key| model.conversations.get(key))
            .map_or_else(Vec::new, |c| {
                c.steps.iter().map(|s| RowId::Step(s.index)).collect()
            }),
        Pane::Series | Pane::Plot => match (&loc.run, &loc.training) {
            (Some(run), Some(stage)) => training::series(model, run, stage, &ps)
                .into_iter()
                .map(|s| RowId::Series(s.name.clone()))
                .collect(),
            _ => Vec::new(),
        },
        Pane::Verdicts => {
            overview(model).map_or_else(Vec::new, |o| tables::ids(&views::STATUS, &o.runs, &ps))
        }
        Pane::Findings => overview(model).map_or_else(Vec::new, |o| {
            tables::ids(&views::FINDINGS, &o.findings, &ps)
        }),
        Pane::Evaluations | Pane::Evaluation => {
            observation(state, model).map_or_else(Vec::new, |o| {
                tables::ids(
                    &views::EVALUATIONS,
                    &o.evaluations,
                    &state.pane(Pane::Evaluations),
                )
            })
        }
        Pane::Models | Pane::Lineage => observation(state, model).map_or_else(Vec::new, |o| {
            tables::ids(&views::MODELS, &o.models, &state.pane(Pane::Models))
        }),
        Pane::Trajectories => tables::ids(
            &trajectories::TRAJECTORIES,
            trajectories::rows(state, model),
            &ps,
        ),
        Pane::Jobs | Pane::Job => model.jobs.value().map_or_else(Vec::new, |jobs| {
            tables::ids(&views::JOBS, jobs, &state.pane(Pane::Jobs))
        }),
        Pane::Datasets => tables::ids(&datasets::DATASETS, &datasets::rows(state, model), &ps),
        Pane::Waterfall => match datasets::selected_snapshot(state, model) {
            Some(snapshot) => {
                tables::ids(&datasets::WATERFALL, &datasets::provenance(snapshot), &ps)
            }
            None => datasets::selected(state, model).map_or_else(Vec::new, |d| {
                tables::ids(&datasets::WATERFALL, &datasets::waterfall(d, &ps), &ps)
            }),
        },
        Pane::Records => datasets::page(state, model)
            .and_then(Slot::value)
            .map_or_else(Vec::new, |p| {
                tables::ids(&datasets::RECORDS, &p.records, &ps)
            }),
        Pane::Tasks => tasks::inventory(model)
            .map_or_else(Vec::new, |i| tables::ids(&tasks::TASKS, &i.tasks, &ps)),
        Pane::TaskAttempts => tables::ids(&tasks::ATTEMPTS, tasks::attempts(state, model), &ps),
        Pane::Proposals => tasks::inventory(model).map_or_else(Vec::new, |i| {
            tables::ids(&tasks::PROPOSALS, &i.proposals, &ps)
        }),
        Pane::Next => tables::ids(&next::NEXT, &next::rows(state, model), &ps),
        Pane::Capabilities => tables::ids(
            &capabilities::CAPABILITIES,
            capabilities::capabilities(model),
            &ps,
        ),
        Pane::Evidence => tables::ids(
            &capabilities::EVIDENCE,
            &capabilities::evidence(state, model),
            &ps,
        ),
        Pane::Attempts => tables::ids(&attempts::ATTEMPTS, attempts::attempts(model), &ps),
        Pane::Live => tables::ids(&attempts::LIVE, attempts::lines(state, model), &ps),
        Pane::Policies => tables::ids(&curation::POLICIES, curation::policies(model), &ps),
        Pane::Queue => tables::ids(&curation::QUEUE, curation::queue(state, model), &ps),
        Pane::Curated => tables::ids(&curation::CURATED, &curation::curated(state, model), &ps),
    }
}

/// The text `/` searches in a row.
#[must_use]
pub fn row_text(model: &Model, state: &State, row: &RowId) -> String {
    match row {
        RowId::Run(_) | RowId::Finding(..) if state.view() == crate::ids::View::Overview => {
            overview(model).map_or_else(String::new, |o| match row {
                RowId::Run(_) => tables::text_of(&views::STATUS, &o.runs, row),
                _ => tables::text_of(&views::FINDINGS, &o.findings, row),
            })
        }
        RowId::Run(id) => model
            .runs
            .value()
            .and_then(|runs| runs.iter().find(|r| &r.id == id))
            .map(Filterable::haystack)
            .unwrap_or_default(),
        RowId::Stage(key) | RowId::Slots(key, _) => key.clone(),
        RowId::Trial(_) if state.view() == crate::ids::View::Trajectories => tables::text_of(
            &trajectories::TRAJECTORIES,
            trajectories::rows(state, model),
            row,
        ),
        RowId::Trial(_) if state.view() == crate::ids::View::Tasks => {
            tables::text_of(&tasks::ATTEMPTS, tasks::attempts(state, model), row)
        }
        RowId::Next(_) => tables::text_of(&next::NEXT, &next::rows(state, model), row),
        RowId::Capability(_) => tables::text_of(
            &capabilities::CAPABILITIES,
            capabilities::capabilities(model),
            row,
        ),
        RowId::Attempt(..) => tables::text_of(&attempts::ATTEMPTS, attempts::attempts(model), row),
        RowId::Policy(_) => tables::text_of(&curation::POLICIES, curation::policies(model), row),
        RowId::Queued(..) => tables::text_of(&curation::QUEUE, curation::queue(state, model), row),
        RowId::Line(_) if state.focus == Pane::Curated => {
            tables::text_of(&curation::CURATED, &curation::curated(state, model), row)
        }
        RowId::Evidence(_) => tables::text_of(
            &capabilities::EVIDENCE,
            &capabilities::evidence(state, model),
            row,
        ),
        RowId::Task(..) => tasks::inventory(model).map_or_else(String::new, |i| {
            tables::text_of(&tasks::TASKS, &i.tasks, row)
        }),
        RowId::Proposal(_) => tasks::inventory(model).map_or_else(String::new, |i| {
            tables::text_of(&tasks::PROPOSALS, &i.proposals, row)
        }),
        RowId::Trial(key) => match (&state.location.run, &state.location.stage) {
            (Some(run), Some(stage)) => model
                .trials_of(run, stage)
                .and_then(Slot::value)
                .and_then(|rows| rows.iter().find(|t| &t.key == key))
                .map(Filterable::haystack)
                .unwrap_or_default(),
            _ => String::new(),
        },
        RowId::Event(i) => state
            .location
            .run
            .as_ref()
            .and_then(|run| model.events.get(run))
            .and_then(Slot::value)
            .and_then(|e| e.get(*i))
            .map(Filterable::haystack)
            .unwrap_or_default(),
        RowId::Step(i) => state
            .location
            .trial
            .as_ref()
            .and_then(|key| model.conversations.get(key))
            .and_then(|c| c.steps.get(*i))
            .map(|s| {
                let calls: Vec<&str> = s.calls.iter().map(|c| c.name.as_str()).collect();
                format!("{} {}", s.text, calls.join(" "))
            })
            .unwrap_or_default(),
        RowId::Series(name) => name.clone(),
        RowId::Finding(..) => String::new(),
        RowId::Evaluation(_) => observation(state, model).map_or_else(String::new, |o| {
            tables::text_of(&views::EVALUATIONS, &o.evaluations, row)
        }),
        RowId::Model(_) => observation(state, model).map_or_else(String::new, |o| {
            tables::text_of(&views::MODELS, &o.models, row)
        }),
        RowId::Job(_) => model
            .jobs
            .value()
            .map_or_else(String::new, |jobs| tables::text_of(&views::JOBS, jobs, row)),
        RowId::Dataset(_) | RowId::Snapshot(_) => {
            tables::text_of(&datasets::DATASETS, &datasets::rows(state, model), row)
        }
        RowId::Exclusion(text) | RowId::Excluded(text) => text.clone(),
        RowId::Record(_) => datasets::page(state, model)
            .and_then(Slot::value)
            .map_or_else(String::new, |p| {
                tables::text_of(&datasets::RECORDS, &p.records, row)
            }),
        RowId::Line(_) => String::new(),
    }
}

/// The project's overview, as delivered.
#[must_use]
pub fn overview(model: &Model) -> Option<&crate::model::Overview> {
    model.overview.value()
}

/// The observation of the run in focus, as delivered.
#[must_use]
pub fn observation<'a>(state: &State, model: &'a Model) -> Option<&'a crate::model::Observation> {
    model
        .observations
        .get(state.location.run.as_ref()?)?
        .value()
}

/// The row of `items` selected in `pane`, by `spec`'s identity.
#[must_use]
pub fn selected_in<'a, T>(
    state: &State,
    pane: Pane,
    spec: &tables::Spec<T>,
    items: &'a [T],
) -> Option<&'a T> {
    let id = state.pane(pane).selected?;
    items.iter().find(|item| (spec.id)(item) == id)
}

/// The trial `state` has selected in the trials table.
#[must_use]
pub fn selected_trial<'a>(state: &State, model: &'a Model) -> Option<&'a TrialRow> {
    let RowId::Trial(key) = state.pane(Pane::Trials).selected? else {
        return None;
    };
    model
        .trials_of(&key.run, &key.stage)
        .and_then(Slot::value)?
        .iter()
        .find(|t| t.key == key)
}

/// The conversation on screen as the lines its pane draws, wrapped to the
/// pane's width.
#[must_use]
pub fn conversation_view(state: &State, model: &Model) -> Vec<conversation::Line> {
    let width = geometry::pane_area(state.view(), Pane::Conversation, state.size, |id| {
        state.split(id)
    })
    .map_or(1, |area| {
        geometry::rows_area(Pane::Conversation, area).width
    });
    let conv = state
        .location
        .trial
        .as_ref()
        .and_then(|key| model.conversations.get(key));
    let refined = state
        .location
        .trial
        .as_ref()
        .and_then(|key| model.refinements.get(key));
    if state.projected {
        let steps = conv.map_or(&[][..], |c| c.steps.as_slice());
        return refinement::projected(refined, steps, width);
    }
    let mut lines = conversation::lines(
        conv,
        state.raw,
        &state.pane(Pane::Conversation).unfolded,
        width,
    );
    if let (Some(key), Some(conv)) = (&state.location.trial, conv) {
        if let Some(found) = model.trial_records.get(key).and_then(Slot::value) {
            conversation::mark_supervised(&mut lines, &conv.steps, &found.records);
        }
        refinement::mark(
            &mut lines,
            &conv.steps,
            refined.and_then(Slot::value),
            &state.marked_messages,
            state.curation_draft.as_ref().filter(|d| d.trial == *key),
        );
    }
    lines
}
