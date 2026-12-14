// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches that lead from what a
// project concludes to the records it rests on, for its clients. If your
// team needs expertise in research tooling on the command line, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The project-wide views: the overview's runs and findings, a run's
//! evaluations and its candidates and releases, the state root's jobs, each
//! a table over its read model with the selected row in detail below.

use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use splinter_app::geometry::Area;
use splinter_app::ids::Pane;
use splinter_app::model::Model;
use splinter_app::project::cells::{self, Cell, Tone};
use splinter_app::project::tables::{self, Spec};
use splinter_app::project::{self, views};
use splinter_app::state::State;
use splinter_app::value::Slot;

use super::table::{self, Table};
use super::{block, fit, rect};
use crate::hits::HitMap;
use crate::theme;

/// What a table pane shows.
struct TablePane<'a, T: 'static, S> {
    /// The table.
    spec: &'a Spec<T>,
    /// Its rows (none while `slot` is not delivered).
    items: &'a [T],
    /// What delivered them, for its pending, failed or stale marker.
    slot: Option<&'a Slot<S>>,
    /// The title.
    title: &'a str,
    /// Notes after the title.
    notes: Vec<Span<'static>>,
}

/// Draws a table pane.
fn draw<T, S>(
    frame: &mut Frame<'_>,
    state: &State,
    pane: TablePane<'_, T, S>,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let TablePane {
        spec,
        items,
        slot,
        title,
        notes,
    } = pane;
    let ps = state.pane(spec.pane);
    let rows = tables::rows(spec, items, &ps);
    let empty = cells::slot_marker(slot).or_else(|| Some(Cell::new("none", Tone::Dim)));
    let cell = |item: &&T, column: &str, _: u16| (spec.cell)(item, column);
    let id = |item: &&T| (spec.id)(item);
    let table = Table {
        pane: spec.pane,
        columns: spec.columns,
        rows: &rows,
        id: &id,
        cell: &cell,
        empty,
    };
    let mut spans = vec![Span::styled(format!(" {title} "), theme::header())];
    let count = if rows.len() == items.len() {
        format!("({}) ", rows.len())
    } else {
        format!("({} of {}) ", rows.len(), items.len())
    };
    if slot.and_then(Slot::value).is_some() {
        spans.push(Span::raw(count));
    }
    if let Some(filter) = &ps.filter {
        spans.push(Span::styled(
            format!("filter: {filter} "),
            theme::tone(Tone::Accent),
        ));
    }
    if let Some(Slot::Stale(_, why)) = slot {
        spans.push(Span::styled(
            format!("{} stale: {why} ", cells::STALE),
            theme::tone(Tone::Stale),
        ));
    }
    spans.extend(notes);
    table::draw(frame, &table, Line::from(spans), area, &ps, focused, hits);
}

/// A detail pane: `lines` under `title`, cut to its width.
fn detail(frame: &mut Frame<'_>, title: &str, lines: &[Cell], area: Area) {
    frame.render_widget(
        block(
            Line::from(Span::styled(format!(" {title} "), theme::header())),
            false,
        ),
        rect(area),
    );
    let inner = area.inner();
    let width = usize::from(inner.width);
    let shown: Vec<Line> = lines
        .iter()
        .take(usize::from(inner.height))
        .map(|c| Line::from(Span::styled(fit(&c.text, width), theme::tone(c.tone))))
        .collect();
    frame.render_widget(Paragraph::new(shown), rect(inner));
}

fn note(text: String, tone: Tone) -> Span<'static> {
    Span::styled(format!("{text} "), theme::tone(tone))
}

pub(super) fn verdicts(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let overview = project::overview(model);
    let runs = overview.map_or(&[][..], |o| o.runs.as_slice());
    let notes = overview
        .and_then(|o| o.verdicts_unread.clone())
        .map(|why| vec![note(format!("no verdicts: {why}"), Tone::Missing)])
        .unwrap_or_default();
    draw(
        frame,
        state,
        TablePane {
            spec: &views::STATUS,
            items: runs,
            slot: Some(&model.overview),
            title: "Runs and what each needs",
            notes,
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn findings(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let overview = project::overview(model);
    let found = overview.map_or(&[][..], |o| o.findings.as_slice());
    let mut notes = vec![note("Enter shows the evidence".into(), Tone::Dim)];
    if let Some(o) = overview.filter(|o| !o.unobserved.is_empty()) {
        let runs: Vec<String> = o
            .unobserved
            .iter()
            .map(|(run, why)| format!("{}: {why}", run.0))
            .collect();
        notes.push(note(
            format!("not observed: {}", runs.join("; ")),
            Tone::Warn,
        ));
    }
    draw(
        frame,
        state,
        TablePane {
            spec: &views::FINDINGS,
            items: found,
            slot: Some(&model.overview),
            title: "Findings",
            notes,
        },
        area,
        focused,
        hits,
    );
}

fn observation_slot<'a>(
    state: &State,
    model: &'a Model,
) -> Option<&'a Slot<splinter_app::model::Observation>> {
    model.observations.get(state.location.run.as_ref()?)
}

pub(super) fn evaluations(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let observed = project::observation(state, model);
    let rows = observed.map_or(&[][..], |o| o.evaluations.as_slice());
    let run = state.location.run.as_ref().map_or("", |r| r.0.as_str());
    draw(
        frame,
        state,
        TablePane {
            spec: &views::EVALUATIONS,
            items: rows,
            slot: observation_slot(state, model),
            title: &format!("Evaluations of {run}"),
            notes: Vec::new(),
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn evaluation(frame: &mut Frame<'_>, state: &State, model: &Model, area: Area) {
    let lines = project::observation(state, model)
        .and_then(|o| {
            project::selected_in(
                state,
                Pane::Evaluations,
                &views::EVALUATIONS,
                &o.evaluations,
            )
            .map(|e| views::evaluation_detail(e, o.seed))
        })
        .unwrap_or_default();
    detail(frame, "Evaluation", &lines, area);
}

pub(super) fn models(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let observed = project::observation(state, model);
    let rows = observed.map_or(&[][..], |o| o.models.as_slice());
    let run = state.location.run.as_ref().map_or("", |r| r.0.as_str());
    draw(
        frame,
        state,
        TablePane {
            spec: &views::MODELS,
            items: rows,
            slot: observation_slot(state, model),
            title: &format!("Candidates and releases of {run}"),
            notes: Vec::new(),
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn lineage(frame: &mut Frame<'_>, state: &State, model: &Model, area: Area) {
    let lines: Vec<Cell> = project::observation(state, model)
        .and_then(|o| project::selected_in(state, Pane::Models, &views::MODELS, &o.models))
        .map(|m| {
            let mut out = vec![Cell::new(
                format!("{}: {}", m.stage, m.summary),
                Tone::Accent,
            )];
            out.extend(m.lineage.iter().map(|l| Cell::new(l.clone(), Tone::Plain)));
            out
        })
        .unwrap_or_default();
    detail(frame, "Lineage", &lines, area);
}

pub(super) fn jobs(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let rows = model.jobs.value().map_or(&[][..], Vec::as_slice);
    draw(
        frame,
        state,
        TablePane {
            spec: &views::JOBS,
            items: rows,
            slot: Some(&model.jobs),
            title: "Jobs",
            notes: Vec::new(),
        },
        area,
        focused,
        hits,
    );
}

pub(super) fn job(frame: &mut Frame<'_>, state: &State, model: &Model, area: Area) {
    let lines = model
        .jobs
        .value()
        .and_then(|jobs| project::selected_in(state, Pane::Jobs, &views::JOBS, jobs))
        .map(views::job_detail)
        .unwrap_or_default();
    detail(frame, "Job", &lines, area);
}
