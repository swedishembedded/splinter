// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The panes: the run list, the stage tree, the trials table and the trial
//! summary, the conversation, the event trail.

use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use splinter_app::geometry::{self, Area};
use splinter_app::ids::{Pane, RowId};
use splinter_app::input::Hit;
use splinter_app::model::{EventRow, Model, RunSummary, TrialRow};
use splinter_app::project::cells::{self, Cell, Tone};
use splinter_app::project::conversation::LineKind;
use splinter_app::project::{self, EVENT_COLUMNS, RUN_COLUMNS, TRIAL_COLUMNS};
use splinter_app::state::{PaneState, State};
use splinter_app::value::Slot;

use super::table::{self, Table};
use super::{block, fit, pad, rect};
use crate::glyphs;
use crate::hits::HitMap;
use crate::theme;

/// A pane title: its name, how many rows it shows, its filter, and whether
/// what it shows is stale.
fn title<T>(
    name: String,
    shown: usize,
    slot: Option<&Slot<Vec<T>>>,
    state: &PaneState,
) -> Line<'static> {
    let mut spans = vec![Span::styled(format!(" {name} "), theme::header())];
    if let Some(all) = slot.and_then(Slot::value) {
        let count = if shown == all.len() {
            format!("({shown}) ")
        } else {
            format!("({shown} of {}) ", all.len())
        };
        spans.push(Span::raw(count));
    }
    if let Some(filter) = &state.filter {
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
    Line::from(spans)
}

pub(super) fn runs(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let ps = state.pane(Pane::Runs);
    let rows = project::runs(model, &ps);
    let empty = cells::slot_marker(Some(&model.runs)).or_else(|| {
        Some(Cell::new(
            "no runs under the project (splinter run --out DIR makes one)",
            Tone::Dim,
        ))
    });
    let table = Table {
        pane: Pane::Runs,
        columns: RUN_COLUMNS,
        rows: &rows,
        id: &|r: &&RunSummary| RowId::Run(r.id.clone()),
        cell: &|r: &&RunSummary, c, _| {
            let cell = cells::run_cell(r, c);
            // A run marked for a comparison says so before its name.
            if c == "run" && state.marked.contains(&r.id) {
                Cell::new(format!("+ {}", cell.text), Tone::Accent)
            } else {
                cell
            }
        },
        empty,
    };
    let title = title("Runs".into(), rows.len(), Some(&model.runs), &ps);
    table::draw(frame, &table, title, area, &ps, focused, hits);
}

pub(super) fn stages(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let ps = state.pane(Pane::Stages);
    let Some(run) = &state.location.run else {
        frame.render_widget(block(Line::from(" Stages "), focused), rect(area));
        return;
    };
    let slot = model.stages_of(run);
    let rows = project::stage_rows(model, run, &ps);
    let title = title(
        format!("Stages of {}", run.0),
        rows.len(),
        None::<&Slot<Vec<()>>>,
        &ps,
    );
    frame.render_widget(block(title, focused), rect(area));
    let inner = geometry::rows_area(Pane::Stages, area);
    if rows.is_empty() {
        let marker = cells::slot_marker(slot).unwrap_or_else(|| Cell::new("no stages", Tone::Dim));
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(&marker.text, usize::from(inner.width)),
                theme::tone(marker.tone),
            )),
            rect(Area { height: 1, ..inner }),
        );
        return;
    }
    // The origin is the first to go on a narrow pane, the name the last.
    let width = usize::from(inner.width);
    let state_width = 8;
    let origin_width = if width >= 36 {
        (width / 3).clamp(8, 32)
    } else {
        0
    };
    let name_width = width.saturating_sub(state_width + origin_width + 2);
    for line in 0..inner.height {
        let Some(row) = rows.get(ps.offset + usize::from(line)) else {
            break;
        };
        let indent = "  ".repeat(usize::from(row.depth));
        let marker = match (row.foldable, row.expanded) {
            (true, true) => glyphs::UNFOLDED,
            (true, false) => glyphs::FOLDED,
            (false, _) => " ",
        };
        let (name, state_cell, origin_cell) = match row.slots {
            Some((name, n)) => (
                format!("{indent}{name}: {n} slots"),
                Cell::new("", Tone::Dim),
                Cell::new("", Tone::Dim),
            ),
            None => {
                let mut origin = cells::origin(&row.stage.origin);
                if let Some(error) = &row.stage.error {
                    origin = Cell::new(error.clone(), Tone::Bad);
                }
                let mark = if row.stage.has_trials { " *" } else { "" };
                (
                    format!("{indent}{marker} {}{mark}", row.label),
                    cells::stage_state(&row.stage.state),
                    origin,
                )
            }
        };
        let spans = vec![
            Span::raw(pad(&name, name_width)),
            Span::raw(" "),
            Span::styled(
                pad(&state_cell.text, state_width),
                theme::tone(state_cell.tone),
            ),
            Span::raw(" "),
            Span::styled(
                pad(&origin_cell.text, origin_width),
                theme::tone(origin_cell.tone),
            ),
        ];
        let at = Area {
            y: inner.y + line,
            height: 1,
            ..inner
        };
        let mut paragraph = Paragraph::new(Line::from(spans));
        if ps.selected.as_ref() == Some(&row.id) {
            paragraph = paragraph.style(theme::selected(focused));
        }
        frame.render_widget(paragraph, rect(at));
        hits.push(
            at,
            Hit::Row {
                pane: Pane::Stages,
                row: row.id.clone(),
            },
        );
    }
}

pub(super) fn trials(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let ps = state.pane(Pane::Trials);
    let (Some(run), Some(stage)) = (&state.location.run, &state.location.stage) else {
        frame.render_widget(block(Line::from(" Trials "), focused), rect(area));
        let inner = geometry::rows_area(Pane::Trials, area);
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(
                    "choose an attempt stage in the runs view (1)",
                    usize::from(inner.width),
                ),
                theme::tone(Tone::Dim),
            )),
            rect(Area { height: 1, ..inner }),
        );
        return;
    };
    let slot = model.trials_of(run, stage);
    let rows = project::trials(model, run, stage, &ps);
    let empty = cells::slot_marker(slot).or_else(|| Some(Cell::new("no trial matches", Tone::Dim)));
    let table = Table {
        pane: Pane::Trials,
        columns: TRIAL_COLUMNS,
        rows: &rows,
        id: &|t: &&TrialRow| RowId::Trial(t.key.clone()),
        cell: &|t: &&TrialRow, c, _| {
            let cell = cells::trial_cell(t, c);
            // A trial marked for a derivation says so before its task.
            if c == "task" && state.marked_trials.contains(&t.key) {
                Cell::new(format!("+ {}", cell.text), Tone::Accent)
            } else {
                cell
            }
        },
        empty,
    };
    let title = title(format!("Trials of {stage}"), rows.len(), slot, &ps);
    table::draw(frame, &table, title, area, &ps, focused, hits);
}

pub(super) fn preview(frame: &mut Frame<'_>, state: &State, model: &Model, area: Area) {
    frame.render_widget(block(Line::from(" Trial "), false), rect(area));
    let inner = area.inner();
    let Some(trial) = project::selected_trial(state, model) else {
        return;
    };
    let mut fields: Vec<(&str, Cell)> = vec![
        ("trial", Cell::new(trial.key.label(), Tone::Plain)),
        ("status", cells::trial_cell(trial, "status")),
        ("passed", cells::trial_cell(trial, "passed")),
        ("reward", cells::trial_cell(trial, "reward")),
        ("time", cells::trial_cell(trial, "time")),
        ("tokens", cells::trial_cell(trial, "tokens")),
        ("model", cells::trial_cell(trial, "model")),
        ("agent", Cell::new(trial.agent.clone(), Tone::Dim)),
        ("started", cells::trial_cell(trial, "started")),
        (
            "trace",
            if trial.has_trace {
                Cell::new("recorded (Enter opens the conversation)", Tone::Good)
            } else {
                Cell::new("none recorded", Tone::Missing)
            },
        ),
    ];
    if !trial.vetoes.is_empty() {
        fields.push(("vetoes", Cell::new(trial.vetoes.join(", "), Tone::Bad)));
    }
    // The decisions about it come early, where a short pane still shows
    // them.
    let mut reviews: Vec<(&str, Cell)> = cells::review_lines(&trial.reviews)
        .into_iter()
        .enumerate()
        .map(|(i, line)| (if i == 0 { "review" } else { "" }, line))
        .collect();
    if reviews.is_empty() {
        reviews.push(("review", cells::review(&trial.reviews)));
    }
    let at = fields.len().min(4);
    fields.splice(at..at, reviews);
    let width = usize::from(inner.width);
    let lines: Vec<Line> = fields
        .into_iter()
        .map(|(name, cell)| {
            Line::from(vec![
                Span::styled(format!("{name:>8} "), theme::header()),
                Span::styled(
                    fit(&cell.text, width.saturating_sub(9)),
                    theme::tone(cell.tone),
                ),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), rect(inner));
}

pub(super) fn conversation(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let ps = state.pane(Pane::Conversation);
    let Some(key) = &state.location.trial else {
        frame.render_widget(block(Line::from(" Conversation "), focused), rect(area));
        let inner = geometry::rows_area(Pane::Conversation, area);
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(
                    "choose a trial in the trials view (2)",
                    usize::from(inner.width),
                ),
                theme::tone(Tone::Dim),
            )),
            rect(Area { height: 1, ..inner }),
        );
        return;
    };
    let conv = model.conversations.get(key);
    let mut title = vec![
        Span::styled(
            format!(" Conversation of {} ", key.label()),
            theme::header(),
        ),
        Span::raw(format!("({}) ", state.raw.name())),
    ];
    if let Some(c) = conv {
        let total = c
            .total
            .map_or_else(|| cells::UNKNOWN.to_owned(), |t| t.to_string());
        title.push(Span::raw(format!("{} of {total} steps ", c.steps.len())));
    }
    if let Some(records) = project::datasets::became(model, key) {
        title.push(Span::styled(
            format!("{records} "),
            theme::tone(Tone::Accent),
        ));
    }
    frame.render_widget(block(Line::from(title), focused), rect(area));
    let inner = geometry::rows_area(Pane::Conversation, area);
    let lines = project::conversation_view(state, model);
    for row in 0..inner.height {
        let Some(line) = lines.get(ps.offset + usize::from(row)) else {
            break;
        };
        let at = Area {
            y: inner.y + row,
            height: 1,
            ..inner
        };
        let indent = usize::from(line.indent);
        let mut lead = " ".repeat(indent);
        if let LineKind::Call { unfolded, .. } = line.kind {
            let marker = if unfolded {
                glyphs::UNFOLDED
            } else {
                glyphs::FOLDED
            };
            lead = format!("{}{marker} ", " ".repeat(indent.saturating_sub(2)));
        }
        // A marked message's lines carry the mark in their first cell.
        if line.marked {
            lead = if lead.is_empty() {
                format!("{} ", glyphs::MARKED)
            } else {
                format!("{}{}", glyphs::MARKED, &lead[1..])
            };
        }
        let spans = vec![
            Span::raw(lead),
            Span::styled(line.text.clone(), theme::tone(line.tone)),
        ];
        let mut paragraph = Paragraph::new(Line::from(spans));
        let selected = ps.selected == Some(RowId::Step(line.step));
        if selected && line.kind == LineKind::Header {
            paragraph = paragraph.style(theme::selected(focused));
        }
        frame.render_widget(paragraph, rect(at));
        match line.kind {
            LineKind::Call { call, .. } => hits.push(
                at,
                Hit::Fold {
                    step: line.step,
                    call,
                },
            ),
            LineKind::Notice => {}
            _ => hits.push(
                at,
                Hit::Row {
                    pane: Pane::Conversation,
                    row: RowId::Step(line.step),
                },
            ),
        }
    }
}

pub(super) fn events(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let ps = state.pane(Pane::Events);
    let Some(run) = &state.location.run else {
        frame.render_widget(block(Line::from(" Events "), focused), rect(area));
        return;
    };
    let slot = model.events.get(run);
    let rows = project::events(model, run, &ps);
    let empty =
        cells::slot_marker(slot).or_else(|| Some(Cell::new("no events recorded", Tone::Dim)));
    let table = Table {
        pane: Pane::Events,
        columns: EVENT_COLUMNS,
        rows: &rows,
        id: &|(i, _): &(usize, &EventRow)| RowId::Event(*i),
        cell: &|(_, e): &(usize, &EventRow), c, _| cells::event_cell(e, c),
        empty,
    };
    let title = title(format!("Events of {}", run.0), rows.len(), slot, &ps);
    table::draw(frame, &table, title, area, &ps, focused, hits);
}
