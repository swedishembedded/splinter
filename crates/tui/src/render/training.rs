// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal dashboards for model training that
// keep a loss spike and a dropped measurement visible, for its clients. If
// your team needs expertise in monitoring machine-learning runs, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The training view: a stage's series with their trends, and the selected
//! series plotted with its range per column, its mean, its gaps, the
//! selected step and the checkpoints.

use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use splinter_app::geometry::{self, Area};
use splinter_app::history::XAxis;
use splinter_app::ids::{Pane, RowId};
use splinter_app::model::{CurveSource, Model, Series, TrainingCurves};
use splinter_app::project::cells::{self, Cell, Tone};
use splinter_app::project::training::{self, Mark, SERIES_COLUMNS};
use splinter_app::state::State;
use splinter_app::value::Slot;

use super::table::{self, Table};
use super::{block, fit, pad, rect};
use crate::glyphs;
use crate::hits::HitMap;
use crate::theme;

/// The trend of `series` as glyphs, `width` cells.
fn trend(series: &Series, axis: XAxis, width: u16) -> Cell {
    let text: String = training::trend(series, axis, usize::from(width))
        .into_iter()
        .map(|level| match level {
            Some(l) => glyphs::SPARK[usize::from(l.min(8))],
            None => glyphs::GAP,
        })
        .collect();
    Cell::new(text, Tone::Accent)
}

/// What the stage's curves are, in words: where they were read from and how
/// far training got.
fn about(curves: &TrainingCurves) -> String {
    let source = match curves.source {
        CurveSource::Committed => "committed",
        CurveSource::Working => "still being written",
        CurveSource::Absent => "no progress kept",
    };
    let mut parts = vec![source.to_owned()];
    match (curves.last_step, curves.steps) {
        (Some(at), Some(of)) => parts.push(format!("step {at} of {of}")),
        (Some(at), None) => parts.push(format!("step {at}")),
        _ => {}
    }
    if curves.jobs > 1 {
        parts.push(format!("{} jobs", curves.jobs));
    }
    if curves.unreadable > 0 {
        parts.push(format!("{} unreadable lines", curves.unreadable));
    }
    if curves.dropped > 0 {
        parts.push(format!("{} more series not kept", curves.dropped));
    }
    parts.join(", ")
}

pub(super) fn series(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    area: Area,
    focused: bool,
    hits: &mut HitMap,
) {
    let ps = state.pane(Pane::Series);
    let loc = &state.location;
    let (Some(run), Some(stage)) = (&loc.run, &loc.training) else {
        let empty = if loc.run.is_some() {
            "this run has no training stage"
        } else {
            "no run"
        };
        frame.render_widget(block(Line::from(" Series "), focused), rect(area));
        let inner = geometry::rows_area(Pane::Series, area);
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(empty, usize::from(inner.width)),
                theme::tone(Tone::Dim),
            )),
            rect(Area { height: 1, ..inner }),
        );
        return;
    };
    let slot = model.training_of(run, stage);
    let rows = training::series(model, run, stage, &ps);
    let axis = state.axis;
    let empty = cells::slot_marker(slot).or_else(|| {
        Some(Cell::new(
            "no progress frames yet: brain has sent none for this stage",
            Tone::Dim,
        ))
    });
    let cell = move |s: &&Series, c: &str, width: u16| {
        if c == "trend" {
            trend(s, axis, width)
        } else {
            training::series_cell(s, c)
        }
    };
    let table = Table {
        pane: Pane::Series,
        columns: SERIES_COLUMNS,
        rows: &rows,
        id: &|s: &&Series| RowId::Series(s.name.clone()),
        cell: &cell,
        empty,
    };
    let mut spans = vec![Span::styled(format!(" Training {stage} "), theme::header())];
    if let Some(curves) = slot.and_then(Slot::value) {
        spans.push(Span::styled(
            format!("{} ", about(curves)),
            theme::tone(Tone::Dim),
        ));
    }
    if let Some(Slot::Stale(_, why)) = slot {
        spans.push(Span::styled(
            format!("{} stale: {why} ", cells::STALE),
            theme::tone(Tone::Stale),
        ));
    }
    table::draw(frame, &table, Line::from(spans), area, &ps, focused, hits);
}

/// The y label of a row, `width` cells.
fn label(value: f64, width: usize) -> String {
    let text = training::number(value);
    format!("{:>width$}", fit(&text, width))
}

pub(super) fn plot(frame: &mut Frame<'_>, state: &State, model: &Model, area: Area) {
    let curves = training::curves(state, model).and_then(Slot::value);
    let chosen = training::selected_series(state, model);
    let name = chosen.map_or_else(String::new, |s| format!("{} ", s.name));
    let title = Line::from(Span::styled(
        format!(" {name}by {} ", state.axis.name()),
        theme::header(),
    ));
    frame.render_widget(block(title, false), rect(area));
    let inner = area.inner();
    let (Some(curves), Some(series)) = (curves, chosen) else {
        return;
    };
    let label_width = 10usize;
    let plot_width = usize::from(inner.width).saturating_sub(label_width + 1);
    // Rows: the plot, the axis with its checkpoints, the x labels, a legend.
    let plot_height = usize::from(inner.height).saturating_sub(3);
    if plot_width < 4 || plot_height < 2 {
        return;
    }
    let Some(laid) = training::plot(curves, series, state.axis, plot_width) else {
        let why = match state.axis {
            XAxis::Clock => "brain reported no wall-clock time for this series; x plots it by step",
            XAxis::Step => "nothing to plot",
        };
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(why, usize::from(inner.width)),
                theme::tone(Tone::Dim),
            )),
            rect(Area { height: 1, ..inner }),
        );
        return;
    };
    let mut lines: Vec<Line<'static>> = Vec::new();
    let row_of = |v: f64, (lo, hi): (f64, f64)| -> usize {
        if hi <= lo {
            return plot_height / 2;
        }
        let share = (v - lo) / (hi - lo);
        plot_height - 1 - ((share * (plot_height - 1) as f64).round() as usize).min(plot_height - 1)
    };
    for row in 0..plot_height {
        let y_label = match (laid.y, row) {
            (Some((_, hi)), 0) => label(hi, label_width),
            (Some((lo, _)), r) if r + 1 == plot_height => label(lo, label_width),
            _ => " ".repeat(label_width),
        };
        let mut spans = vec![
            Span::styled(y_label, theme::tone(Tone::Dim)),
            Span::raw(" "),
        ];
        for (col, mark) in laid.marks.iter().enumerate() {
            let selected = laid.selected == Some(col);
            let (glyph, tone) = match (mark, laid.y) {
                (
                    Mark::Values {
                        min,
                        mean,
                        max,
                        gaps,
                    },
                    Some(y),
                ) => {
                    let (top, bottom, at) = (row_of(*max, y), row_of(*min, y), row_of(*mean, y));
                    let tone = if *gaps { Tone::Warn } else { Tone::Accent };
                    if row == at {
                        (glyphs::MEAN, tone)
                    } else if row >= top && row <= bottom {
                        (glyphs::RANGE, tone)
                    } else if selected {
                        (glyphs::SELECTED, Tone::Good)
                    } else {
                        (" ", Tone::Plain)
                    }
                }
                (Mark::Gap, _) if row + 1 == plot_height => (glyphs::GAP, Tone::Warn),
                _ if selected => (glyphs::SELECTED, Tone::Good),
                _ => (" ", Tone::Plain),
            };
            spans.push(Span::styled(glyph, theme::tone(tone)));
        }
        lines.push(Line::from(spans));
    }
    let mut axis = vec![Span::raw(" ".repeat(label_width + 1))];
    for col in 0..laid.marks.len() {
        let (glyph, tone) = if laid.checkpoints.contains(&col) {
            (glyphs::CHECKPOINT, Tone::Good)
        } else {
            (glyphs::AXIS, Tone::Dim)
        };
        axis.push(Span::styled(glyph, theme::tone(tone)));
    }
    lines.push(Line::from(axis));
    let x_text = |x: f64| match state.axis {
        XAxis::Step => format!("{x:.0}"),
        XAxis::Clock => cells::seconds(x),
    };
    let (left, right) = (x_text(laid.x.0), x_text(laid.x.1));
    let gap = plot_width.saturating_sub(left.len() + right.len());
    lines.push(Line::from(Span::styled(
        format!(
            "{}{left}{}{right}",
            " ".repeat(label_width + 1),
            " ".repeat(gap)
        ),
        theme::tone(Tone::Dim),
    )));
    let selected = curves
        .selected_step
        .map_or("selected step: not chosen yet".to_owned(), |s| {
            format!("selected step {s}")
        });
    let legend = format!(
        "{selected}  {} checkpoints ({})  {} mean  {} min to max  {} gap",
        glyphs::CHECKPOINT,
        curves.checkpoints.len(),
        glyphs::MEAN,
        glyphs::RANGE,
        glyphs::GAP,
    );
    lines.push(Line::from(Span::styled(
        pad(&legend, usize::from(inner.width)),
        theme::tone(Tone::Dim),
    )));
    frame.render_widget(Paragraph::new(lines), rect(inner));
}
