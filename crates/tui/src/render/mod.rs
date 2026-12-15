// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces for training pipelines
// that draw thousands of rows at the cost of a screenful, for its clients.
// If your team needs expertise in terminal user interfaces, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Drawing a frame: the state and the model in, cells and the frame's hit
//! map out. Nothing here reads a file or the clock; every pane draws only
//! the rows in its viewport, from the same projections the reducer pages
//! over.

mod attempts;
mod capabilities;
mod curation;
mod dialogs;
mod document;
mod overlay;
mod panes;
mod project;
mod table;
mod tasks;
mod training;
mod trajectories;

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};
use ratatui::Frame;
use splinter_app::bindings::hints;
use splinter_app::geometry::{self, Area};
use splinter_app::ids::{Pane, View};
use splinter_app::input::Hit;
use splinter_app::state::{Mode, ReasonFor, State};
use splinter_app::Model;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::glyphs;
use crate::hits::HitMap;
use crate::theme;

/// Draws the state into `frame` and records what was drawn where in
/// `hits`.
pub fn render(frame: &mut Frame<'_>, state: &State, model: &Model, hits: &mut HitMap) {
    hits.clear();
    let full = frame.area();
    let size = (full.width, full.height);
    if geometry::too_small(size) {
        overlay::floor(frame, size);
        return;
    }
    header(frame, state, model, size, hits);
    let split = |id| state.split(id);
    for (pane, area) in geometry::panes(state.view(), size, split) {
        hits.pane(area, pane);
        hits.push(area, Hit::Pane(pane));
        let focused = state.focus == pane;
        match pane {
            Pane::Runs => panes::runs(frame, state, model, area, focused, hits),
            Pane::Stages => panes::stages(frame, state, model, area, focused, hits),
            Pane::Trials => panes::trials(frame, state, model, area, focused, hits),
            Pane::Preview => panes::preview(frame, state, model, area),
            Pane::Conversation => panes::conversation(frame, state, model, area, focused, hits),
            Pane::Events => panes::events(frame, state, model, area, focused, hits),
            Pane::Series => training::series(frame, state, model, area, focused, hits),
            Pane::Plot => training::plot(frame, state, model, area),
            Pane::Verdicts => project::verdicts(frame, state, model, area, focused, hits),
            Pane::Findings => project::findings(frame, state, model, area, focused, hits),
            Pane::Evaluations => project::evaluations(frame, state, model, area, focused, hits),
            Pane::Evaluation => project::evaluation(frame, state, model, area),
            Pane::Models => project::models(frame, state, model, area, focused, hits),
            Pane::Lineage => project::lineage(frame, state, model, area),
            Pane::Jobs => project::jobs(frame, state, model, area, focused, hits),
            Pane::Job => project::job(frame, state, model, area),
            Pane::Datasets => project::datasets(frame, state, model, area, focused, hits),
            Pane::Waterfall => project::waterfall(frame, state, model, area, focused, hits),
            Pane::Records => project::records(frame, state, model, area, focused, hits),
            Pane::Tasks => tasks::tasks(frame, state, model, area, focused, hits),
            Pane::TaskAttempts => tasks::attempts(frame, state, model, area, focused, hits),
            Pane::Proposals => tasks::proposals(frame, state, model, area, focused, hits),
            Pane::Next => tasks::next(frame, state, model, area, focused, hits),
            Pane::Capabilities => {
                capabilities::capabilities(frame, state, model, area, focused, hits);
            }
            Pane::Evidence => capabilities::evidence(frame, state, model, area, focused, hits),
            Pane::Attempts => attempts::attempts(frame, state, model, area, focused, hits),
            Pane::Live => attempts::live(frame, state, model, area, focused, hits),
            Pane::Trajectories => {
                trajectories::trajectories(frame, state, model, area, focused, hits);
            }
            Pane::Policies => curation::policies(frame, state, model, area, focused, hits),
            Pane::Queue => curation::queue(frame, state, model, area, focused, hits),
            Pane::Curated => curation::curated(frame, state, model, area, focused, hits),
        }
    }
    if let Some(splitter) = geometry::splitter(state.view(), size, split) {
        hits.splitter(splitter);
    }
    status(frame, state, size);
    match &state.mode {
        Mode::Help { scroll } => overlay::help(frame, *scroll, size, hits),
        Mode::Menu(menu) => overlay::menu(frame, menu, size, hits),
        Mode::Form(form) => dialogs::form(frame, form, size, hits),
        Mode::Document(form) => document::form(frame, form, state.read_only, size, hits),
        Mode::Confirm(confirm) => dialogs::confirm(frame, confirm, size, hits),
        Mode::Report(report) => dialogs::report(frame, report, size, hits),
        _ => {}
    }
}

/// The ratatui rectangle of an area.
pub(crate) fn rect(area: Area) -> Rect {
    Rect::new(area.x, area.y, area.width, area.height)
}

/// `text` cut to `width` cells, an ellipsis marking the cut.
pub(crate) fn fit(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_owned();
    }
    if width == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = c.width().unwrap_or(0);
        if used + w + 1 > width {
            break;
        }
        out.push(c);
        used += w;
    }
    out.push_str(glyphs::ELLIPSIS);
    out
}

/// `text` cut or padded to exactly `width` cells.
pub(crate) fn pad(text: &str, width: usize) -> String {
    let cut = fit(text, width);
    let w = cut.width();
    format!("{cut}{}", " ".repeat(width.saturating_sub(w)))
}

/// A pane's border with its title.
pub(crate) fn block(title: Line<'static>, focused: bool) -> Block<'static> {
    Block::bordered()
        .title(title)
        .border_style(theme::border(focused))
}

fn header(
    frame: &mut Frame<'_>,
    state: &State,
    model: &Model,
    size: (u16, u16),
    hits: &mut HitMap,
) {
    let area = geometry::header(size);
    let place = place(state, model);
    // Every tab by key and title when they leave room for where the person
    // is; otherwise every tab but the current one by its key alone.
    let label = |view: View, full: bool| {
        if full || view == state.view() {
            format!(" {} {} ", view.key(), view.title())
        } else {
            format!(" {} ", view.key())
        }
    };
    let needed: usize = " splinter ".width()
        + View::ALL
            .iter()
            .map(|v| label(*v, true).width() + 1)
            .sum::<usize>()
        + place.as_ref().map_or(0, |p| p.width() + 3);
    let full = needed <= usize::from(area.width);
    let mut spans = vec![Span::styled(" splinter ", theme::header())];
    let mut x = " splinter ".width() as u16;
    for view in &View::ALL {
        let label = label(*view, full);
        let width = label.width() as u16;
        if x + width + 1 > area.width {
            break;
        }
        spans.push(Span::raw(glyphs::TAB_SEPARATOR));
        x += 1;
        hits.push(
            Area {
                x,
                y: area.y,
                width,
                height: 1,
            },
            Hit::Tab(*view),
        );
        spans.push(Span::styled(label, theme::tab(state.view() == *view)));
        x += width;
    }
    let room = usize::from(area.width.saturating_sub(x + 2));
    if let Some(place) = place.filter(|_| room > 8) {
        let text = fit(&place, room);
        let gap = room.saturating_sub(text.width());
        spans.push(Span::raw(" ".repeat(gap + 1)));
        spans.push(Span::styled(
            text,
            theme::tone(splinter_app::project::cells::Tone::Dim),
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), rect(area));
}

/// Where the person is, for the header: the run in focus (and where it is
/// read from), the stage, the trial, the training stage.
fn place(state: &State, model: &Model) -> Option<String> {
    let loc = &state.location;
    let mut place = Vec::new();
    if let Some(run) = &loc.run {
        // Where the run's state was read from: its database, its files or
        // its controller's endpoint.
        let source = model
            .runs
            .value()
            .and_then(|runs| runs.iter().find(|r| &r.id == run))
            .and_then(|r| r.source.value());
        place.push(match source {
            Some(source) => format!("run {} (from {})", run.0, source.label()),
            None => format!("run {}", run.0),
        });
    }
    if let (View::Trials | View::Conversation, Some(stage)) = (loc.view, &loc.stage) {
        place.push(format!("stage {stage}"));
    }
    if let (View::Conversation, Some(trial)) = (loc.view, &loc.trial) {
        place.push(format!("trial {}", trial.label()));
    }
    if let (View::Training, Some(stage)) = (loc.view, &loc.training) {
        place.push(format!("stage {stage}"));
    }
    (!place.is_empty()).then(|| place.join(" > "))
}

fn status(frame: &mut Frame<'_>, state: &State, size: (u16, u16)) {
    let area = geometry::status(size);
    let width = usize::from(area.width);
    let (label, prompt): (&str, Option<String>) = match &state.mode {
        Mode::Normal => ("NORMAL", None),
        Mode::Search { text } => ("SEARCH", Some(format!("/{text}"))),
        Mode::Filter { text, .. } => ("FILTER", Some(format!("filter: {text}"))),
        Mode::Command { text } => ("COMMAND", Some(format!(":{text}"))),
        Mode::Help { .. } => ("HELP", None),
        Mode::Menu(_) => ("MENU", None),
        Mode::Form(_) | Mode::Document(_) => ("FORM", None),
        Mode::Confirm(_) => ("CONFIRM", None),
        Mode::Note(note) => (
            "NOTE",
            Some(format!("note on {}: {}", note.target, note.text)),
        ),
        Mode::Reason(reason) => {
            let what = match reason.purpose {
                ReasonFor::Disposition(marking) => {
                    format!("why {}", splinter_app::model::marking_word(marking))
                }
                ReasonFor::Note => "note".to_owned(),
                ReasonFor::Counterfactual(kind) => format!("why a {kind}"),
            };
            let steps = reason.messages.len();
            (
                "REASON",
                Some(format!(
                    "{what} ({steps} message{}): {}",
                    if steps == 1 { "" } else { "s" },
                    reason.text
                )),
            )
        }
        Mode::Report(_) => ("REPORT", None),
    };
    let mut spans = vec![
        Span::styled(format!(" {label} "), theme::tab(true)),
        Span::raw(" "),
    ];
    let mut used = label.width() + 3;
    if let Some(prompt) = &prompt {
        let shown = fit(prompt, width.saturating_sub(used + 1));
        let cursor = area.x + (used + shown.width()) as u16;
        used += shown.width();
        spans.push(Span::raw(shown));
        frame.set_cursor_position((cursor.min(area.width.saturating_sub(1)), area.y));
    }
    let message: Option<(String, Style)> = match &state.mode {
        Mode::Filter { error: Some(e), .. } => Some((e.to_string(), theme::error())),
        Mode::Help { .. } => Some(("j/k scroll, q or Esc closes".into(), Style::default())),
        Mode::Menu(_) => Some((
            "j/k choose, Enter runs, Esc closes".into(),
            Style::default(),
        )),
        Mode::Confirm(_) => Some(("y does it, n or Esc does not".into(), Style::default())),
        Mode::Report(_) => Some(("j/k scroll, q or Esc closes".into(), Style::default())),
        Mode::Form(_) | Mode::Document(_) if state.notice.is_none() => Some((
            "Tab moves between parts, Enter acts, Esc closes".into(),
            Style::default(),
        )),
        _ if !state.pending.is_empty() => Some((
            format!(
                "keys: {}",
                state.pending.iter().map(|k| k.label()).collect::<String>()
            ),
            Style::default(),
        )),
        _ => state.notice.as_ref().map(|n| {
            let style = if n.error {
                theme::error()
            } else {
                Style::default()
            };
            (n.text.clone(), style)
        }),
    };
    if let Some((text, style)) = message {
        let shown = fit(&text, width.saturating_sub(used + 2));
        used += shown.width() + 2;
        spans.push(Span::raw("  "));
        spans.push(Span::styled(shown, style));
    }
    if state.mode == Mode::Normal {
        let hint_text = hints()
            .into_iter()
            .map(|(k, label)| format!("{k} {label}"))
            .collect::<Vec<_>>()
            .join("  ");
        let room = width.saturating_sub(used + 2);
        if room > 10 {
            let shown = fit(&hint_text, room);
            spans.push(Span::raw(" ".repeat(room - shown.width() + 1)));
            spans.push(Span::styled(
                shown,
                theme::tone(splinter_app::project::cells::Tone::Dim),
            ));
        }
    }
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(theme::status()),
        rect(area),
    );
}
