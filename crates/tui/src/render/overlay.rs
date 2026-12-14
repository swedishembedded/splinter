// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! What is drawn over the views: the help screen generated from the
//! bindings table, a context menu, and the message of a terminal too small
//! to draw in.

use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;
use splinter_app::bindings::help_sections;
use splinter_app::geometry::{Area, MIN_HEIGHT, MIN_WIDTH};
use splinter_app::input::Hit;
use splinter_app::menu::Menu;
use splinter_app::project::cells::{Tone, PENDING, STALE, UNKNOWN, UNMEASURED};

use super::{block, fit, pad, rect};
use crate::hits::HitMap;
use crate::theme;

/// A box of `width` by `height` cells in the middle of the screen.
pub(super) fn centred(size: (u16, u16), width: u16, height: u16) -> Area {
    let width = width.min(size.0.saturating_sub(2));
    let height = height.min(size.1.saturating_sub(2));
    Area {
        x: (size.0 - width) / 2,
        y: (size.1 - height) / 2,
        width,
        height,
    }
}

/// The message drawn instead of the views when the terminal is too small.
pub(super) fn floor(frame: &mut Frame<'_>, size: (u16, u16)) {
    let text = format!(
        "The terminal is {}x{}; the workbench needs at least {MIN_WIDTH}x{MIN_HEIGHT}. Enlarge it, or q quits.",
        size.0, size.1
    );
    frame.render_widget(
        Paragraph::new(text)
            .wrap(Wrap { trim: true })
            .style(theme::tone(Tone::Warn)),
        frame.area(),
    );
}

pub(super) fn help(frame: &mut Frame<'_>, scroll: usize, size: (u16, u16), hits: &mut HitMap) {
    let area = centred(size, 76, size.1.saturating_sub(4));
    hits.modal = Some(area);
    let mut lines: Vec<Line> = Vec::new();
    for (group, entries) in help_sections() {
        lines.push(Line::from(Span::styled(group, theme::tone(Tone::Accent))));
        for (keys, help) in entries {
            lines.push(Line::from(vec![
                Span::styled(format!("  {} ", pad(&keys, 16)), theme::header()),
                Span::raw(help),
            ]));
        }
        lines.push(Line::from(""));
    }
    lines.push(Line::from(Span::styled(
        "Values",
        theme::tone(Tone::Accent),
    )));
    for (marker, meaning) in [
        (PENDING, "being read"),
        (
            UNMEASURED,
            "not measured (the record leaves it absent; never 0)",
        ),
        (UNKNOWN, "cannot be known"),
        (STALE, "after a value: the last refresh failed"),
        (
            "n/c",
            "a trial that does not count (an infrastructure failure)",
        ),
        ("*", "after a stage: it holds trials (Enter opens them)"),
    ] {
        lines.push(Line::from(vec![
            Span::styled(format!("  {} ", pad(marker, 16)), theme::header()),
            Span::raw(meaning),
        ]));
    }
    let inner = area.inner();
    let skip = scroll.min(lines.len().saturating_sub(usize::from(inner.height)));
    let shown: Vec<Line> = lines.into_iter().skip(skip).collect();
    frame.render_widget(Clear, rect(area));
    frame.render_widget(
        Paragraph::new(shown).block(block(Line::from(" Keys (q closes) "), true)),
        rect(area),
    );
}

pub(super) fn menu(frame: &mut Frame<'_>, menu: &Menu, size: (u16, u16), hits: &mut HitMap) {
    let widest = menu
        .items
        .iter()
        .map(|i| i.label.len())
        .max()
        .unwrap_or(0)
        .max(menu.title.len());
    let width = (widest as u16 + 6).max(40);
    let height = menu.items.len() as u16 + 4;
    let area = centred(size, width, height);
    hits.modal = Some(area);
    frame.render_widget(Clear, rect(area));
    frame.render_widget(
        block(Line::from(format!(" {} ", menu.title)), true),
        rect(area),
    );
    let inner = area.inner();
    for (i, item) in menu.items.iter().enumerate() {
        let y = inner.y + i as u16;
        if y >= inner.y + inner.height.saturating_sub(2) {
            break;
        }
        let at = Area {
            y,
            height: 1,
            ..inner
        };
        let tone = if item.disabled.is_some() {
            Tone::Dim
        } else {
            Tone::Plain
        };
        let mut paragraph = Paragraph::new(Span::styled(
            pad(&format!(" {}", item.label), usize::from(inner.width)),
            theme::tone(tone),
        ));
        if i == menu.selected {
            paragraph = paragraph.style(theme::selected(true));
        }
        frame.render_widget(paragraph, rect(at));
        hits.push(at, Hit::MenuItem(i));
    }
    // Why the highlighted item cannot be done, when it cannot.
    if let Some(why) = menu
        .items
        .get(menu.selected)
        .and_then(|i| i.disabled.as_ref())
    {
        let at = Area {
            y: inner.y + inner.height.saturating_sub(1),
            height: 1,
            ..inner
        };
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(why, usize::from(inner.width)),
                theme::tone(Tone::Warn),
            )),
            rect(at),
        );
    }
}
