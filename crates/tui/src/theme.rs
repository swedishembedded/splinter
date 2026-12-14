// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces for training pipelines
// whose colours carry meaning, for its clients. If your team needs
// expertise in terminal user interfaces, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Styles: what each tone, the selection, the focus and the chrome look
//! like. Meaning never rests on colour alone: every state is also a word or
//! a marker.

use ratatui::style::{Color, Modifier, Style};
use splinter_app::project::cells::Tone;

/// The style of a tone.
#[must_use]
pub fn tone(tone: Tone) -> Style {
    match tone {
        Tone::Plain => Style::default(),
        Tone::Dim => Style::default().fg(Color::DarkGray),
        Tone::Good => Style::default().fg(Color::Green),
        Tone::Bad => Style::default().fg(Color::Red),
        Tone::Warn => Style::default().fg(Color::Yellow),
        Tone::Accent => Style::default().fg(Color::Cyan),
        Tone::Missing => Style::default()
            .fg(Color::DarkGray)
            .add_modifier(Modifier::ITALIC),
        Tone::Stale => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::ITALIC),
        Tone::Struck => Style::default()
            .fg(Color::DarkGray)
            .add_modifier(Modifier::CROSSED_OUT),
    }
}

/// The selected row of the focused pane.
#[must_use]
pub fn selected(focused: bool) -> Style {
    if focused {
        Style::default().add_modifier(Modifier::REVERSED)
    } else {
        Style::default().add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
    }
}

/// A pane's border.
#[must_use]
pub fn border(focused: bool) -> Style {
    if focused {
        Style::default().fg(Color::Cyan)
    } else {
        Style::default().fg(Color::DarkGray)
    }
}

/// A table's header row.
#[must_use]
pub fn header() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

/// The tab of the view on screen.
#[must_use]
pub fn tab(active: bool) -> Style {
    if active {
        Style::default()
            .fg(Color::Black)
            .bg(Color::Cyan)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default()
    }
}

/// The status bar.
#[must_use]
pub fn status() -> Style {
    Style::default().fg(Color::Gray).bg(Color::Black)
}

/// A failure on the status bar.
#[must_use]
pub fn error() -> Style {
    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
}
