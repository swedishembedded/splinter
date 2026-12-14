// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces verified cell by cell,
// for its clients. If your team needs expertise in testing terminal
// software, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A workbench session drawn on a test backend: its state, the hit map and
//! the text of each row of the last frame, over a model read once.

#![allow(dead_code)]

use std::time::Instant;

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use splinter_app::input::Key;
use splinter_app::{reduce, Event, Model, State};
use splinter_tui::{render, HitMap};

/// A session on a screen of a fixed size.
pub struct Screen {
    /// The model it draws.
    pub model: &'static Model,
    /// The interface's state.
    pub state: State,
    /// What the last frame drew where.
    pub hits: HitMap,
    /// The last frame, row by row.
    pub lines: Vec<String>,
}

impl Screen {
    /// A read-only session of `width` by `height` over `model`.
    pub fn new(model: &'static Model, width: u16, height: u16) -> Self {
        Self::with_state(model, State::new(true), width, height)
    }

    /// A session from `state`, of `width` by `height`, over `model`.
    pub fn with_state(model: &'static Model, state: State, width: u16, height: u16) -> Self {
        let mut screen = Self {
            model,
            state,
            hits: HitMap::default(),
            lines: Vec::new(),
        };
        screen.event(Event::Resize { width, height });
        screen.event(Event::Data);
        screen
    }

    /// Takes in `event`, then draws.
    pub fn event(&mut self, event: Event) {
        reduce(
            &mut self.state,
            self.model,
            event,
            Instant::now(),
            &mut Vec::new(),
        );
        self.draw();
    }

    /// Presses `keys`, one after another.
    pub fn keys(&mut self, keys: &[Key]) {
        for k in keys {
            self.event(Event::Key(*k));
        }
    }

    fn draw(&mut self) {
        let (width, height) = self.state.size;
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        let (state, hits) = (&self.state, &mut self.hits);
        terminal
            .draw(|f| render(f, state, self.model, hits))
            .unwrap();
        let buffer = terminal.backend().buffer();
        self.lines = (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol().to_owned())
                    .collect()
            })
            .collect();
    }

    /// The last frame's text.
    pub fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// Where `needle` is drawn: (column, row).
    pub fn find(&self, needle: &str) -> Option<(u16, u16)> {
        self.lines.iter().enumerate().find_map(|(y, line)| {
            line.find(needle)
                .map(|byte| (line[..byte].chars().count() as u16, y as u16))
        })
    }
}
