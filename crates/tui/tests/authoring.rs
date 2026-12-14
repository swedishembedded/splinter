// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches verified cell by cell,
// for its clients. If your team needs expertise in testing terminal
// software, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: what the authoring views draw, cell by cell, on a test backend: the
//! project's configuration as a form beside its YAML with every problem of
//! its check, at small, medium and wide sizes, and the hit map naming the
//! document's text where it was drawn.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Instant;

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use splinter_app::control::Outcome;
use splinter_app::document::{DocField, DocumentKind};
use splinter_app::input::{Hit, Key};
use splinter_app::value::Slot;
use splinter_app::{reduce, Event, Model, State};
use splinter_tui::{render, HitMap};

struct Screen {
    state: State,
    model: Model,
    hits: HitMap,
    lines: Vec<String>,
}

impl Screen {
    fn new(model: Model, width: u16, height: u16) -> Self {
        let mut screen = Self {
            state: State::new(false),
            model,
            hits: HitMap::default(),
            lines: Vec::new(),
        };
        screen.event(Event::Resize { width, height });
        screen.event(Event::Data);
        screen
    }

    fn event(&mut self, event: Event) {
        reduce(
            &mut self.state,
            &self.model,
            event,
            Instant::now(),
            &mut Vec::new(),
        );
        let (width, height) = self.state.size;
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        let (state, model, hits) = (&self.state, &self.model, &mut self.hits);
        terminal.draw(|f| render(f, state, model, hits)).unwrap();
        let buffer = terminal.backend().buffer();
        self.lines = (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol().to_owned())
                    .collect()
            })
            .collect();
    }

    fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// Where `needle` is drawn: (column, row).
    fn find(&self, needle: &str) -> Option<(u16, u16)> {
        self.lines.iter().enumerate().find_map(|(y, line)| {
            line.find(needle)
                .map(|byte| (line[..byte].chars().count() as u16, y as u16))
        })
    }
}

fn empty_project() -> Model {
    Model {
        runs: Slot::Ready(Vec::new()),
        ..Model::default()
    }
}

#[test]
fn the_configuration_form_draws_its_fields_beside_the_document_and_every_problem() {
    for (width, height) in [(60, 20), (100, 30), (180, 45)] {
        let mut s = Screen::new(empty_project(), width, height);
        s.event(Event::Key(Key::ch('p')));
        s.event(Event::Controlled(Outcome::DocumentOpened {
            kind: DocumentKind::ProjectConfig,
            text: Ok("schema: splinter.project/v1\nruns: []\n".into()),
            fields: vec![
                DocField::new(&["runs"], "list of paths", "the run roots", true),
                DocField::new(&["state"], "path", "the state root", false),
            ],
            origin: "splinter.yaml".into(),
        }));
        let generation = match &s.state.mode {
            splinter_app::state::Mode::Document(form) => form.generation,
            other => panic!("no form: {other:?}"),
        };
        s.event(Event::Controlled(Outcome::DocumentChecked {
            generation,
            problems: vec![
                "runs names no run root".into(),
                "unknown field models".into(),
            ],
            preview: Vec::new(),
        }));
        let text = s.text();
        for shown in [
            "Project configuration of splinter.yaml",
            "runs: list of paths = []",
            "state: path = (not set)",
            "schema: splinter.pro",
            "2 problem(s):",
            "runs names no run root",
            "unknown field models",
        ] {
            assert!(text.contains(shown), "{width}x{height}: {shown}\n{text}");
        }
        // The document's text is where the mouse puts the cursor.
        let (x, y) = s.find("schema: splinter").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Text { line: 0, column: 0 }),
            "{width}x{height}"
        );
    }
}
