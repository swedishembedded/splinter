// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: the conversation viewer's refinement as a frame draws it, cell by
//! cell, over the demo's refined trajectory (its failed action context
//! only, a check omitted, committed): at small, medium and
//! wide sizes the
//! recorded trajectory names each disposition, draws the marked message's
//! mark and keeps a step's heading clickable; the projected record shows
//! the counts, the tokens absent with why, the loss mask, the evidence and
//! the replay it needs, and the record line, none of it clickable; a reason prompt says what it is
//! for.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod screen;

use std::sync::OnceLock;

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Hit, Key};
use splinter_app::model::{RunId, TrialKey};
use splinter_app::nav::Location;
use splinter_app::read::{ProjectSource, RefinementSource, RunDirectories};
use splinter_app::{Model, State, Update};
use splinter_tui::glyphs;

use screen::Screen;

fn trial() -> TrialKey {
    TrialKey {
        run: RunId(demo::RUN.into()),
        stage: "local".into(),
        pass: "local".into(),
        task: "train/001-first".into(),
        slot: 1,
        attempt: 0,
    }
}

/// The demo trial refined through the SDK, read into a model once.
fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let project = demo::build(dir.path()).unwrap();
        demo::refine(&project.root).unwrap();
        // seed: the observations' intervals; nothing drawn depends on them.
        let source = RunDirectories::discover(&project.root)
            .with_seed(3)
            .with_services(demo::services(&project.root).unwrap());
        let mut model = Model::default();
        let run = trial().run;
        let page = source.conversation(&trial(), 0, 10_000).unwrap();
        model.apply(Update::ConversationPart {
            key: trial(),
            from: 0,
            steps: page.steps,
            total: page.total,
        });
        model.apply(Update::Refinement(trial(), source.refinement(&trial())));
        model.apply(Update::Trials(
            run.clone(),
            "local".into(),
            source.trials(&run, "local"),
        ));
        model.apply(Update::Stages(run.clone(), source.stages(&run)));
        model.apply(Update::Runs(source.runs()));
        model
    })
}

/// A session that may act, on the refined trajectory's conversation, of
/// `width` by `height`.
fn screen(width: u16, height: u16) -> Screen {
    let mut state = State::new(false);
    state.location = Location {
        view: View::Conversation,
        run: Some(trial().run),
        stage: Some("local".into()),
        trial: Some(trial()),
        training: None,
    };
    state.focus = Pane::Conversation;
    Screen::with_state(model(), state, width, height)
}

#[test]
fn the_recorded_trajectory_names_each_disposition_and_marks_at_every_size() {
    for (width, height) in [(60, 20), (100, 32), (160, 48)] {
        let mut s = screen(width, height);
        let text = s.text();
        assert!(
            text.contains("refinement: committed as"),
            "{width}x{height}\n{text}"
        );
        // The failed action, kept as context; its heading is a row to click.
        s.keys(&[Key::ch('j')]);
        let text = s.text();
        let (x, y) = s
            .find("[context")
            .unwrap_or_else(|| panic!("{width}x{height}\n{text}"));
        assert!(
            matches!(
                s.hits.at(x, y),
                Some(Hit::Row {
                    pane: Pane::Conversation,
                    row: RowId::Step(1)
                })
            ),
            "{:?}",
            s.hits.at(x, y)
        );
        // The first line says where the refinement stands, not a step.
        s.keys(&[Key::ch('g'), Key::ch('g')]);
        let (x, y) = s.find("refinement:").unwrap();
        assert!(!matches!(s.hits.at(x, y), Some(Hit::Row { .. })));
        // Marked: the step's heading carries the mark.
        s.keys(&[Key::ch('j'), Key::ch('c')]);
        assert!(s.text().contains(glyphs::MARKED), "{}", s.text());
        // A reason prompt says what it is for.
        s.keys(&[Key::ch('D')]);
        assert!(s.text().contains("REASON"), "{}", s.text());
        assert!(s.text().contains("why omit (1 message)"), "{}", s.text());
    }
}

#[test]
fn the_projected_record_shows_what_the_sdk_projected_and_nothing_to_click() {
    for (width, height) in [(60, 20), (100, 32), (160, 48)] {
        let mut s = screen(width, height);
        s.keys(&[Key::ch('P')]);
        let text = s.text();
        assert!(
            text.contains("projected record of"),
            "{width}x{height}\n{text}"
        );
        assert!(text.contains("tokens: not counted"), "{text}");
        let (x, y) = s.find("loss mask").unwrap();
        assert!(
            !matches!(s.hits.at(x, y), Some(Hit::Row { .. })),
            "a summary line is not a row"
        );
    }
    // Wide enough, the evidence and the record line show with the messages.
    let mut s = screen(160, 60);
    s.keys(&[Key::ch('P')]);
    let text = s.text();
    assert!(text.contains("evidence: unverified-synthetic"), "{text}");
    assert!(text.contains("@ replays it"), "{text}");
    // The selection follows the recorded step into the record.
    s.keys(&[Key::ch('j')]);
    assert!(
        s.text().contains("from step 2  [context only]"),
        "{}",
        s.text()
    );
    s.keys(&[Key::ch('G')]);
    assert!(
        s.text().contains("record line, as the dataset writes it"),
        "{}",
        s.text()
    );
}
