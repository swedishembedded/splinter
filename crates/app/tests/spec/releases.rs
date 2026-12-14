// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the Models view's release actions. A run's release is named by its
//! run and stage, a stored release by its id; a candidate offers none and
//! says why. Export, merge and a private publication are asked as typed; a
//! public publication and a rollback are planned first and asked again only
//! on a yes, carrying what the plan drew; a yes after the run in focus
//! changed does nothing; a read-only session says the command instead.

use splinter_app::control::releases::ReleaseAsk;
use splinter_app::control::{Outcome, Request};
use splinter_app::ids::{Pane, RowId};
use splinter_app::input::Key;
use splinter_app::menu::MenuAction;
use splinter_app::model::{ModelKind, ModelRow, Observation};
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Event};

use crate::fixture::{model, run_id, Session, ENTER};

fn row(kind: ModelKind, stage: &str) -> ModelRow {
    ModelRow {
        kind,
        stage: stage.into(),
        generation: 1,
        summary: String::new(),
        lineage: Vec::new(),
        trained: None,
        candidate: None,
    }
}

fn session() -> Session {
    let mut fixture = model();
    fixture.observations.insert(
        run_id(),
        Slot::Ready(Observation {
            // seed: the intervals' seed of an observation this spec reads no interval of.
            seed: 1,
            evaluations: Vec::new(),
            models: vec![
                row(ModelKind::Candidate, "lora"),
                row(ModelKind::Release, "release"),
                row(ModelKind::Stored, "release 3f9a1c2b4d5e"),
            ],
            findings: Vec::new(),
        }),
    );
    let mut s = Session::new(fixture);
    s.keys(&[Key::ch('7')]);
    s.state.focus = Pane::Models;
    s.event(Event::Data);
    s
}

fn select(s: &mut Session, stage: &str) {
    s.state.pane_mut(Pane::Models).selected = Some(RowId::Model(stage.into()));
}

fn command(s: &mut Session, line: &str) {
    s.state.mode = Mode::Normal;
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
}

fn asked(s: &Session) -> Option<ReleaseAsk> {
    s.effects.iter().rev().find_map(|e| match e {
        Effect::Control(Request::Release(ask)) => Some(ask.as_ref().clone()),
        _ => None,
    })
}

#[test]
fn a_release_is_exported_merged_and_published_by_name_and_a_candidate_says_why_not() {
    let mut s = session();
    select(&mut s, "lora");
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let export = menu
        .items
        .iter()
        .find(|i| i.action == MenuAction::ReleaseExport)
        .unwrap();
    assert!(export
        .disabled
        .as_deref()
        .is_some_and(|w| w.contains("candidate")));

    // A read-only session says the command that does it.
    select(&mut s, "release");
    command(&mut s, "release-export exports/vim");
    assert!(asked(&s).is_none());
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("splinter release export"));

    s.state.read_only = false;
    command(&mut s, "release-export exports/vim");
    assert_eq!(
        asked(&s),
        Some(ReleaseAsk::Export {
            release: "runs/alpha#release".into(),
            out: "exports/vim".into(),
        })
    );
    select(&mut s, "release 3f9a1c2b4d5e");
    command(&mut s, "release-merge merged/vim");
    assert_eq!(
        asked(&s),
        Some(ReleaseAsk::Merge {
            release: "3f9a1c2b4d5e".into(),
            out: "merged/vim".into(),
        })
    );
    // A quantized GGUF through brain's merge and export, at the tier named.
    command(&mut s, "release-gguf Q4_K exports/vim-q4");
    assert_eq!(
        asked(&s),
        Some(ReleaseAsk::Gguf {
            release: "3f9a1c2b4d5e".into(),
            tier: "Q4_K".into(),
            out: "exports/vim-q4".into(),
        })
    );
    command(&mut s, "release-gguf exports/vim-q4");
    assert!(
        s.state
            .notice
            .as_ref()
            .is_some_and(|n| n.text.contains("release-gguf TIER DIR")),
        "a tier and a directory are named: {:?}",
        s.state.notice
    );
    command(&mut s, "publish lab/vim token=.secrets/hf");
    assert_eq!(
        asked(&s),
        Some(ReleaseAsk::Publish {
            release: "3f9a1c2b4d5e".into(),
            repo: "lab/vim".into(),
            license: None,
            public: false,
            token_file: Some(".secrets/hf".into()),
            endpoint: None,
            approved: None,
        })
    );
}

#[test]
fn a_public_publication_and_a_rollback_are_asked_again_only_on_a_yes_for_what_was_drawn() {
    let mut s = session();
    s.state.read_only = false;
    select(&mut s, "release");
    command(&mut s, "publish lab/vim public");
    assert!(matches!(
        asked(&s),
        Some(ReleaseAsk::Publish {
            public: true,
            approved: None,
            ..
        })
    ));
    let approved = Request::Release(Box::new(ReleaseAsk::Publish {
        release: "runs/alpha#release".into(),
        repo: "lab/vim".into(),
        license: None,
        public: true,
        token_file: None,
        endpoint: None,
        approved: Some("sha256:ab".into()),
    }));
    s.event(Event::Controlled(Outcome::Ask {
        title: "Publish runs/alpha#release PUBLICLY to lab/vim?".into(),
        lines: vec!["licence apache-2.0, the base's own".into()],
        request: approved.clone(),
    }));
    assert!(matches!(s.state.mode, Mode::Confirm(_)));
    let before = s.effects.len();
    s.keys(&[Key::ch('y')]);
    assert!(s.effects[before..]
        .iter()
        .any(|e| matches!(e, Effect::Control(r) if *r == approved)));

    // A rollback planned while another run was drawn does nothing on yes.
    select(&mut s, "release 3f9a1c2b4d5e");
    command(&mut s, "rollback default");
    assert_eq!(
        asked(&s),
        Some(ReleaseAsk::Rollback {
            alias: "default".into(),
            to: Some("3f9a1c2b4d5e".into()),
            approved: None,
        })
    );
    s.event(Event::Controlled(Outcome::Ask {
        title: "Roll default back?".into(),
        lines: Vec::new(),
        request: Request::Release(Box::new(ReleaseAsk::Rollback {
            alias: "default".into(),
            to: Some("sha256:3f9a".into()),
            approved: Some("sha256:77".into()),
        })),
    }));
    assert!(
        matches!(s.state.mode, Mode::Confirm(_)),
        "{:?}",
        s.state.mode
    );
    s.state.location.run = Some(splinter_app::model::RunId("runs/beta".into()));
    let before = s.effects.len();
    s.keys(&[Key::ch('y')]);
    assert!(
        s.effects[before..]
            .iter()
            .all(|e| !matches!(e, Effect::Control(Request::Release(_)))),
        "{:?}",
        &s.effects[before..]
    );
}
