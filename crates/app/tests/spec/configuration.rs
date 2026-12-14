// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches whose configuration is
// edited as a form beside its file and never saved half-checked, for its
// clients. If your team needs expertise in operator interfaces for learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the project's configuration (`splinter.yaml`) opens from the views
//! (`p`, `:config`) as a form beside its YAML; editing a field rewrites the
//! document and the document is what a field shows; every edit is checked
//! and every problem shown at once, a check of an older edit dropped; it is
//! saved only when the check of the current edit is valid, and never in a
//! read-only session.

use splinter_app::control::{Outcome, Request};
use splinter_app::document::{DocCheck, DocField, DocFocus, DocumentKind};
use splinter_app::input::{Key, KeyCode};
use splinter_app::state::Mode;
use splinter_app::Effect;

use crate::fixture::{self, Session, ENTER, ESC};

const TAB: Key = Key::plain(KeyCode::Tab);

fn requests(s: &Session, from: usize) -> Vec<Request> {
    s.effects[from..]
        .iter()
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r.clone()),
            _ => None,
        })
        .collect()
}

fn form(s: &Session) -> &splinter_app::document::DocumentForm {
    match &s.state.mode {
        Mode::Document(form) => form,
        other => panic!("no document form: {other:?}"),
    }
}

fn fields() -> Vec<DocField> {
    vec![
        DocField::new(&["runs"], "list of paths", "the run roots", true),
        DocField::new(&["state"], "path", "the state root", false),
    ]
}

/// A writable session with the configuration form open on `text`.
fn opened(text: &str) -> Session {
    let mut s = Session::new(fixture::model());
    s.state.read_only = false;
    let before = s.effects.len();
    s.keys(&[Key::ch('p')]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::ProjectConfig)]
    );
    s.event(splinter_app::Event::Controlled(Outcome::DocumentOpened {
        kind: DocumentKind::ProjectConfig,
        text: Ok(text.into()),
        fields: fields(),
        origin: "splinter.yaml".into(),
    }));
    s
}

/// The last check asked for, by generation.
fn last_check(s: &Session) -> (u64, String) {
    s.effects
        .iter()
        .rev()
        .find_map(|e| match e {
            Effect::Control(Request::CheckDocument {
                generation, text, ..
            }) => Some((*generation, text.clone())),
            _ => None,
        })
        .expect("a check was asked for")
}

#[test]
fn a_field_rewrites_the_document_and_every_problem_is_shown() {
    let mut s = opened("schema: splinter.project/v1\nruns: [runs]\n");
    let (first, text) = last_check(&s);
    assert_eq!(text, "schema: splinter.project/v1\nruns: [runs]\n");
    assert_eq!(
        form(&s).value_of(&fields()[0]).as_deref(),
        Some("[\"runs\"]")
    );

    // The state field, typed: the document binds it and is checked anew.
    s.keys(&[Key::ch('j'), ENTER]);
    s.typed(".state");
    s.keys(&[ENTER]);
    let (second, text) = last_check(&s);
    assert!(second > first);
    assert!(text.contains("state: .state"), "{text}");
    assert_eq!(form(&s).value_of(&fields()[1]).as_deref(), Some(".state"));

    // A check of the older edit is dropped; the current one shows every
    // problem.
    s.event(splinter_app::Event::Controlled(Outcome::DocumentChecked {
        generation: first,
        problems: Vec::new(),
        preview: vec!["stale".into()],
    }));
    assert_eq!(form(&s).check, DocCheck::Pending);
    let problems = vec![
        "runs[0] names an empty path".to_owned(),
        "unknown field x".into(),
    ];
    s.event(splinter_app::Event::Controlled(Outcome::DocumentChecked {
        generation: second,
        problems: problems.clone(),
        preview: Vec::new(),
    }));
    assert_eq!(form(&s).check, DocCheck::Problems(problems));

    // Saving is refused while problems stand.
    let before = s.effects.len();
    s.keys(&[TAB, TAB]);
    assert_eq!(form(&s).focus, DocFocus::Submit);
    s.keys(&[ENTER]);
    assert!(requests(&s, before).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("2 problems"));
}

#[test]
fn a_valid_document_is_saved_and_the_form_closes() {
    let mut s = opened("schema: splinter.project/v1\n");
    // Typed into the document directly, then taken back and redone.
    s.keys(&[TAB]);
    assert_eq!(form(&s).focus, DocFocus::Document);
    s.keys(&[Key::plain(KeyCode::End), ENTER]);
    s.typed("state: .state");
    assert!(form(&s).text().contains("state: .state"));
    s.keys(&[Key::ctrl('z')]);
    assert!(!form(&s).text().contains(".state"), "{}", form(&s).text());
    s.keys(&[Key::ctrl('y')]);
    let (generation, text) = last_check(&s);
    assert!(text.contains("state: .state"), "{text}");
    s.event(splinter_app::Event::Controlled(Outcome::DocumentChecked {
        generation,
        problems: Vec::new(),
        preview: vec!["state root: /work/.state".into()],
    }));
    let before = s.effects.len();
    s.keys(&[TAB, ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::SaveDocument {
            kind: DocumentKind::ProjectConfig,
            text: text.clone(),
        }]
    );
    s.event(splinter_app::Event::Controlled(Outcome::DocumentSaved {
        kind: DocumentKind::ProjectConfig,
        notice: "saved splinter.yaml".into(),
    }));
    assert_eq!(s.state.mode, Mode::Normal);
    assert_eq!(s.state.notice.as_ref().unwrap().text, "saved splinter.yaml");
}

#[test]
fn a_read_only_session_shows_the_configuration_and_saves_nothing() {
    let mut s = Session::new(fixture::model());
    let before = s.effects.len();
    s.keys(&[Key::ch(':')]);
    s.typed("config");
    s.keys(&[ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::ProjectConfig)]
    );
    s.event(splinter_app::Event::Controlled(Outcome::DocumentOpened {
        kind: DocumentKind::ProjectConfig,
        text: Ok("schema: splinter.project/v1\n".into()),
        fields: fields(),
        origin: "splinter.yaml".into(),
    }));
    let (generation, _) = last_check(&s);
    s.event(splinter_app::Event::Controlled(Outcome::DocumentChecked {
        generation,
        problems: Vec::new(),
        preview: Vec::new(),
    }));
    let before = s.effects.len();
    s.keys(&[TAB, TAB, ENTER]);
    assert!(requests(&s, before).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("read-only"));
    s.keys(&[ESC]);
    assert_eq!(s.state.mode, Mode::Normal);
}

#[test]
fn a_document_that_cannot_be_read_says_why_and_is_not_checked() {
    let mut s = Session::new(fixture::model());
    s.state.read_only = false;
    s.keys(&[Key::ch('p')]);
    let before = s.effects.len();
    s.event(splinter_app::Event::Controlled(Outcome::DocumentOpened {
        kind: DocumentKind::ProjectConfig,
        text: Err("splinter.yaml: permission denied".into()),
        fields: fields(),
        origin: "splinter.yaml".into(),
    }));
    assert!(requests(&s, before).is_empty());
    assert_eq!(
        form(&s).check,
        DocCheck::Problems(vec!["splinter.yaml: permission denied".into()])
    );
}
