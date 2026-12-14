// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runs over hand-picked tasks that need
// no pipeline written for them, for its clients. If your team needs
// expertise in running and recording agent attempts, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: chosen tasks are run without a recipe. `R` (or Run on a task)
//! opens a form over the marked tasks, else the selected one: the agent,
//! the model, the environment and the attempts beside their YAML, each edit
//! planned and the plan shown; once valid it starts as a detached job, as
//! `splinter tasks run --detach` does, and the workbench goes to the run.
//! A read-only session runs nothing.

use splinter_app::control::{Outcome, Request};
use splinter_app::document::{DocCheck, DocField, DocumentForm, DocumentKind};
use splinter_app::ids::{Pane, View};
use splinter_app::input::{Key, KeyCode};
use splinter_app::model::RunId;
use splinter_app::state::Mode;
use splinter_app::{Effect, Event};

use crate::fixture::{Session, ENTER};
use crate::tasks::with_tasks;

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

fn form(s: &Session) -> &DocumentForm {
    match &s.state.mode {
        Mode::Document(form) => form,
        other => panic!("no document form: {other:?}"),
    }
}

#[test]
fn the_marked_tasks_run_from_a_form_whose_plan_is_shown_and_the_run_is_gone_to() {
    let mut s = Session::new(with_tasks());
    s.state.read_only = false;
    s.keys(&[
        Key::ch('t'),
        Key::ch('c'),
        Key::ch('j'),
        Key::ch('j'),
        Key::ch('c'),
    ]);
    let before = s.effects.len();
    s.keys(&[Key::ch('R')]);
    let kind = DocumentKind::TaskRun {
        tasks: vec![
            "collections/vim.yaml:train/a".into(),
            "collections/vim.yaml:train/c".into(),
        ],
    };
    assert_eq!(requests(&s, before), [Request::OpenDocument(kind.clone())]);
    let text = "tasks: [collections/vim.yaml:train/a, collections/vim.yaml:train/c]\n\
                agent: sven\nattempts: 1\n";
    s.event(Event::Controlled(Outcome::DocumentOpened {
        kind: kind.clone(),
        text: Ok(text.into()),
        fields: vec![
            DocField::new(&["agent"], "profile or agent", "the agent", false),
            DocField::new(&["attempts"], "count", "attempts per task", true),
        ],
        origin: "a run of 2 tasks".into(),
    }));
    // Three attempts each: the document is planned again.
    s.keys(&[Key::ch('j'), ENTER]);
    s.keys(&[Key::plain(KeyCode::Backspace)]);
    s.typed("3");
    s.keys(&[ENTER]);
    let (generation, checked) = s
        .effects
        .iter()
        .rev()
        .find_map(|e| match e {
            Effect::Control(Request::CheckDocument {
                generation, text, ..
            }) => Some((*generation, text.clone())),
            _ => None,
        })
        .unwrap();
    assert!(checked.contains("attempts: 3"), "{checked}");
    s.event(Event::Controlled(Outcome::DocumentChecked {
        generation,
        problems: Vec::new(),
        preview: vec!["the run computes 2 stages".into()],
    }));
    assert!(matches!(form(&s).check, DocCheck::Valid(_)));
    let before = s.effects.len();
    s.keys(&[TAB, TAB, ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::SaveDocument {
            kind,
            text: checked
        }]
    );

    // Started: the workbench goes to the run.
    s.event(Event::Controlled(Outcome::Started {
        run: RunId("runs/tasks-0123".into()),
        notice: "run runs/tasks-0123 launched as job j1".into(),
    }));
    assert_eq!(s.state.mode, Mode::Normal);
    assert_eq!(s.state.view(), View::Runs);
    assert_eq!(s.state.focus, Pane::Runs);
    assert_eq!(s.state.awaiting, Some(RunId("runs/tasks-0123".into())));
}

#[test]
fn a_read_only_session_runs_no_task() {
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('t')]);
    let before = s.effects.len();
    s.keys(&[Key::ch('R')]);
    assert!(requests(&s, before).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("read-only"));
}
