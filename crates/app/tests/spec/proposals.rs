// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in curating
// agent tasks for training and evaluation, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: tasks are imported and generated as proposals in the workbench.
//! `I` (Import tasks on a task, or the overview's next step) opens the
//! import form; once it is saved the proposed tasks are in focus beside the
//! attempts. A proposal opens its form (the task as proposed, and the
//! decision: admit under an id, or reject with a reason); an admitted one
//! says why it is not decided again. Generate variants on a task opens the
//! form a run of variants is started from. A read-only session changes
//! nothing.

use splinter_app::control::{Outcome, Request};
use splinter_app::document::DocumentKind;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::menu::{Menu, MenuAction};
use splinter_app::state::Mode;
use splinter_app::Effect;
use splinter_app::Event;

use crate::fixture::{Session, ENTER};
use crate::tasks::with_tasks;

fn requests(s: &Session, from: usize) -> Vec<Request> {
    s.effects[from..]
        .iter()
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r.clone()),
            _ => None,
        })
        .collect()
}

fn writable() -> Session {
    let mut s = Session::new(with_tasks());
    s.state.read_only = false;
    s.keys(&[Key::ch('t')]);
    s
}

fn menu(s: &mut Session) -> Menu {
    s.keys(&[Key::ch('m')]);
    match &s.state.mode {
        Mode::Menu(menu) => menu.clone(),
        other => panic!("no menu: {other:?}"),
    }
}

fn choose(s: &mut Session, action: MenuAction) {
    let menu = menu(s);
    let at = menu
        .items
        .iter()
        .position(|i| i.action == action)
        .unwrap_or_else(|| panic!("{action:?} in {menu:?}"));
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
}

fn proposals(s: &Session) -> Vec<RowId> {
    splinter_app::project::row_ids(&s.state, &s.model, Pane::Proposals)
}

#[test]
fn tasks_are_imported_from_a_form_and_the_proposals_are_shown_once_saved() {
    let mut s = writable();
    assert!(View::Tasks.panes().contains(&Pane::Proposals));
    assert_eq!(
        proposals(&s),
        [
            RowId::Proposal("aa110123456789abcdef".into()),
            RowId::Proposal("bb220123456789abcdef".into()),
        ]
    );
    let before = s.effects.len();
    s.keys(&[Key::ch('I')]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::ImportTasks)]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);
    // Import tasks is also on a task's menu.
    let before = s.effects.len();
    choose(&mut s, MenuAction::ImportTasks);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::ImportTasks)]
    );

    // Saved from anywhere: the proposals are in focus.
    s.keys(&[Key::ch('1')]);
    s.event(Event::Controlled(Outcome::DocumentSaved {
        kind: DocumentKind::ImportTasks,
        notice: "proposed 2 tasks".into(),
    }));
    assert_eq!(s.state.mode, Mode::Normal);
    assert_eq!(s.state.location.view, View::Tasks);
    assert_eq!(s.state.focus, Pane::Proposals);
}

#[test]
fn a_proposal_opens_its_decision_and_an_admitted_one_says_why_not() {
    let mut s = writable();
    s.state.focus = Pane::Proposals;
    s.event(Event::Data);
    let before = s.effects.len();
    s.keys(&[ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::Proposal {
            proposal: "aa110123456789abcdef".into(),
            id: "train/sort".into(),
        })]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    // The admitted one: its menu says why it is not decided again.
    s.keys(&[Key::ch('j')]);
    let menu = menu(&mut s);
    let open = menu
        .items
        .iter()
        .find(|i| i.action == MenuAction::Open)
        .unwrap();
    assert!(
        open.disabled
            .as_deref()
            .is_some_and(|why| why.contains("collections/vim.yaml:train/a")),
        "{open:?}"
    );
}

#[test]
fn variants_of_a_task_are_generated_from_a_form() {
    let mut s = writable();
    let before = s.effects.len();
    choose(&mut s, MenuAction::Vary);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::TaskVariants {
            task: "collections/vim.yaml:train/a".into(),
        })]
    );
}

#[test]
fn a_read_only_session_imports_and_decides_nothing() {
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('t')]);
    let before = s.effects.len();
    s.keys(&[Key::ch('I')]);
    s.state.focus = Pane::Proposals;
    s.event(Event::Data);
    s.keys(&[ENTER]);
    assert!(requests(&s, before).is_empty());
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("splinter tasks admit"));
}
