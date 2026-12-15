// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes as a
// form beside their file, without writing a pipeline, for its clients. If
// your team needs expertise in authoring tasks for agent training, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: a task is written from the workbench without a recipe. `T` (or
//! New task in a task's menu) opens its `splinter.task/v1` document as a
//! form beside its YAML, the task's id typed above it; every edit, the id's
//! included, is checked and the task written only once valid. A task
//! written as one file is edited into a new revision the same way; a Harbor
//! task folder says why it is not; a read-only session writes nothing.

use splinter_app::control::{Outcome, Request};
use splinter_app::document::{DocCheck, DocField, DocFocus, DocumentForm, DocumentKind};
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Key, KeyCode};
use splinter_app::menu::{Menu, MenuAction};
use splinter_app::model::Inventory;
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Event};

use crate::fixture::{Session, ENTER};
use crate::tasks::{task, with_tasks};

const TAB: Key = Key::plain(KeyCode::Tab);
const STARTER: &str =
    "schema: splinter.task/v1\nenvironment: environments/default.yaml\ninstruction: ''\n";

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

fn fields() -> Vec<DocField> {
    vec![
        DocField::new(&["instruction"], "text", "what the agent is asked", false),
        DocField::new(&["family"], "text", "the family", false),
    ]
}

fn last_check(s: &Session) -> (u64, DocumentKind, String) {
    s.effects
        .iter()
        .rev()
        .find_map(|e| match e {
            Effect::Control(Request::CheckDocument {
                kind,
                text,
                generation,
            }) => Some((*generation, kind.clone(), text.clone())),
            _ => None,
        })
        .expect("a check was asked for")
}

fn writable() -> Session {
    let mut s = Session::new(with_tasks());
    s.state.read_only = false;
    s.keys(&[Key::ch('t')]);
    s
}

fn open_menu(s: &mut Session) -> Menu {
    s.keys(&[Key::ch('m')]);
    match &s.state.mode {
        Mode::Menu(menu) => menu.clone(),
        other => panic!("no menu: {other:?}"),
    }
}

fn why(menu: &Menu, action: MenuAction) -> Option<String> {
    menu.items
        .iter()
        .find(|i| i.action == action)
        .unwrap_or_else(|| panic!("{action:?} in {menu:?}"))
        .disabled
        .clone()
}

#[test]
fn a_new_task_is_typed_as_a_form_and_written_once_valid() {
    let mut s = writable();
    let before = s.effects.len();
    s.keys(&[Key::ch('T')]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::NewTask(String::new()))]
    );
    s.event(Event::Controlled(Outcome::DocumentOpened {
        kind: DocumentKind::NewTask(String::new()),
        text: Ok(STARTER.into()),
        fields: fields(),
        origin: "collections/tasks.yaml".into(),
    }));
    assert_eq!(form(&s).focus, DocFocus::Name);

    // The id, typed: each change is checked with it.
    s.typed("train/001-hello");
    let (_, kind, _) = last_check(&s);
    assert_eq!(kind, DocumentKind::NewTask("train/001-hello".into()));
    s.keys(&[Key::plain(KeyCode::Backspace)]);
    s.typed("o");

    // A field, typed: the document holds it.
    s.keys(&[TAB, ENTER]);
    s.typed("Say hello.");
    s.keys(&[ENTER]);
    let (generation, kind, text) = last_check(&s);
    assert_eq!(kind, DocumentKind::NewTask("train/001-hello".into()));
    assert!(text.contains("instruction: Say hello."), "{text}");
    s.event(Event::Controlled(Outcome::DocumentChecked {
        generation,
        problems: Vec::new(),
        preview: vec!["writes tasks/train/001-hello.yaml".into()],
    }));
    assert!(matches!(form(&s).check, DocCheck::Valid(_)));

    let before = s.effects.len();
    s.keys(&[TAB, TAB, ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::SaveDocument {
            kind: DocumentKind::NewTask("train/001-hello".into()),
            text,
        }]
    );
    s.event(Event::Controlled(Outcome::DocumentSaved {
        kind: DocumentKind::NewTask("train/001-hello".into()),
        notice: "wrote the task train/001-hello".into(),
    }));
    assert_eq!(s.state.mode, Mode::Normal);
}

#[test]
fn a_task_written_as_one_file_is_edited_into_a_revision_and_a_folder_says_why_not() {
    let mut s = writable();
    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::NewTask), None);
    let folder = why(&menu, MenuAction::EditTask).expect("a Harbor task folder");
    assert!(folder.contains("Harbor task folder"), "{folder}");
    s.keys(&[Key::ch('q')]);

    // train/a written as one file.
    if let Slot::Ready(Inventory { tasks, .. }) = &mut s.model.inventory {
        tasks[0].manifest = Some("tasks/vim/train/a.yaml".into());
    }
    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::EditTask), None);
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::EditTask)
        .unwrap();
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    let before = s.effects.len();
    s.keys(&[ENTER]);
    let kind = DocumentKind::Task {
        collection: "collections/vim.yaml".into(),
        id: "train/a".into(),
        manifest: "tasks/vim/train/a.yaml".into(),
    };
    assert_eq!(requests(&s, before), [Request::OpenDocument(kind.clone())]);
    s.event(Event::Controlled(Outcome::DocumentOpened {
        kind: kind.clone(),
        text: Ok(STARTER.replace("''", "Old.")),
        fields: fields(),
        origin: "tasks/vim/train/a.yaml".into(),
    }));
    assert_eq!(form(&s).focus, DocFocus::Fields, "no id to type");
    s.keys(&[TAB]);
    assert_eq!(form(&s).focus, DocFocus::Document);
    s.keys(&[TAB, TAB]);
    assert_eq!(form(&s).focus, DocFocus::Fields, "Tab skips the id");
    let (generation, checked, text) = last_check(&s);
    assert_eq!(checked, kind);
    s.event(Event::Controlled(Outcome::DocumentChecked {
        generation,
        problems: Vec::new(),
        preview: Vec::new(),
    }));
    let before = s.effects.len();
    s.keys(&[TAB, TAB, ENTER]);
    assert_eq!(requests(&s, before), [Request::SaveDocument { kind, text }]);
}

#[test]
fn a_read_only_session_writes_no_task() {
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('t')]);
    let before = s.effects.len();
    s.keys(&[Key::ch('T')]);
    assert!(requests(&s, before).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("read-only"));
    let menu = open_menu(&mut s);
    assert!(why(&menu, MenuAction::NewTask)
        .unwrap()
        .starts_with("read-only session; `splinter tasks new"));
}

#[test]
fn a_task_just_written_is_selected_in_the_tasks_view_once_it_is_listed() {
    let mut s = writable();
    s.keys(&[Key::ch('1')]);
    assert_ne!(s.state.location.view, View::Tasks);
    let kind = DocumentKind::NewTask("vim:train/d".into());
    s.event(Event::Controlled(Outcome::DocumentSaved {
        kind,
        notice: "wrote the task train/d".into(),
    }));
    assert_eq!(s.state.location.view, View::Tasks);
    assert_eq!(s.state.focus, Pane::Tasks);
    // Not listed yet: the selection waits for it.
    if let Slot::Ready(Inventory { tasks, .. }) = &mut s.model.inventory {
        tasks.push(task("train/d", None, 0, 0));
    }
    s.event(Event::Data);
    assert_eq!(
        s.selected(Pane::Tasks),
        Some(RowId::Task("vim".into(), "train/d".into()))
    );
    // Once selected, it is the person's to move.
    s.keys(&[Key::ch('k')]);
    s.event(Event::Data);
    assert_eq!(
        s.selected(Pane::Tasks),
        Some(RowId::Task("vim".into(), "train/c".into()))
    );
}

#[test]
fn whatever_changes_the_tasks_reads_the_inventory_again_at_once() {
    let reread = |s: &Session, from: usize| {
        s.effects[from..].contains(&Effect::Reread(splinter_app::Subscription::Inventory))
    };
    for kind in [
        DocumentKind::NewTask("vim:train/d".into()),
        DocumentKind::Task {
            collection: "collections/vim.yaml".into(),
            id: "train/a".into(),
            manifest: "tasks/vim/train/a.yaml".into(),
        },
        DocumentKind::ImportTasks,
        DocumentKind::Proposal {
            proposal: "aa110123456789abcdef".into(),
            id: "train/sort".into(),
        },
    ] {
        let mut s = writable();
        s.keys(&[Key::ch('t')]);
        let before = s.effects.len();
        s.event(Event::Controlled(Outcome::DocumentSaved {
            kind: kind.clone(),
            notice: "saved".into(),
        }));
        assert!(reread(&s, before), "{kind:?}: {:?}", &s.effects[before..]);
    }
    // A save that changes no task reads nothing again.
    let mut s = writable();
    let before = s.effects.len();
    s.event(Event::Controlled(Outcome::DocumentSaved {
        kind: DocumentKind::ProjectConfig,
        notice: "saved".into(),
    }));
    assert!(!reread(&s, before));
}
