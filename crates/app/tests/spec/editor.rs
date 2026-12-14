// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment launchers where a form and the
// file it writes are one value, edited as comfortably as any text, for its
// clients. If your team needs expertise in operator interfaces for
// machine-learning pipelines, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec: the new-run form's bindings document is edited as text with an
//! undo and a redo of every edit (a field's edit included), a selection
//! made with shifted keys or by dragging the mouse over the document, and
//! cut, copy and paste through the workbench's own clipboard; each change
//! is checked as any edit is, and a stray Ctrl+C with nothing selected
//! still quits.

use splinter_app::control::{Outcome, RecipeEntry, Request};
use splinter_app::form::{BindingField, FieldKind, FormFocus, RunForm};
use splinter_app::input::{Hit, Key, KeyCode, MouseAction};
use splinter_app::state::Mode;
use splinter_app::{Effect, Event};

use crate::fixture::{self, Session, ENTER};

const TAB: Key = Key::plain(KeyCode::Tab);
const DOCUMENT: &str = "schema: splinter.bindings/v1\nparams: { attempts: 3 }\n";

fn form(s: &Session) -> &RunForm {
    match &s.state.mode {
        Mode::Form(form) => form,
        other => panic!("no form: {other:?}"),
    }
}

/// The form open on one recipe whose document is [`DOCUMENT`], the
/// document in focus.
fn opened() -> Session {
    let mut s = Session::new(fixture::model());
    s.state.read_only = false;
    s.keys(&[Key::ch('+')]);
    s.event(Event::Controlled(Outcome::Recipes(Ok(vec![RecipeEntry {
        path: "recipes/vim.yaml".into(),
        name: Some("vim".into()),
    }]))));
    s.event(Event::Controlled(Outcome::Described {
        recipe: "recipes/vim.yaml".into(),
        fields: Ok(vec![BindingField {
            kind: FieldKind::Param,
            name: "attempts".into(),
            type_name: "integer".into(),
            default: None,
            required: true,
            description: None,
            allowed: Vec::new(),
            used_by: Vec::new(),
        }]),
        bindings: DOCUMENT.into(),
    }));
    s.keys(&[TAB, TAB]);
    assert_eq!(form(&s).focus, FormFocus::Document);
    s
}

/// The bindings of the last check asked for since `from`.
fn checked(s: &Session, from: usize) -> Option<String> {
    s.effects[from..].iter().rev().find_map(|e| match e {
        Effect::Control(Request::Check { bindings, .. }) => Some(bindings.clone()),
        _ => None,
    })
}

#[test]
fn every_edit_is_undone_and_redone_and_checked_again() {
    let mut s = opened();
    let original = form(&s).text();
    assert_eq!(original, DOCUMENT);

    // A word typed is one edit.
    s.keys(&[Key::plain(KeyCode::End)]);
    s.typed(" #note");
    let typed = form(&s).text();
    assert!(
        typed.starts_with("schema: splinter.bindings/v1 #note\n"),
        "{typed}"
    );
    let at = s.effects.len();
    s.keys(&[Key::ctrl('z')]);
    assert_eq!(
        form(&s).text(),
        "schema: splinter.bindings/v1 \nparams: { attempts: 3 }\n"
    );
    assert_eq!(checked(&s, at).as_deref(), Some(form(&s).text().as_str()));
    s.keys(&[Key::ctrl('z')]);
    assert_eq!(form(&s).text(), original);
    s.keys(&[Key::ctrl('z')]);
    assert_eq!(form(&s).text(), original, "nothing older to undo");
    s.keys(&[Key::ctrl('y'), Key::ctrl('y')]);
    assert_eq!(form(&s).text(), typed);
    s.keys(&[Key::ctrl('y')]);
    assert_eq!(form(&s).text(), typed, "nothing newer to redo");

    // A new edit after an undo leaves nothing to redo.
    s.keys(&[Key::ctrl('z'), ENTER, Key::ctrl('y')]);
    assert_eq!(form(&s).document()[1], "");
    s.keys(&[Key::ctrl('z')]);
    assert_eq!(
        form(&s).text(),
        "schema: splinter.bindings/v1 \nparams: { attempts: 3 }\n"
    );

    // A field's edit rewrites the document and is undone like a typed one.
    s.keys(&[Key::plain(KeyCode::BackTab), ENTER]);
    s.keys(&[Key::plain(KeyCode::Backspace)]);
    s.typed("5");
    s.keys(&[ENTER, TAB]);
    assert!(
        form(&s).text().contains("attempts: 5"),
        "{}",
        form(&s).text()
    );
    s.keys(&[Key::ctrl('z')]);
    assert!(
        form(&s).text().contains("attempts: 3"),
        "{}",
        form(&s).text()
    );
}

#[test]
fn a_selection_is_made_by_keys_or_mouse_and_cut_copied_and_pasted() {
    let mut s = opened();
    // The second line selected with shifted keys and cut.
    s.keys(&[
        Key::plain(KeyCode::Down),
        Key::plain(KeyCode::Home),
        Key::shift(KeyCode::End),
    ]);
    assert_eq!(
        form(&s).selected_text().as_deref(),
        Some("params: { attempts: 3 }")
    );
    s.keys(&[Key::ctrl('x')]);
    assert_eq!(form(&s).text(), "schema: splinter.bindings/v1\n\n");
    assert_eq!(s.state.clipboard, "params: { attempts: 3 }");

    // Pasted back twice, on two lines.
    s.keys(&[Key::ctrl('v'), ENTER, Key::ctrl('v')]);
    assert_eq!(
        form(&s).text(),
        "schema: splinter.bindings/v1\nparams: { attempts: 3 }\nparams: { attempts: 3 }\n"
    );

    // Typing over a selection replaces it.
    s.keys(&[
        Key::plain(KeyCode::Left),
        Key::plain(KeyCode::Left),
        Key::shift(KeyCode::Left),
    ]);
    assert_eq!(form(&s).selected_text().as_deref(), Some("3"));
    s.typed("7");
    assert!(form(&s).text().ends_with("params: { attempts: 7 }\n"));

    // Dragged over with the mouse, copied: Ctrl+C copies rather than quits.
    s.mouse(MouseAction::Click(Hit::Text { line: 0, column: 0 }));
    s.mouse(MouseAction::Drag(Hit::Text { line: 0, column: 6 }));
    assert_eq!(form(&s).selected_text().as_deref(), Some("schema"));
    let at = s.effects.len();
    s.keys(&[Key::ctrl('c')]);
    assert_eq!(s.state.clipboard, "schema");
    assert!(!s.effects[at..].contains(&Effect::Quit));
    assert!(matches!(s.state.mode, Mode::Form(_)));

    // A selection over lines, deleted whole and brought back by undo.
    s.mouse(MouseAction::Click(Hit::Text { line: 0, column: 8 }));
    s.mouse(MouseAction::Drag(Hit::Text { line: 2, column: 6 }));
    assert_eq!(
        form(&s).selected_text().as_deref(),
        Some("splinter.bindings/v1\nparams: { attempts: 3 }\nparams")
    );
    let before = form(&s).text();
    s.keys(&[Key::plain(KeyCode::Backspace)]);
    assert_eq!(form(&s).text(), "schema: : { attempts: 7 }\n");
    s.keys(&[Key::ctrl('z')]);
    assert_eq!(form(&s).text(), before);

    // Everything selected; with nothing selected Ctrl+C still quits.
    s.keys(&[Key::ctrl('a')]);
    assert_eq!(form(&s).selected_text().as_deref(), Some(before.trim_end()));
    s.keys(&[Key::plain(KeyCode::Right)]);
    assert_eq!(form(&s).selected_text(), None);
    s.keys(&[Key::ctrl('c')]);
    assert_eq!(s.effects.last(), Some(&Effect::Quit));
}
