// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements operator tools where a definition is edited
// as a form beside its YAML and saved only once checked, for its clients. If
// your team needs expertise in operator interfaces for machine-learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A document form: keys by the part in focus, every edit checked by the
//! operation that owns the document, and the document saved once the check
//! of the current edit found no problem (never in a read-only session).

use std::time::Instant;

use super::{normal, NOTICE_FOR};
use crate::control::{Outcome, Request};
use crate::document::{DocCheck, DocFocus, DocumentForm, DocumentKind};
use crate::input::{Hit, Key, KeyCode, MouseAction};
use crate::state::{Mode, State};
use crate::value::Slot;
use crate::{Effect, Subscription};

/// Opens the form of `kind` and asks for its document.
pub(super) fn open(state: &mut State, kind: DocumentKind, effects: &mut Vec<Effect>) {
    state.mode = Mode::Document(Box::new(DocumentForm::new(kind.clone())));
    effects.push(Effect::Control(Request::OpenDocument(kind)));
}

/// Asks for the check of the form's current document.
fn check(form: &mut DocumentForm, effects: &mut Vec<Effect>) {
    let generation = form.touch();
    effects.push(Effect::Control(Request::CheckDocument {
        kind: form.kind.clone(),
        text: form.text(),
        generation,
    }));
}

/// The form's name changed: the document it writes is named anew and
/// checked again.
fn renamed(form: &mut DocumentForm, effects: &mut Vec<Effect>) {
    if let DocumentKind::NewTask(reference) = &mut form.kind {
        reference.clone_from(&form.name);
        check(form, effects);
    }
}

/// What came of the form's requests: a save is said and closes its form; a
/// read or a check is dropped when no form of its document is open or it
/// answers an older edit.
pub(super) fn outcome(
    state: &mut State,
    outcome: Outcome,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    // What was saved is said whether or not its form is still open.
    if let Outcome::DocumentSaved { kind, notice } = outcome {
        if matches!(&state.mode, Mode::Document(form) if form.kind == kind) {
            normal(state);
        }
        state.notify(notice, false, now + NOTICE_FOR);
        // A task or proposal just written is listed at once.
        if matches!(
            kind,
            DocumentKind::NewTask(_)
                | DocumentKind::Task { .. }
                | DocumentKind::ImportTasks
                | DocumentKind::Proposal { .. }
        ) {
            effects.push(Effect::Reread(Subscription::Inventory));
        }
        match &kind {
            DocumentKind::NewTask(reference) => super::tasks::show_written(state, reference),
            DocumentKind::ImportTasks => super::tasks::show_proposed(state),
            // A message written into a derived trajectory commits it:
            // what came before may no longer be undone.
            DocumentKind::Message { trial, .. } => state.undo.retain(|u| u.trial != **trial),
            // A change written from the conversation viewer ends its draft.
            DocumentKind::CurationDecision { proposal, .. }
                if state
                    .curation_draft
                    .as_ref()
                    .is_some_and(|d| d.proposal == *proposal) =>
            {
                state.curation_draft = None;
            }
            _ => {}
        }
        return;
    }
    let Mode::Document(form) = &mut state.mode else {
        return;
    };
    match outcome {
        // A new task's id may be typed before its document is read.
        Outcome::DocumentOpened {
            kind,
            text,
            fields,
            origin,
        } if kind == form.kind || (kind.named() && form.kind.named()) => {
            form.fields = Slot::Ready(fields);
            form.origin = origin;
            match text {
                Ok(text) => {
                    form.editor = crate::editor::TextEditor::new(&text);
                    check(form, effects);
                }
                Err(why) => form.check = DocCheck::Problems(vec![why]),
            }
        }
        Outcome::DocumentChecked {
            generation,
            problems,
            preview,
        } if generation == form.generation => {
            form.check = if problems.is_empty() {
                DocCheck::Valid(preview)
            } else {
                DocCheck::Problems(problems)
            };
        }
        _ => {}
    }
}

/// Saves the form's document when the check of its current edit is valid.
fn submit(state: &mut State, now: Instant, effects: &mut Vec<Effect>) {
    let Mode::Document(form) = &state.mode else {
        return;
    };
    let why = if state.read_only {
        Some(format!("read-only session; {}", form.kind.command()))
    } else {
        match &form.check {
            DocCheck::Valid(_) => None,
            DocCheck::Pending => Some("the document is still being checked".to_owned()),
            DocCheck::Problems(p) => Some(format!(
                "{} problem{} to fix first",
                p.len(),
                if p.len() == 1 { "" } else { "s" }
            )),
        }
    };
    match why {
        Some(why) => state.notify(why, true, now + NOTICE_FOR),
        None => effects.push(Effect::Control(Request::SaveDocument {
            kind: form.kind.clone(),
            text: form.text(),
        })),
    }
}

/// One key typed while a document form is open.
pub(super) fn key(state: &mut State, key: Key, now: Instant, effects: &mut Vec<Effect>) {
    let State {
        mode, clipboard, ..
    } = state;
    let Mode::Document(form) = mode else {
        return;
    };
    // Ctrl+C copies what the document has selected, and quits otherwise.
    if key.ctrl && key.code == KeyCode::Char('c') {
        match form.editor.selected_text() {
            Some(text) if form.focus == DocFocus::Document && form.editing.is_none() => {
                *clipboard = text;
            }
            _ => effects.push(Effect::Quit),
        }
        return;
    }
    // A field being typed into takes every key until it is put or dropped.
    if let Some(text) = &mut form.editing {
        match key.code {
            KeyCode::Esc => form.editing = None,
            KeyCode::Enter | KeyCode::Tab => {
                let text = std::mem::take(text);
                form.editing = None;
                if let Some(field) = form.selected_field().cloned() {
                    match form.bind(&field, &text) {
                        Ok(()) => check(form, effects),
                        Err(e) => state.notify(e, true, now + NOTICE_FOR),
                    }
                }
            }
            KeyCode::Backspace => {
                text.pop();
            }
            KeyCode::Char(c) if !key.ctrl && !key.alt => text.push(c),
            _ => {}
        }
        return;
    }
    match key.code {
        KeyCode::Esc => {
            normal(state);
            return;
        }
        KeyCode::Tab => {
            form.focus = form.focus.step(1, form.kind.named());
            return;
        }
        KeyCode::BackTab => {
            form.focus = form.focus.step(-1, form.kind.named());
            return;
        }
        _ => {}
    }
    // The name takes every character; each change is checked.
    if form.focus == DocFocus::Name {
        match key.code {
            KeyCode::Enter => form.focus = DocFocus::Fields,
            KeyCode::Backspace => {
                form.name.pop();
                renamed(form, effects);
            }
            KeyCode::Char(c) if !key.ctrl && !key.alt => {
                form.name.push(c);
                renamed(form, effects);
            }
            _ => {}
        }
        return;
    }
    let up = matches!(key.code, KeyCode::Up | KeyCode::Char('k'));
    let down = matches!(key.code, KeyCode::Down | KeyCode::Char('j'));
    match form.focus {
        DocFocus::Fields if up || down => {
            let count = form.fields.value().map_or(0, Vec::len);
            if count > 0 {
                let by = if down { 1 } else { count - 1 };
                form.field = (form.field + by) % count;
            }
        }
        DocFocus::Fields if key.code == KeyCode::Enter => {
            if let Some(field) = form.selected_field().cloned() {
                form.editing = Some(form.value_of(&field).unwrap_or_default());
            }
        }
        DocFocus::Document => {
            if super::form::editor_key(&mut form.editor, clipboard, key) {
                check(form, effects);
            }
        }
        DocFocus::Submit if key.code == KeyCode::Enter => submit(state, now, effects),
        _ => {}
    }
}

/// The mouse while a document form is open: a press in the document puts
/// the cursor there and gives the document the keys, a drag selects from
/// the press to the pointer.
pub(super) fn mouse(state: &mut State, action: MouseAction) {
    let Mode::Document(form) = &mut state.mode else {
        return;
    };
    if form.editing.is_some() {
        return;
    }
    match action {
        MouseAction::Click(Hit::Text { line, column })
        | MouseAction::DoubleClick(Hit::Text { line, column }) => {
            form.focus = DocFocus::Document;
            form.editor.place((line, column), false);
        }
        MouseAction::Drag(Hit::Text { line, column }) if form.focus == DocFocus::Document => {
            form.editor.place((line, column), true);
        }
        _ => {}
    }
}
