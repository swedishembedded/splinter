// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The new-run form: keys by the part in focus, every edit of the bindings
//! document checked as `splinter validate` checks it, and the run started
//! (or forked) once the check of the current edit says it is valid.

use std::time::Instant;

use super::{control, normal, NOTICE_FOR};
use crate::control::{Launch, Outcome, Request};
use crate::form::{Check, FormFocus, Purpose, RunForm};
use crate::input::{Key, KeyCode};
use crate::model::Model;
use crate::state::{Mode, State};
use crate::value::Slot;
use crate::Effect;

/// Asks for the check of the form's current document.
fn check(form: &mut RunForm, effects: &mut Vec<Effect>) {
    let generation = form.touch();
    if let Some(recipe) = form.chosen() {
        effects.push(Effect::Control(Request::Check {
            recipe: recipe.path.clone(),
            bindings: form.text(),
            generation,
        }));
    }
}

/// Asks what the chosen recipe leaves to its runner; the default run
/// directory follows the recipe until one is typed.
fn describe(form: &mut RunForm, model: &Model, effects: &mut Vec<Effect>) {
    form.fields = Slot::Pending;
    form.field = 0;
    form.touch();
    let Some(recipe) = form.chosen().cloned() else {
        return;
    };
    if !form.out_typed && form.purpose == Purpose::New {
        let stem = recipe
            .path
            .rsplit('/')
            .next()
            .unwrap_or(&recipe.path)
            .trim_end_matches(".yaml")
            .trim_end_matches(".yml")
            .replace([':', '@'], "-");
        form.out = control::free_name(model, &format!("runs/{stem}"));
    }
    effects.push(Effect::Control(Request::Describe {
        recipe: recipe.path,
    }));
}

/// What came of the form's requests; dropped when no form is open or it
/// answers an older edit.
pub(super) fn outcome(
    state: &mut State,
    model: &Model,
    outcome: Outcome,
    effects: &mut Vec<Effect>,
) {
    let Mode::Form(form) = &mut state.mode else {
        return;
    };
    match outcome {
        Outcome::Recipes(listed) => {
            form.recipes = Slot::Pending.after(listed);
            if let Purpose::Fork(from) = &form.purpose {
                let name = model
                    .runs
                    .value()
                    .and_then(|runs| runs.iter().find(|r| &r.id == from))
                    .and_then(|r| r.recipe.value().cloned());
                if let (Some(name), Some(recipes)) = (name, form.recipes.value()) {
                    form.recipe = recipes
                        .iter()
                        .position(|r| r.name.as_deref() == Some(name.as_str()))
                        .unwrap_or(0);
                }
            }
            describe(form, model, effects);
        }
        Outcome::Described {
            recipe,
            fields,
            bindings,
        } => {
            if form.chosen().is_some_and(|r| r.path == recipe) {
                form.fields = Slot::Pending.after(fields);
                if form.document.is_empty() {
                    form.set_text(&bindings);
                }
                check(form, effects);
            }
        }
        Outcome::Checked {
            generation,
            problems,
            plan,
        } if generation == form.generation => {
            form.check = if problems.is_empty() {
                Check::Valid(plan)
            } else {
                Check::Problems(problems)
            };
        }
        _ => {}
    }
}

/// Starts the form's run when the check of its current edit is valid.
fn start(state: &mut State, now: Instant, effects: &mut Vec<Effect>) {
    let Mode::Form(form) = &state.mode else {
        return;
    };
    let why = match &form.check {
        Check::Valid(_) => None,
        Check::Pending => Some("the bindings are still being checked".to_owned()),
        Check::Problems(p) => Some(format!(
            "{} problem{} to fix first",
            p.len(),
            if p.len() == 1 { "" } else { "s" }
        )),
    };
    let recipe = form.chosen().map(|r| r.path.clone());
    match (why, recipe) {
        (Some(why), _) => state.notify(why, true, now + NOTICE_FOR),
        (None, None) => state.notify("choose a recipe", true, now + NOTICE_FOR),
        (None, Some(recipe)) => {
            let launch = Launch {
                recipe,
                bindings: form.text(),
                out: form.out.trim().to_owned(),
                save: form.save.then(|| form.save_path()).flatten(),
            };
            effects.push(Effect::Control(match &form.purpose {
                Purpose::New => Request::Start(launch),
                Purpose::Fork(from) => Request::Fork {
                    from: from.clone(),
                    launch,
                },
            }));
        }
    }
}

/// One key typed while the form is open.
pub(super) fn key(
    state: &mut State,
    model: &Model,
    key: Key,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if key.ctrl && key.code == KeyCode::Char('c') {
        effects.push(Effect::Quit);
        return;
    }
    let Mode::Form(form) = &mut state.mode else {
        return;
    };
    // A field being typed into takes every key until it is put or dropped.
    if let Some(text) = &mut form.editing {
        match key.code {
            KeyCode::Esc => form.editing = None,
            KeyCode::Enter | KeyCode::Tab => {
                let text = std::mem::take(text);
                form.editing = None;
                let field = form.fields.value().and_then(|f| f.get(form.field)).cloned();
                if let Some(field) = field {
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
            form.focus = form.focus.step(1);
            return;
        }
        KeyCode::BackTab => {
            form.focus = form.focus.step(-1);
            return;
        }
        _ => {}
    }
    let up = matches!(key.code, KeyCode::Up | KeyCode::Char('k'));
    let down = matches!(key.code, KeyCode::Down | KeyCode::Char('j'));
    match form.focus {
        FormFocus::Recipe if up || down => {
            let count = form.recipes.value().map_or(0, Vec::len);
            if count > 0 {
                let by = if down { 1 } else { count - 1 };
                form.recipe = (form.recipe + by) % count;
                describe(form, model, effects);
            }
        }
        FormFocus::Fields if up || down => {
            let count = form.fields.value().map_or(0, Vec::len);
            if count > 0 {
                let by = if down { 1 } else { count - 1 };
                form.field = (form.field + by) % count;
            }
        }
        FormFocus::Fields if key.code == KeyCode::Enter => {
            let field = form.fields.value().and_then(|f| f.get(form.field)).cloned();
            if let Some(field) = field {
                form.editing = Some(form.value_of(&field).unwrap_or_default());
            }
        }
        FormFocus::Document => {
            let moved = match key.code {
                KeyCode::Up => Some((-1, 0)),
                KeyCode::Down => Some((1, 0)),
                KeyCode::Left => Some((0, -1)),
                KeyCode::Right => Some((0, 1)),
                KeyCode::Home => Some((0, isize::MIN / 2)),
                KeyCode::End => Some((0, isize::MAX / 2)),
                _ => None,
            };
            let changed = match (moved, key.code) {
                (Some((lines, chars)), _) => {
                    form.move_cursor(lines, chars);
                    false
                }
                (None, KeyCode::Enter) => {
                    form.newline();
                    true
                }
                (None, KeyCode::Backspace) => {
                    form.backspace();
                    true
                }
                (None, KeyCode::Char(c)) if !key.ctrl && !key.alt => {
                    form.insert(c);
                    true
                }
                _ => false,
            };
            if changed {
                check(form, effects);
            }
        }
        FormFocus::Out => match key.code {
            KeyCode::Backspace => {
                form.out.pop();
                form.out_typed = true;
            }
            KeyCode::Char(c) if !key.ctrl && !key.alt => {
                form.out.push(c);
                form.out_typed = true;
            }
            KeyCode::Enter => form.focus = FormFocus::Start,
            _ => {}
        },
        FormFocus::Save if matches!(key.code, KeyCode::Char(' ') | KeyCode::Enter) => {
            form.save = !form.save;
        }
        FormFocus::Start if key.code == KeyCode::Enter => start(state, now, effects),
        _ => {}
    }
}
