// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Keys, by mode: commands through the bindings table, text into a prompt,
//! scrolling in the help screen, choosing in a menu.

use std::time::Instant;

use splinter_sdk::review::Decision;

use super::{commands, control, document, form, menu, normal, NOTICE_FOR};
use crate::bindings::{resolve, Cmd, Resolution};
use crate::command::{self, Command};
use crate::control::{saved, CorrectionAsk, Request, ViewToSave};
use crate::filter;
use crate::ids::{Pane, RowId};
use crate::input::{Key, KeyCode};
use crate::model::RunId;
use crate::project;
use crate::state::{Mode, State};
use crate::{Effect, Model};

/// What a key did to a prompt's text.
enum Edit {
    Changed,
    Submit,
    Cancel,
    Unchanged,
}

fn edit(text: &mut String, key: Key) -> Edit {
    match key.code {
        KeyCode::Enter => Edit::Submit,
        KeyCode::Esc => Edit::Cancel,
        KeyCode::Char('c' | 'g') if key.ctrl => Edit::Cancel,
        KeyCode::Backspace if text.is_empty() => Edit::Cancel,
        KeyCode::Backspace => {
            text.pop();
            Edit::Changed
        }
        KeyCode::Char('u') if key.ctrl => {
            text.clear();
            Edit::Changed
        }
        KeyCode::Char(c) if !key.ctrl && !key.alt => {
            text.push(c);
            Edit::Changed
        }
        _ => Edit::Unchanged,
    }
}

pub(super) fn key(
    state: &mut State,
    model: &Model,
    key: Key,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match state.mode.clone() {
        Mode::Normal => match resolve(&state.pending, key) {
            Resolution::Cmd(cmd) => {
                state.pending.clear();
                commands::run(state, model, cmd, now, effects);
            }
            Resolution::Pending => state.pending.push(key),
            Resolution::Unbound => state.pending.clear(),
        },
        Mode::Search { mut text } => match edit(&mut text, key) {
            Edit::Changed => {
                commands::find(state, model, &text, true, false, now);
                state.mode = Mode::Search { text };
            }
            Edit::Submit => {
                state.search = (!text.is_empty()).then_some(text);
                normal(state);
            }
            Edit::Cancel => normal(state),
            Edit::Unchanged => {}
        },
        Mode::Filter {
            mut text,
            error,
            before,
        } => match edit(&mut text, key) {
            Edit::Changed => {
                let error = apply_filter(state, &text);
                state.mode = Mode::Filter {
                    text,
                    error,
                    before,
                };
            }
            Edit::Submit => normal(state),
            Edit::Cancel => {
                let focus = state.focus;
                state.pane_mut(focus).filter = before;
                normal(state);
            }
            Edit::Unchanged => {
                state.mode = Mode::Filter {
                    text,
                    error,
                    before,
                }
            }
        },
        Mode::Command { mut text } => match edit(&mut text, key) {
            Edit::Changed | Edit::Unchanged => state.mode = Mode::Command { text },
            Edit::Submit => {
                normal(state);
                match command::parse(&text) {
                    Ok(c) => execute(state, model, c, now, effects),
                    Err(e) => state.notify(e, true, now + NOTICE_FOR),
                }
            }
            Edit::Cancel => normal(state),
        },
        Mode::Help { scroll } => match resolve(&[], key) {
            Resolution::Cmd(Cmd::Down) => state.mode = Mode::Help { scroll: scroll + 1 },
            Resolution::Cmd(Cmd::Up) => {
                state.mode = Mode::Help {
                    scroll: scroll.saturating_sub(1),
                }
            }
            Resolution::Cmd(Cmd::HalfPageDown | Cmd::PageDown) => {
                state.mode = Mode::Help {
                    scroll: scroll + 10,
                };
            }
            Resolution::Cmd(Cmd::HalfPageUp | Cmd::PageUp) => {
                state.mode = Mode::Help {
                    scroll: scroll.saturating_sub(10),
                };
            }
            Resolution::Cmd(Cmd::ForceQuit) => effects.push(Effect::Quit),
            Resolution::Cmd(Cmd::Cancel | Cmd::Quit | Cmd::Help) => normal(state),
            _ => {}
        },
        Mode::Menu(mut open) => match resolve(&[], key) {
            Resolution::Cmd(Cmd::Down) => {
                open.step(1);
                state.mode = Mode::Menu(open);
            }
            Resolution::Cmd(Cmd::Up) => {
                open.step(-1);
                state.mode = Mode::Menu(open);
            }
            Resolution::Cmd(Cmd::Open) => menu::activate(state, model, open.selected, now, effects),
            Resolution::Cmd(Cmd::ForceQuit) => effects.push(Effect::Quit),
            Resolution::Cmd(Cmd::Cancel | Cmd::Quit | Cmd::Menu) => normal(state),
            _ => {}
        },
        Mode::Form(_) => form::key(state, model, key, now, effects),
        Mode::Document(_) => document::key(state, key, now, effects),
        Mode::Confirm(open) => match key.code {
            KeyCode::Char('y' | 'Y') | KeyCode::Enter => {
                control::confirm(state, model, open, now, effects);
            }
            KeyCode::Char('c') if key.ctrl => effects.push(Effect::Quit),
            KeyCode::Char('n' | 'N' | 'q') | KeyCode::Esc => normal(state),
            _ => {}
        },
        Mode::Note(mut note) => match edit(&mut note.text, key) {
            Edit::Changed | Edit::Unchanged => state.mode = Mode::Note(note),
            Edit::Submit => {
                normal(state);
                effects.push(Effect::Control(Request::Review {
                    run: note.run,
                    target: note.target,
                    decision: Decision::Note,
                    note: note.text,
                }));
            }
            Edit::Cancel => normal(state),
        },
        Mode::Reason(mut reason) => match edit(&mut reason.text, key) {
            Edit::Changed | Edit::Unchanged => state.mode = Mode::Reason(reason),
            Edit::Submit => super::refine::submit_reason(state, reason, now, effects),
            Edit::Cancel => normal(state),
        },
        Mode::Report(mut report) => match resolve(&[], key) {
            Resolution::Cmd(Cmd::Down) => {
                report.scroll += 1;
                state.mode = Mode::Report(report);
            }
            Resolution::Cmd(Cmd::Up) => {
                report.scroll = report.scroll.saturating_sub(1);
                state.mode = Mode::Report(report);
            }
            Resolution::Cmd(Cmd::ForceQuit) => effects.push(Effect::Quit),
            Resolution::Cmd(Cmd::Cancel | Cmd::Quit | Cmd::Open) => normal(state),
            _ => {}
        },
    }
}

/// Applies `text` as the focused pane's filter when it parses; the error
/// otherwise, with the filter in force left as it is.
fn apply_filter(state: &mut State, text: &str) -> Option<filter::FilterError> {
    let focus = state.focus;
    match filter::parse(text, project::fields(focus)) {
        Ok(_) => {
            // A new filter of the trajectories starts at their first page.
            if focus == crate::ids::Pane::Trajectories {
                state.trajectory_offset = 0;
            }
            let ps = state.pane_mut(focus);
            ps.filter = (!text.trim().is_empty()).then(|| text.to_owned());
            None
        }
        Err(e) => Some(e),
    }
}

/// Runs a command typed on the command line.
fn execute(state: &mut State, model: &Model, c: Command, now: Instant, effects: &mut Vec<Effect>) {
    match c {
        Command::Run(cmd) => commands::run(state, model, cmd, now, effects),
        Command::Sort { column, descending } => {
            commands::sort_by(state, &column, Some(descending), now)
        }
        Command::Filter(None) => {
            let focus = state.focus;
            state.pane_mut(focus).filter = None;
        }
        Command::Filter(Some(text)) => {
            if let Some(e) = apply_filter(state, &text) {
                state.notify(format!("filter {e}"), true, now + NOTICE_FOR);
            }
        }
        Command::Search(text) => {
            commands::find(state, model, &text, true, false, now);
            state.search = Some(text);
        }
        Command::Save(name) => save_view(state, name, now, effects),
        Command::Saved(None) => effects.push(Effect::Control(Request::ListViews)),
        Command::Saved(Some(name)) => effects.push(Effect::Control(Request::RunView { name })),
        Command::Campaign(read) => effects.push(Effect::Control(Request::Campaign(read))),
        // What a routed command does is not known before it is routed, so a
        // read-only session routes nothing.
        Command::Sentence(text) if state.read_only => state.notify(
            format!("read-only session; `splinter \"{text}\"` routes it"),
            false,
            now + NOTICE_FOR,
        ),
        Command::Sentence(text) => effects.push(Effect::Control(Request::Sentence { text })),
        Command::Dataset(file) => super::document::open(
            state,
            crate::document::DocumentKind::DatasetSpec {
                file,
                sources: Vec::new(),
            },
            effects,
        ),
        Command::Snapshots(id) => effects.push(Effect::Control(Request::Snapshots { id })),
        Command::ExportSnapshot { .. } if state.read_only => state.notify(
            "read-only session; `splinter dataset snapshot export ID --out DIR` exports it",
            false,
            now + NOTICE_FOR,
        ),
        Command::ExportSnapshot { id, out } => {
            effects.push(Effect::Control(Request::ExportSnapshot { id, out }));
        }
        Command::Record { id, split, line } => {
            effects.push(Effect::Control(Request::SnapshotRecord { id, split, line }));
        }
        Command::Release(cmd) => super::releases::run(state, model, cmd, now, effects),
        Command::Evaluate(capability) => {
            super::releases::evaluate(state, model, capability, now, effects)
        }
        Command::Steer(text) => super::attempts::steer(state, model, text, now, effects),
        Command::Counterfactual(cmd) => {
            super::counterfactual::command(state, model, cmd, now, effects);
        }
        Command::Compute => match state.location.run.clone() {
            Some(run) => effects.push(Effect::Control(Request::Compute { run })),
            None => state.notify("choose a run to read its compute", true, now + NOTICE_FOR),
        },
        Command::Correct {
            teacher,
            instruction,
            output_schema,
        } => correct(
            state,
            model,
            CorrectionAsk {
                run: RunId(String::new()),
                stage: String::new(),
                trials: Vec::new(),
                teacher,
                instruction,
                output_schema,
                out: String::new(),
            },
            now,
            effects,
        ),
    }
}

/// Saves the trials filter and sort in force as the project's view `name`.
fn save_view(state: &mut State, name: String, now: Instant, effects: &mut Vec<Effect>) {
    let (Some(run), Some(stage)) = (state.location.run.clone(), state.location.stage.clone())
    else {
        state.notify(
            "choose an attempt stage's trials to save",
            true,
            now + NOTICE_FOR,
        );
        return;
    };
    let trials = state.pane(Pane::Trials);
    let filter = match trials.filter.as_deref().map(saved::filter).transpose() {
        Ok(filter) => filter,
        Err(why) => {
            state.notify(why, true, now + NOTICE_FOR);
            return;
        }
    };
    effects.push(Effect::Control(Request::SaveView(Box::new(ViewToSave {
        name,
        run,
        stage,
        filter,
        sort: saved::sort(trials.sort.map(|s| (s.column, s.descending))),
    }))));
}

/// Asks for the marked trials of the stage in focus (else the selected
/// trial) to be corrected in a fork of their run, as `ask` (its teacher,
/// instruction and schema) says.
fn correct(
    state: &mut State,
    model: &Model,
    mut ask: CorrectionAsk,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if state.read_only {
        state.notify(
            "read-only session; `splinter derive corrections` corrects trials",
            true,
            now + NOTICE_FOR,
        );
        return;
    }
    let (Some(run), Some(stage)) = (state.location.run.clone(), state.location.stage.clone())
    else {
        state.notify(
            "choose an attempt stage's trials to correct",
            true,
            now + NOTICE_FOR,
        );
        return;
    };
    let mut trials: Vec<_> = state
        .marked_trials
        .iter()
        .filter(|t| t.run == run && t.stage == stage)
        .cloned()
        .collect();
    if let (true, Some(RowId::Trial(key))) = (trials.is_empty(), state.pane(Pane::Trials).selected)
    {
        trials.push(key);
    }
    if trials.is_empty() {
        state.notify("mark the trials to correct with c", true, now + NOTICE_FOR);
        return;
    }
    ask.out = control::free_name(model, &format!("{}-corrected", run.0));
    ask.run = run;
    ask.stage = stage;
    ask.trials = trials;
    effects.push(Effect::Control(Request::Correct(Box::new(ask))));
}
