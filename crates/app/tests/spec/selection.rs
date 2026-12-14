// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: a selection is held by identity while rows change under it; a
//! filter applies as it is typed and says where it is wrong; sorting keeps
//! unmeasured values last; scrolling keeps the selection on screen.

use proptest::prelude::*;
use splinter_app::geometry;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Key, KeyCode};
use splinter_app::project;
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::Event;

use crate::fixture::{key, model, run_id, trial, trials, Session, ENTER, ESC, STAGE};

fn to_trials(s: &mut Session) {
    s.keys(&[Key::ch('l'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Trials);
}

fn set_trials(s: &mut Session, rows: Vec<splinter_app::model::TrialRow>) {
    s.model
        .trials
        .insert((run_id(), STAGE.into()), Slot::Ready(rows));
    s.event(Event::Data);
}

#[test]
fn the_selection_follows_its_row_when_rows_arrive_before_it() {
    let mut s = Session::new(model());
    to_trials(&mut s);
    s.keys(&[Key::ch('j'), Key::ch('j')]);
    let chosen = RowId::Trial(key("train/b", 0));
    assert_eq!(s.selected(Pane::Trials), Some(chosen.clone()));
    let mut rows = trials();
    rows.insert(0, trial("train/0-new", 0, Some(1.0)));
    rows.insert(0, trial("train/0-newer", 0, Some(1.0)));
    set_trials(&mut s, rows);
    assert_eq!(s.selected(Pane::Trials), Some(chosen));
    assert_eq!(s.state.pane(Pane::Trials).index, 4);
}

#[test]
fn when_the_selected_row_goes_away_the_selection_stays_where_it_was() {
    let mut s = Session::new(model());
    to_trials(&mut s);
    s.keys(&[Key::ch('j'), Key::ch('j')]);
    let rows: Vec<_> = trials()
        .into_iter()
        .filter(|t| t.key != key("train/b", 0))
        .collect();
    set_trials(&mut s, rows);
    assert_eq!(
        s.selected(Pane::Trials),
        Some(RowId::Trial(key("train/b", 1)))
    );
    set_trials(&mut s, Vec::new());
    assert_eq!(s.selected(Pane::Trials), None);
}

#[test]
fn a_filter_applies_as_it_parses_shows_where_it_is_wrong_and_esc_restores_the_last() {
    let mut s = Session::new(model());
    to_trials(&mut s);
    let shown = |s: &Session| project::row_ids(&s.state, &s.model, Pane::Trials).len();
    s.keys(&[Key::ch('f')]);
    s.typed("passed:yes");
    assert_eq!(shown(&s), 2);
    s.keys(&[ENTER]);
    assert_eq!(s.state.mode, Mode::Normal);
    // A second filter typed wrong keeps the first in force, with the error.
    s.keys(&[Key::ch('f')]);
    for _ in 0.."passed:yes".len() {
        s.keys(&[Key::plain(KeyCode::Backspace)]);
    }
    s.typed("reward>");
    match &s.state.mode {
        Mode::Filter { error: Some(e), .. } => assert!(e.message.contains("value"), "{e:?}"),
        other => panic!("{other:?}"),
    }
    s.typed("0.4");
    // The ungraded trial satisfies no comparison.
    assert_eq!(shown(&s), 3);
    s.keys(&[ESC]);
    assert_eq!(
        s.state.pane(Pane::Trials).filter.as_deref(),
        Some("passed:yes")
    );
    assert_eq!(shown(&s), 2);
    s.keys(&[Key::ch('F')]);
    assert_eq!(shown(&s), 5);
}

#[test]
fn sorting_keeps_unmeasured_values_last_in_both_directions() {
    let mut s = Session::new(model());
    to_trials(&mut s);
    s.keys(&[Key::ch(':')]);
    s.typed("sort reward");
    s.keys(&[ENTER]);
    let order = |s: &Session| project::row_ids(&s.state, &s.model, Pane::Trials);
    assert_eq!(order(&s).last(), Some(&RowId::Trial(key("train/b", 1))));
    assert_eq!(order(&s).first(), Some(&RowId::Trial(key("train/a", 1))));
    s.keys(&[Key::ch('O')]);
    assert_eq!(order(&s).last(), Some(&RowId::Trial(key("train/b", 1))));
    assert_eq!(order(&s).first(), Some(&RowId::Trial(key("train/a", 0))));
}

#[derive(Clone, Debug)]
enum Op {
    Key(char),
    Ctrl(char),
    Rows(usize),
    Height(u16),
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        prop::sample::select(vec!['j', 'k', 'G']).prop_map(Op::Key),
        prop::sample::select(vec!['d', 'u', 'f', 'b']).prop_map(Op::Ctrl),
        (0usize..60).prop_map(Op::Rows),
        (10u16..50).prop_map(Op::Height),
    ]
}

proptest! {
    #[test]
    fn the_selection_is_always_a_drawn_row_and_on_screen(ops in prop::collection::vec(op(), 1..60)) {
        let mut s = Session::new(model());
        to_trials(&mut s);
        for op in ops {
            match op {
                Op::Key(c) => s.keys(&[Key::ch(c)]),
                Op::Ctrl(c) => s.keys(&[Key::ctrl(c)]),
                Op::Rows(n) => set_trials(&mut s, (0..n as u32).map(|i| trial("t", i, Some(1.0))).collect()),
                Op::Height(h) => s.event(Event::Resize { width: 100, height: h }),
            }
            let rows = project::row_ids(&s.state, &s.model, Pane::Trials);
            let pane = s.state.pane(Pane::Trials);
            let area = geometry::pane_area(View::Trials, Pane::Trials, s.state.size, |id| s.state.split(id)).unwrap();
            let page = usize::from(geometry::rows_area(Pane::Trials, area).height).max(1);
            match &pane.selected {
                None => prop_assert!(rows.is_empty()),
                Some(row) => {
                    prop_assert_eq!(rows.get(pane.index), Some(row));
                    prop_assert!(pane.offset <= pane.index && pane.index < pane.offset + page);
                }
            }
        }
    }
}

#[test]
fn a_key_acts_on_the_rows_drawn_before_the_data_is_reduced() {
    let mut s = Session::new(crate::tasks::with_tasks());
    s.state.read_only = false;
    s.keys(&[Key::ch('t')]);
    let mut tasks = Vec::new();
    if let Slot::Ready(i) = &mut s.model.inventory {
        tasks = std::mem::take(&mut i.tasks);
    }
    s.event(Event::Data);
    assert_eq!(s.selected(Pane::Tasks), None);
    // The inventory is read again and drawn; a key comes before the next
    // reduction of the data, and acts on the task drawn.
    if let Slot::Ready(i) = &mut s.model.inventory {
        i.tasks = tasks;
    }
    let before = s.effects.len();
    s.keys(&[Key::ch('R')]);
    assert!(
        s.effects[before..].iter().any(|e| matches!(
            e,
            splinter_app::Effect::Control(splinter_app::control::Request::OpenDocument(
                splinter_app::document::DocumentKind::TaskRun { .. }
            ))
        )),
        "{:?}",
        s.state.notice
    );
}
