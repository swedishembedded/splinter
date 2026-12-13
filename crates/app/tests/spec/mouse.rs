// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the mouse does what the keys do, on what the frame drew: a click
//! selects, a double click opens, a header click sorts and a second one
//! reverses, a right click lists the selection's actions (those the
//! workbench cannot perform disabled, with why), a dragged splitter is kept
//! as a fraction and a double click puts it back, the wheel scrolls the
//! pane under the pointer.

use splinter_app::ids::{Pane, RowId, SplitId, View};
use splinter_app::input::{Hit, Key, MouseAction};
use splinter_app::menu::MenuAction;
use splinter_app::state::{Mode, Sort};

use crate::fixture::{key, model, Session, ENTER, ESC, STAGE};

fn row(pane: Pane, row: RowId) -> Hit {
    Hit::Row { pane, row }
}

#[test]
fn a_click_selects_and_a_double_click_opens_exactly_as_the_keys_do() {
    let mut keys = Session::new(model());
    keys.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
    ]);

    let mut mouse = Session::new(model());
    mouse.mouse(MouseAction::Click(row(
        Pane::Stages,
        RowId::Stage(STAGE.into()),
    )));
    mouse.mouse(MouseAction::DoubleClick(row(
        Pane::Stages,
        RowId::Stage(STAGE.into()),
    )));
    assert_eq!(mouse.state.view(), View::Trials);
    let third = row(Pane::Trials, RowId::Trial(key("train/b", 0)));
    mouse.mouse(MouseAction::Click(third.clone()));
    mouse.mouse(MouseAction::DoubleClick(third));

    assert_eq!(mouse.state.location, keys.state.location);
    for pane in [Pane::Runs, Pane::Stages, Pane::Trials] {
        assert_eq!(mouse.state.panes, keys.state.panes, "{pane:?}");
    }
    // A click on a tab is the view's key.
    mouse.mouse(MouseAction::Click(Hit::Tab(View::Runs)));
    keys.keys(&[Key::ch('1')]);
    assert_eq!(mouse.state.location, keys.state.location);
}

#[test]
fn a_header_click_sorts_by_its_column_and_a_second_click_reverses() {
    let mut s = Session::new(model());
    s.keys(&[Key::ch('l'), Key::ch('j'), ENTER]);
    let header = Hit::Header {
        pane: Pane::Trials,
        column: "reward",
    };
    s.mouse(MouseAction::Click(header.clone()));
    assert_eq!(
        s.state.pane(Pane::Trials).sort,
        Some(Sort {
            column: "reward",
            descending: false
        })
    );
    s.mouse(MouseAction::Click(header));
    assert_eq!(
        s.state.pane(Pane::Trials).sort,
        Some(Sort {
            column: "reward",
            descending: true
        })
    );
}

#[test]
fn a_right_click_lists_the_actions_and_says_why_one_cannot_be_done() {
    let mut s = Session::new(model());
    s.mouse(MouseAction::RightClick(row(
        Pane::Runs,
        RowId::Run(crate::fixture::run_id()),
    )));
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("{:?}", s.state.mode)
    };
    let resume = menu
        .items
        .iter()
        .find(|i| i.action == MenuAction::Resume)
        .unwrap();
    let why = resume.disabled.as_deref().unwrap();
    assert!(
        why.contains("read-only") && why.contains("splinter resume runs/alpha"),
        "{why}"
    );
    // A disabled item says why instead of acting.
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::Resume)
        .unwrap();
    s.mouse(MouseAction::Click(Hit::MenuItem(at)));
    assert_eq!(s.state.mode, Mode::Normal);
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("splinter resume"));
    // An enabled one acts: the events of the run.
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!()
    };
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::ShowEvents)
        .unwrap();
    s.mouse(MouseAction::Click(Hit::MenuItem(at)));
    assert_eq!(s.state.view(), View::Events);
    // A press outside a menu closes it.
    s.keys(&[Key::ch('1'), Key::ch('m')]);
    s.mouse(MouseAction::Dismiss);
    assert_eq!(s.state.mode, Mode::Normal);
    s.keys(&[Key::ch('m'), ESC]);
    assert_eq!(s.state.mode, Mode::Normal);
}

#[test]
fn a_dragged_splitter_is_kept_as_a_fraction_and_a_double_click_resets_it() {
    let mut s = Session::new(model());
    s.mouse(MouseAction::Resize {
        split: SplitId::Runs,
        permille: 620,
    });
    assert_eq!(s.state.split(SplitId::Runs), 620);
    // Kept away from the edges.
    s.mouse(MouseAction::Resize {
        split: SplitId::Runs,
        permille: 990,
    });
    assert_eq!(s.state.split(SplitId::Runs), 900);
    s.mouse(MouseAction::ResetSplit(SplitId::Runs));
    assert_eq!(
        s.state.split(SplitId::Runs),
        SplitId::Runs.default_permille()
    );
}

#[test]
fn the_wheel_scrolls_the_pane_under_the_pointer_and_drags_the_selection_along() {
    let mut s = Session::new(model());
    s.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
    ]);
    assert_eq!(s.state.view(), View::Conversation);
    s.event(splinter_app::Event::Resize {
        width: 40,
        height: 10,
    });
    let before = s.state.pane(Pane::Conversation).offset;
    s.mouse(MouseAction::Scroll {
        pane: Some(Pane::Conversation),
        lines: 3,
    });
    let after = s.state.pane(Pane::Conversation);
    assert_eq!(after.offset, before + 3);
    assert!(matches!(after.selected, Some(RowId::Step(_))));
}
