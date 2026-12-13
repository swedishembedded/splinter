// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: a conversation reads as a chat whose tool calls fold and unfold,
//! or as each step recorded, JSON or YAML; it is wrapped to the pane and
//! no line is wider than it; a conversation still being read says so.

use std::collections::BTreeSet;

use proptest::prelude::*;
use splinter_app::ids::{Pane, View};
use splinter_app::input::Key;
use splinter_app::model::Conversation;
use splinter_app::project::conversation::{lines, wrap, LineKind};
use splinter_app::state::RawMode;
use unicode_width::UnicodeWidthStr;

use crate::fixture::{conversation, key, model, Session, ENTER};

fn open(s: &mut Session) {
    s.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
    ]);
    assert_eq!(s.state.view(), View::Conversation);
}

fn calls(s: &Session) -> Vec<bool> {
    let c = s.model.conversations.get(&key("train/b", 0));
    let ps = s.state.pane(Pane::Conversation);
    lines(c, s.state.raw, &ps.unfolded, 80)
        .into_iter()
        .filter_map(|l| match l.kind {
            LineKind::Call { unfolded, .. } => Some(unfolded),
            _ => None,
        })
        .collect()
}

#[test]
fn tool_calls_fold_and_unfold_and_the_steps_read_as_json_or_yaml() {
    let mut s = Session::new(model());
    open(&mut s);
    assert_eq!(calls(&s), [false, false, false]);
    s.keys(&[Key::ch('j'), Key::ch(' ')]);
    assert_eq!(calls(&s), [true, false, false]);
    s.keys(&[Key::ch('z'), Key::ch('R')]);
    assert_eq!(calls(&s), [true, true, true]);
    s.keys(&[Key::ch('z'), Key::ch('M')]);
    assert_eq!(calls(&s), [false, false, false]);
    s.keys(&[Key::ch('r')]);
    assert_eq!(s.state.raw, RawMode::Json);
    let c = s.model.conversations.get(&key("train/b", 0));
    let text: Vec<String> = lines(c, s.state.raw, &BTreeSet::new(), 80)
        .into_iter()
        .map(|l| l.text)
        .collect();
    assert!(
        text.iter().any(|t| t.contains("\"step_id\": \"2\"")),
        "{text:?}"
    );
    s.keys(&[Key::ch('r')]);
    assert_eq!(s.state.raw, RawMode::Yaml);
    s.keys(&[Key::ch('r')]);
    assert_eq!(s.state.raw, RawMode::Chat);
}

#[test]
fn a_conversation_being_read_says_how_far_it_is() {
    let mut partial = conversation(2);
    partial.total = Some(9);
    let text: Vec<String> = lines(Some(&partial), RawMode::Chat, &BTreeSet::new(), 60)
        .into_iter()
        .map(|l| l.text)
        .collect();
    assert!(
        text.last().unwrap().contains("2 of 9 steps read"),
        "{text:?}"
    );
    let none: Option<&Conversation> = None;
    assert!(lines(none, RawMode::Chat, &BTreeSet::new(), 60)[0]
        .text
        .contains("reading"));
}

proptest! {
    #[test]
    fn no_wrapped_line_is_wider_than_the_pane(text in "[a-z \u{4e00}-\u{4e09}]{0,200}", width in 1usize..40) {
        for line in wrap(&text, width) {
            prop_assert!(line.width() <= width, "{line:?} at {width}");
        }
    }
}
