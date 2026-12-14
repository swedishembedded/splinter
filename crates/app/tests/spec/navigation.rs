// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: a person goes from a run to a stage's trials to a trial's
//! conversation and back, each location found as it was left; the reads
//! running are exactly those of what is on screen; every key the help
//! screen lists does what it says.

use splinter_app::bindings::{help_sections, hints, resolve, Resolution, BINDINGS};
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::{Effect, Subscription};

use crate::fixture::{key, model, run_id, Session, BACK, ENTER, ESC, FORWARD, STAGE};

#[test]
fn a_stage_then_a_trial_opens_and_back_and_forward_find_each_location_as_left() {
    let mut s = Session::new(model());
    assert_eq!(s.state.view(), View::Runs);
    assert_eq!(s.selected(Pane::Runs), Some(RowId::Run(run_id())));
    // To the stage of trials, then into it.
    s.keys(&[Key::ch('l'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(s.state.location.stage.as_deref(), Some(STAGE));
    // The third trial, then its conversation.
    s.keys(&[Key::ch('j'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Conversation);
    assert_eq!(s.state.location.trial, Some(key("train/b", 0)));
    // Back: the trials table, the third trial still selected.
    s.keys(&[BACK]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(
        s.selected(Pane::Trials),
        Some(RowId::Trial(key("train/b", 0)))
    );
    // Back again: the runs view, the stage still selected in its tree.
    s.keys(&[BACK]);
    assert_eq!(s.state.view(), View::Runs);
    assert_eq!(s.selected(Pane::Stages), Some(RowId::Stage(STAGE.into())));
    // Forward twice returns to the conversation.
    s.keys(&[FORWARD, FORWARD]);
    assert_eq!(s.state.view(), View::Conversation);
    assert_eq!(s.state.location.trial, Some(key("train/b", 0)));
}

/// Esc goes back as `Ctrl+o` does, once what it closes first is closed: an
/// overlay, then a key sequence begun.
#[test]
fn esc_goes_back_once_an_overlay_and_a_begun_key_sequence_are_closed() {
    let mut s = Session::new(model());
    s.keys(&[Key::ch('l'), Key::ch('j'), ENTER]);
    s.keys(&[Key::ch('j'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Conversation);
    // The help overlay closes; the conversation stays.
    s.keys(&[Key::ch('?'), ESC]);
    assert_eq!(s.state.view(), View::Conversation);
    // A begun `gg` is dropped; the conversation stays.
    s.keys(&[Key::ch('g'), ESC]);
    assert_eq!(s.state.view(), View::Conversation);
    // Then Esc steps back, the trial still selected, as `Ctrl+o` would.
    s.keys(&[ESC]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(
        s.selected(Pane::Trials),
        Some(RowId::Trial(key("train/b", 0)))
    );
    s.keys(&[ESC]);
    assert_eq!(s.state.view(), View::Runs);
}

#[test]
fn the_reads_running_are_exactly_those_of_the_views_on_screen() {
    let mut s = Session::new(model());
    assert_eq!(
        s.subscribed(),
        [Subscription::Runs, Subscription::Stages(run_id())].into()
    );
    s.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
    ]);
    let trials = Subscription::Trials(run_id(), STAGE.into());
    let conversation = Subscription::Conversation(key("train/b", 0));
    assert!(s.subscribed().contains(&trials));
    assert!(s.subscribed().contains(&conversation));
    s.keys(&[Key::ch('1')]);
    assert!(
        !s.subscribed().contains(&conversation),
        "{:?}",
        s.subscribed()
    );
    assert!(!s.subscribed().contains(&trials));
    s.keys(&[Key::ch('4')]);
    assert!(s.subscribed().contains(&Subscription::Events(run_id())));
    // A subscription is asked for only when it changes.
    let asked = s
        .effects
        .iter()
        .filter(|e| matches!(e, Effect::Subscribe(_)))
        .count();
    s.keys(&[Key::ch('j'), Key::ch('k')]);
    assert_eq!(
        s.effects
            .iter()
            .filter(|e| matches!(e, Effect::Subscribe(_)))
            .count(),
        asked
    );
}

#[test]
fn every_listed_key_runs_its_command_and_the_help_and_hints_come_from_one_table() {
    for binding in BINDINGS {
        let (last, prefix) = binding.keys.split_last().unwrap();
        for (i, k) in prefix.iter().enumerate() {
            assert_eq!(
                resolve(&prefix[..i], *k),
                Resolution::Pending,
                "{}",
                binding.help
            );
        }
        assert_eq!(
            resolve(prefix, *last),
            Resolution::Cmd(binding.cmd),
            "{}",
            binding.help
        );
    }
    let lines: Vec<&str> = help_sections()
        .into_iter()
        .flat_map(|(_, lines)| lines.into_iter().map(|(_, help)| help))
        .collect();
    assert!(BINDINGS.iter().all(|b| lines.contains(&b.help)));
    assert!(hints()
        .iter()
        .any(|(k, label)| k == "q" && *label == "quit"));
}

#[test]
fn a_two_key_binding_waits_for_its_second_key_and_quit_asks_to_end() {
    let mut s = Session::new(model());
    s.keys(&[Key::ch('G')]);
    assert_eq!(
        s.selected(Pane::Runs),
        Some(RowId::Run(splinter_app::model::RunId("runs/beta".into())))
    );
    s.keys(&[Key::ch('g')]);
    assert_eq!(s.state.pending, vec![Key::ch('g')]);
    s.keys(&[Key::ch('g')]);
    assert_eq!(s.selected(Pane::Runs), Some(RowId::Run(run_id())));
    assert!(s.state.pending.is_empty());
    s.keys(&[Key::ch('q')]);
    assert_eq!(s.effects.last(), Some(&Effect::Quit));
}
