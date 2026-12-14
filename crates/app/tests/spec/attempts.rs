// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: the Attempts view (`A`) lists the attempts running now across runs
//! with where each stands; the selected one that can be reached is followed
//! live below (its lines, state, tokens and corrections), Enter focuses it,
//! `e` hands the terminal to it in sven and `s` (or `:steer TEXT`) sends a
//! correction. An attempt that is gone or never served a live session
//! refuses each with the reason, and is never followed.

use splinter_app::control::Request;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{
    AttemptRow, LiveKey, LiveLine, LiveState, LiveView, LiveWho, Model, RunId,
};
use splinter_app::project::attempts;
use splinter_app::value::{Reading, Slot};
use splinter_app::{Effect, Subscription};

use crate::fixture::{self, Session, ENTER};

fn row(name: &str, state: LiveState, reason: Option<&str>) -> AttemptRow {
    AttemptRow {
        run: fixture::run_id(),
        name: name.into(),
        stage: "attempts".into(),
        task: name.into(),
        state,
        reason: reason.map(str::to_owned),
        agent: Some("sven".into()),
        model: Some("brain/qwen".into()),
        environment: Some("proot".into()),
        elapsed: Reading::Measured(75.0),
        session_id: Some("s-1".into()),
        endpoint: None,
    }
}

fn key(name: &str) -> LiveKey {
    LiveKey {
        run: fixture::run_id(),
        attempt: name.into(),
    }
}

fn with_attempts() -> Model {
    let mut model = fixture::model();
    model.attempts = Slot::Ready(vec![
        row("attempts/a#0.0", LiveState::Running, None),
        row(
            "attempts/b#0.0",
            LiveState::Gone,
            Some("nothing answers at the session's socket"),
        ),
    ]);
    model.live.insert(
        key("attempts/a#0.0"),
        Slot::Ready(LiveView {
            session_id: Some("s-1".into()),
            state: Some("running".into()),
            lines: vec![
                LiveLine {
                    index: 0,
                    who: LiveWho::User,
                    text: "fix the build".into(),
                },
                LiveLine {
                    index: 1,
                    who: LiveWho::Tool,
                    text: "shell {\"cmd\":\"make\"} (running)".into(),
                },
            ],
            input_tokens: Some(120),
            ..LiveView::default()
        }),
    );
    model
}

fn acting(model: Model) -> Session {
    let mut s = Session::new(model);
    s.state.read_only = false;
    s.keys(&[Key::ch('A')]);
    assert_eq!(s.state.view(), View::Attempts);
    s
}

#[test]
fn a_running_attempt_is_followed_attached_to_and_corrected_and_a_gone_one_says_why() {
    let mut s = acting(with_attempts());
    assert_eq!(
        s.selected(Pane::Attempts),
        Some(RowId::Attempt(
            RunId(fixture::RUN.into()),
            "attempts/a#0.0".into()
        ))
    );
    assert!(s.subscribed().contains(&Subscription::Attempts));
    assert!(s
        .subscribed()
        .contains(&Subscription::Live(key("attempts/a#0.0"))));
    assert_eq!(attempts::lines(&s.state, &s.model).len(), 2);
    let summary: Vec<String> = attempts::summary(&s.state, &s.model)
        .into_iter()
        .map(|(text, _)| text)
        .collect();
    assert!(
        summary
            .iter()
            .any(|l| l.contains("tokens in 120 out unmeasured")),
        "{summary:?}"
    );

    s.keys(&[ENTER]);
    assert_eq!(s.state.focus, Pane::Live);
    s.keys(&[Key::ch('k'), Key::ch('k')]);
    s.state.focus = Pane::Attempts;

    s.keys(&[Key::ch('e')]);
    assert!(matches!(
        s.effects.last(),
        Some(Effect::Attach { attempt, .. }) if attempt == "attempts/a#0.0"
    ));
    s.keys(&[Key::ch('s')]);
    s.typed("run the tests first");
    s.keys(&[ENTER]);
    assert!(
        s.effects.iter().any(|e| matches!(
            e,
            Effect::Control(Request::Steer { attempt, text, .. })
                if attempt == "attempts/a#0.0" && text == "run the tests first"
        )),
        "{:?}",
        s.effects
    );

    // The gone attempt is never followed, and refuses with its reason.
    s.keys(&[Key::ch('j')]);
    assert!(!s
        .subscribed()
        .iter()
        .any(|sub| matches!(sub, Subscription::Live(_))));
    let before = s.effects.len();
    s.keys(&[Key::ch('e')]);
    assert!(
        !s.effects[before..]
            .iter()
            .any(|e| matches!(e, Effect::Attach { .. })),
        "a gone attempt is not attached to"
    );
    let notice = s
        .state
        .notice
        .as_ref()
        .map(|n| n.text.clone())
        .unwrap_or_default();
    assert!(notice.contains("nothing answers"), "{notice}");
}
