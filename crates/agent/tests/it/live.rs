// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a running sven session served on a control socket is followed as a
//! bounded stream of typed events, corrected with one line that steers the
//! running turn, and found gone with the reason once its run ended; the
//! correction is in the trajectory as the person's intervention. Real sven
//! on its mock model: the `sven` on `PATH` must have `sven attach`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use splinter_agent::live::{
    self, Entry, Follower, Gone, LiveError, LiveEvent, LiveTarget, Next, SessionState, Transcript,
};

const PROMPT: &str = "wait for the build";
const CORRECTION: &str = "correction: stop waiting";
const MOCK: &str = r#"
responses:
  - match_type: starts_with
    pattern: "correction:"
    reply: "Correction taken."
  - match_type: contains
    pattern: "wait for the build"
    tool_calls:
      - id: tc-wait
        tool: shell
        args:
          shell_command: "sleep 3"
    after_tool_reply: "The build finished."
"#;

fn sven() -> PathBuf {
    let sven = PathBuf::from("sven");
    assert!(
        live::supported(&sven),
        "the sven on PATH has no `sven attach`: put a build with the control socket on PATH"
    );
    sven
}

/// A headless run of the mock agent serving `socket`, its trace at `trace`.
fn served_run(dir: &Path, socket: &Path, trace: &Path) -> Child {
    let mock = dir.join("mock.yaml");
    std::fs::write(&mock, MOCK).unwrap();
    let child = Command::new(sven())
        .current_dir(dir)
        .env("HOME", dir)
        .env("XDG_RUNTIME_DIR", dir)
        .env("SVEN_MOCK_RESPONSES", &mock)
        .args([
            "--headless",
            "--model",
            "mock",
            "--output-format",
            "compact",
        ])
        .arg("--control-socket")
        .arg(socket)
        .arg("--output-trace")
        .arg(trace)
        .arg(PROMPT)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("sven starts");
    let deadline = Instant::now() + Duration::from_secs(30);
    while !socket.exists() {
        assert!(Instant::now() < deadline, "the socket never appeared");
        std::thread::sleep(Duration::from_millis(50));
    }
    child
}

/// Folds events into `transcript` until one satisfies `want`.
fn until(
    follower: &mut Follower,
    transcript: &mut Transcript,
    want: impl Fn(&LiveEvent) -> bool,
) -> LiveEvent {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(Instant::now() < deadline, "the event never came");
        match follower.next(Duration::from_millis(200)) {
            Next::Event(event) => {
                transcript.apply(&event);
                if want(&event) {
                    return event;
                }
            }
            Next::Waiting => {}
            Next::Ended(why) => panic!("the follower ended early: {why:?}"),
        }
    }
}

#[test]
fn a_running_session_is_followed_corrected_and_found_gone_with_the_correction_in_its_trajectory() {
    let dir = tempfile::tempdir().unwrap();
    let (socket, trace) = (dir.path().join("s.sock"), dir.path().join("trace.json"));
    let mut run = served_run(dir.path(), &socket, &trace);
    let session_id = live::Follower::start(
        &LiveTarget {
            sven: sven(),
            socket: socket.clone(),
            session_id: "not-this-one".into(),
        },
        16,
    )
    .err()
    .and_then(|e| match e {
        LiveError::Gone(Gone::Other { served, .. }) => Some(served),
        _ => None,
    })
    .expect("a socket serving another session than recorded is refused, naming it");
    let target = LiveTarget {
        sven: sven(),
        socket: socket.clone(),
        session_id,
    };
    assert_eq!(live::probe(&target), Ok(Some(SessionState::Running)));

    let mut follower = Follower::start(&target, 256).unwrap();
    let mut transcript = Transcript::default();
    // Attached while the turn runs its command: the conversation so far.
    until(&mut follower, &mut transcript, |e| {
        matches!(e, LiveEvent::History(_))
    });
    assert_eq!(
        transcript.session_id.as_deref(),
        Some(target.session_id.as_str())
    );
    assert!(matches!(&transcript.entries[0], Entry::Message { text, .. } if text == PROMPT));

    assert!(matches!(
        live::send_correction(&target, "two\nlines"),
        Err(LiveError::Refused(_))
    ));
    live::send_correction(&target, CORRECTION).unwrap();
    until(
        &mut follower,
        &mut transcript,
        |e| matches!(e, LiveEvent::Steered(text) if text == CORRECTION),
    );
    until(
        &mut follower,
        &mut transcript,
        |e| matches!(e, LiveEvent::State(s) if s.ended()),
    );
    assert_eq!(transcript.corrections, 1);
    assert!(
        transcript
            .entries
            .iter()
            .any(|e| matches!(e, Entry::Tool { name, result: Some(_), .. } if name == "shell")),
        "the command's result is followed: {:?}",
        transcript.entries
    );
    assert!(!transcript.incomplete);
    assert!(matches!(
        follower.next(Duration::from_secs(10)),
        Next::Ended(None)
    ));

    assert!(run.wait().unwrap().success());
    assert_eq!(live::probe(&target), Err(Gone::NoSocket));
    assert!(matches!(
        live::send_correction(&target, "too late"),
        Err(LiveError::Gone(Gone::NoSocket))
    ));
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&trace).unwrap()).unwrap();
    let marked: Vec<_> = document["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["extra"]["sven"]["intervention"].is_object())
        .collect();
    assert_eq!(marked.len(), 1);
    assert_eq!(marked[0]["message"], CORRECTION);
}
