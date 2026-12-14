// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching an autonomous agent
// from another machine without being able to disturb it, for its clients. If
// your team needs expertise in supervising agent runs then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: the attempts running in a run whose controller is on another host
//! are listed and followed live through the run's status endpoint, as they
//! are from its own files; the endpoint is read-only, so such an attempt
//! says it cannot be corrected or attached to from here, and an endpoint that
//! stops answering is said, never shown as no attempts.

use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};

use serde_json::json;
use splinter_app::demo;
use splinter_app::input::Key;
use splinter_app::model::{LiveKey, LiveState, LiveWho, Model, RunId};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::value::Slot;
use splinter_sdk::endpoint::{serve_run, Bind, ENDPOINT_FILE, TOKEN_FILE};

use crate::fixture::Session;

const SESSION: &str = r#"{"type":"session_list","sessions":[{"id":"s-1","state":"running"}]}"#;
const HISTORY: &str =
    r#"{"type":"history","session_id":"s-1","entries":[{"role":"user","text":"fix the build"}]}"#;

/// A `sven` that prints a session's events and goes on until stopped.
fn fake_sven(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("sven");
    std::fs::write(
        &path,
        format!("#!/bin/sh\ncat <<'EOF'\n{SESSION}\n{HISTORY}\nEOF\nexec sleep 30\n"),
    )
    .unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// A control socket that names its session to whoever connects.
fn serve_socket(path: &Path) {
    use std::io::Write as _;
    let listener = UnixListener::bind(path).unwrap();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let _ = writeln!(stream, "{SESSION}");
        }
    });
}

/// Records an attempt of `stage` as a worker does before its agent starts.
fn record(run: &Path, task: &str, extra: &serde_json::Value) {
    let trial = run.join(format!("work/attempts/batches/0/harbor/job/{task}__1"));
    std::fs::create_dir_all(trial.join("agent")).unwrap();
    let mut live = json!({
        "schema": "splinter.live/1",
        "slot": {"pass": "attempts", "task": task, "slot": 0},
        "attempt": 0,
        "started_at": "2026-12-14T10:00:00Z",
        "identity": {"agent": "sven", "model": "brain/qwen", "sandbox": "proot"},
    });
    live.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    std::fs::write(trial.join("agent/live.json"), live.to_string()).unwrap();
}

/// The demo project whose first run is read through the endpoint of a copy
/// of it that runs elsewhere, with a live attempt and one whose session is
/// gone.
fn served(dir: &Path) -> (RunDirectories, splinter_sdk::endpoint::RunEndpoint) {
    let project = demo::build(&dir.join("project")).unwrap();
    let run = project.root.join(demo::RUN);
    let forked = dir.join("elsewhere/vim");
    crate::fixture::copy(&run, &forked);
    let socket = forked.join("live.sock");
    serve_socket(&socket);
    record(
        &forked,
        "a",
        &json!({"session_id": "s-1", "socket": socket}),
    );
    record(
        &forked,
        "b",
        &json!({"session_id": "s-2", "socket": forked.join("gone.sock")}),
    );
    let sven = fake_sven(dir);
    let endpoint = serve_run(
        &forked,
        "controller-host",
        None,
        Some(Bind::loopback()),
        Some(&sven),
    )
    .unwrap()
    .expect("asked, so served");
    for file in [ENDPOINT_FILE, TOKEN_FILE] {
        std::fs::copy(forked.join(file), run.join(file)).unwrap();
    }
    let source = RunDirectories::discover(&project.root)
        .on_host("reader-host")
        .with_services(demo::services(&project.root).unwrap());
    (source, endpoint)
}

fn key(name: &str) -> LiveKey {
    LiveKey {
        run: RunId(demo::RUN.to_owned()),
        attempt: name.to_owned(),
    }
}

#[test]
fn a_run_on_another_host_lists_and_follows_its_attempts_through_its_endpoint() {
    let dir = tempfile::tempdir().unwrap();
    let (source, _endpoint) = served(dir.path());
    let rows = source.attempts().unwrap();
    assert_eq!(rows.len(), 2, "{rows:?}");
    let live = rows.iter().find(|r| r.name == "attempts/a#0.0").unwrap();
    assert_eq!(live.state, LiveState::Running);
    assert_eq!(live.run.0, demo::RUN);
    assert_eq!(live.model.as_deref(), Some("brain/qwen"));
    assert_eq!(live.environment.as_deref(), Some("proot"));
    assert!(live.endpoint.is_some(), "it is read through an endpoint");
    let gone = rows.iter().find(|r| r.name == "attempts/b#0.0").unwrap();
    assert_eq!(gone.state, LiveState::Gone);
    assert!(
        gone.reason.as_deref().unwrap().contains("socket"),
        "{gone:?}"
    );

    let view = source.live(&key("attempts/a#0.0")).unwrap();
    assert_eq!(view.session_id.as_deref(), Some("s-1"));
    assert_eq!(view.lines[0].who, LiveWho::User);
    assert_eq!(view.lines[0].text, "fix the build");
    let why = source.live(&key("attempts/b#0.0")).unwrap_err();
    assert!(why.contains("socket"), "{why}");
}

#[test]
fn an_attempt_read_through_an_endpoint_is_followed_but_cannot_be_corrected_or_attached_to() {
    let dir = tempfile::tempdir().unwrap();
    let (source, _endpoint) = served(dir.path());
    let mut s = Session::new(Model {
        attempts: Slot::Ready(source.attempts().unwrap()),
        ..Model::default()
    });
    s.state.read_only = false;
    s.keys(&[Key::ch('A')]);
    let followed = splinter_app::project::attempts::followed(&s.state, &s.model);
    assert!(followed.is_some(), "an endpoint's attempt is followed");
    for pressed in ['e', 's'] {
        let from = s.effects.len();
        s.keys(&[Key::ch(pressed)]);
        assert_eq!(s.effects.len(), from, "{pressed} sends nothing");
        let notice = s.state.notice.as_ref().unwrap().text.clone();
        assert!(notice.contains("status endpoint"), "{pressed}: {notice}");
    }
}

#[test]
fn an_endpoint_that_stops_answering_is_said_and_not_shown_as_no_attempts() {
    let dir = tempfile::tempdir().unwrap();
    let (source, endpoint) = served(dir.path());
    assert_eq!(source.attempts().unwrap().len(), 2);
    drop(endpoint);
    let why = source.attempts().unwrap_err();
    assert!(why.contains(demo::RUN), "{why}");
}
