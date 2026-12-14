// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching an autonomous agent
// from another machine without being able to disturb it, for its clients. If
// your team needs expertise in supervising agent runs then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The status endpoint's live routes: the attempts running now, each with
//! where it stands, and one attempt's transcript read from its session; both
//! behind the token, read-only, and never for a sealed stage.

#![allow(clippy::unwrap_used)]

use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use splinter_sdk::attempts::{AttemptState, AttemptSummary, LiveSnapshot};
use splinter_sdk::endpoint::{serve_run, Answer, Bind, Client, Handler, Request, Routes, Token};

const SESSION: &str = r#"{"type":"session_list","sessions":[{"id":"s-1","state":"running"}]}"#;
const HISTORY: &str =
    r#"{"type":"history","session_id":"s-1","entries":[{"role":"user","text":"fix the build"}]}"#;
const CALL: &str = r#"{"type":"session","event":{"ToolCallStarted":{"id":"c","name":"shell","args":{"cmd":"make"}}}}"#;

/// A `sven` that prints a session's events and goes on until stopped.
fn fake_sven(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("sven");
    std::fs::write(
        &path,
        format!("#!/bin/sh\ncat <<'EOF'\n{SESSION}\n{HISTORY}\n{CALL}\nEOF\nexec sleep 30\n"),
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
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let _ = writeln!(stream, "{SESSION}");
        }
    });
}

/// Records an attempt of `stage` the way a worker does before its agent
/// starts.
fn record(run: &Path, stage: &str, task: &str, extra: &Value, finished: bool) {
    let trial = run.join(format!("work/{stage}/batches/0/harbor/job/{task}__1"));
    std::fs::create_dir_all(trial.join("agent")).unwrap();
    let mut live = json!({
        "schema": "splinter.live/1",
        "slot": {"pass": stage, "task": task, "slot": 0},
        "attempt": 0,
        "started_at": "2026-12-14T10:00:00Z",
        "identity": {"agent": "sven", "model": "brain/qwen", "sandbox": "proot"},
    });
    live.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    std::fs::write(trial.join("agent/live.json"), live.to_string()).unwrap();
    if finished {
        std::fs::write(trial.join("result.json"), "{}").unwrap();
    }
}

/// A run with a live attempt, a gone one, one that never served a session,
/// a finished one, and one in a protected evaluation.
fn a_run_with_attempts(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir.join("state")).unwrap();
    std::fs::write(dir.join("recipe.lock.json"), "{}").unwrap();
    std::fs::write(dir.join("state/events.jsonl"), "").unwrap();
    let socket = dir.join("live.sock");
    serve_socket(&socket);
    record(
        dir,
        "attempts",
        "a",
        &json!({"session_id": "s-1", "socket": socket}),
        false,
    );
    record(
        dir,
        "attempts",
        "b",
        &json!({"session_id": "s-2", "socket": dir.join("missing.sock")}),
        false,
    );
    record(
        dir,
        "attempts",
        "c",
        &json!({"unavailable": "the specification turned it off"}),
        false,
    );
    record(dir, "attempts", "d", &json!({"session_id": "s-4"}), true);
    std::fs::create_dir_all(dir.join("exam")).unwrap();
    std::fs::write(
        dir.join("exam/result.json"),
        json!({"schema": splinter_sdk::vocabulary::factory::product::EVAL_SCHEMA, "protected": true})
            .to_string(),
    )
    .unwrap();
    record(
        dir,
        "exam",
        "e",
        &json!({"session_id": "s-1", "socket": socket}),
        false,
    );
    fake_sven(dir)
}

fn ask(routes: &Routes<'_>, path: &str, query: &[(&str, &str)]) -> Answer {
    routes.answer(&Request {
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
    })
}

#[test]
fn the_attempts_running_now_are_listed_with_where_each_stands_and_never_a_sealed_one() {
    let dir = tempfile::tempdir().unwrap();
    let sven = a_run_with_attempts(dir.path());
    let routes = Routes::run(dir.path(), "host", None).reaching_sessions_with(sven);
    let answer = ask(&routes, "/v1/run/attempts", &[]);
    assert_eq!(answer.status, 200, "{}", answer.body);
    let listed: Vec<AttemptSummary> =
        serde_json::from_value(answer.body["attempts"].clone()).unwrap();
    let by_name = |name: &str| listed.iter().find(|a| a.name == name).unwrap();
    assert_eq!(listed.len(), 3, "{listed:?}");
    assert_eq!(by_name("attempts/a#0.0").state, AttemptState::Running);
    assert_eq!(by_name("attempts/a#0.0").session_id.as_deref(), Some("s-1"));
    assert_eq!(
        by_name("attempts/a#0.0").identity.model.as_deref(),
        Some("brain/qwen")
    );
    assert_eq!(by_name("attempts/b#0.0").state, AttemptState::Gone);
    assert!(by_name("attempts/b#0.0").reason.is_some());
    assert_eq!(by_name("attempts/c#0.0").state, AttemptState::Unavailable);
    assert_eq!(
        by_name("attempts/c#0.0").reason.as_deref(),
        Some("attempts/c#0.0 has no live session: the specification turned it off")
    );
    assert!(
        !listed.iter().any(|a| a.stage == "exam"),
        "a protected evaluation's attempt is never listed"
    );
}

#[test]
fn an_attempts_transcript_is_read_from_its_session_and_a_sealed_or_unreachable_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let sven = a_run_with_attempts(dir.path());
    let routes = Routes::run(dir.path(), "host", None).reaching_sessions_with(sven);
    let answer = ask(&routes, "/v1/run/attempt", &[("name", "attempts/a#0.0")]);
    assert_eq!(answer.status, 200, "{}", answer.body);
    let snapshot: LiveSnapshot = serde_json::from_value(answer.body).unwrap();
    assert_eq!(snapshot.attempt.name, "attempts/a#0.0");
    assert_eq!(snapshot.session_id.as_deref(), Some("s-1"));
    assert!(!snapshot.incomplete);
    let text = serde_json::to_string(&snapshot.entries).unwrap();
    assert!(
        text.contains("fix the build") && text.contains("shell"),
        "{text}"
    );

    let gone = ask(&routes, "/v1/run/attempt", &[("name", "attempts/b#0.0")]);
    assert_eq!(gone.status, 409, "{}", gone.body);
    assert!(gone.body["error"].as_str().unwrap().contains("socket"));
    let none = ask(&routes, "/v1/run/attempt", &[("name", "attempts/zzz#0.0")]);
    assert_eq!(none.status, 404, "{}", none.body);
    assert_eq!(ask(&routes, "/v1/run/attempt", &[]).status, 400);
    let sealed = ask(&routes, "/v1/run/attempt", &[("name", "exam/e#0.0")]);
    assert_eq!(sealed.status, 403, "{}", sealed.body);
    assert!(!sealed.body.to_string().contains("s-1"));
}

#[test]
fn the_live_routes_need_the_token_and_offer_no_way_to_write() {
    let dir = tempfile::tempdir().unwrap();
    let sven = a_run_with_attempts(dir.path());
    let _served = serve_run(
        dir.path(),
        "host",
        None,
        Some(Bind::loopback()),
        Some(&sven),
    )
    .unwrap()
    .expect("asked, so served");
    let client = Client::of_run(dir.path()).unwrap().unwrap();
    let listed: Value = client.get("/v1/run/attempts", &[]).unwrap();
    assert_eq!(listed["attempts"].as_array().unwrap().len(), 3);
    let read: LiveSnapshot = client
        .get("/v1/run/attempt", &[("name", "attempts/a#0.0".to_owned())])
        .unwrap();
    assert_eq!(read.session_id.as_deref(), Some("s-1"));

    let stranger = Client::new(client.reach(), Token::generate().unwrap());
    for route in ["/v1/run/attempts", "/v1/run/attempt"] {
        let why = stranger.get_value(route, &[]).unwrap_err();
        assert!(why.contains("401"), "{route}: {why}");
    }
    let why = client
        .get_value("/v1/run/attempt/correct", &[("text", "stop".to_owned())])
        .unwrap_err();
    assert!(why.contains("404"), "{why}");
}
