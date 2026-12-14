// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The job client's specifications: events assembled across chunks, how a
//! `done` event ends a job, and brain's reason reaching the caller bounded.

use super::events::{Event, REASON_CHARS};
use super::*;

#[test]
fn events_are_assembled_across_chunks_and_keep_alives_are_ignored() {
    let mut parser = EventParser::default();
    assert!(parser.feed(b": keep-alive\n\nid: 1\nevent: fra").is_empty());
    let events = parser.feed(b"me\ndata: {\"step\":1}\n\nid: 2\r\nevent: done\r\ndata: {\"status\":\"succeeded\"}\r\n\r\n");
    assert_eq!(
        events,
        vec![
            Event {
                id: Some(1),
                name: "frame".into(),
                data: "{\"step\":1}".into()
            },
            Event {
                id: Some(2),
                name: "done".into(),
                data: "{\"status\":\"succeeded\"}".into()
            },
        ]
    );
}

#[test]
fn a_done_event_decides_how_the_job_ended() {
    let (frames, _kept) = channel();
    let done = |status: &str, error: &str| {
        handle(
            &Event {
                id: Some(9),
                name: "done".into(),
                data: format!("{{\"status\":\"{status}\",\"error\":{{\"message\":\"{error}\"}}}}"),
            },
            &frames,
        )
    };
    assert_eq!(done("succeeded", ""), Some(Ended::Succeeded));
    assert_eq!(done("cancelled", ""), Some(Ended::Cancelled));
    assert_eq!(
        done("failed", "no room"),
        Some(Ended::Failed("brain answered: no room".into()))
    );
}

#[test]
fn brains_reason_reaches_the_caller_bounded_and_with_its_status() {
    let (frames, _kept) = channel();
    let failed = |error: serde_json::Value| {
        let data = serde_json::json!({"status": "failed", "error": error}).to_string();
        match handle(
            &Event {
                id: Some(1),
                name: "done".into(),
                data,
            },
            &frames,
        ) {
            Some(Ended::Failed(why)) => why,
            other => panic!("{other:?}"),
        }
    };
    let why = failed(serde_json::json!({
        "message": "ChatFineTune: selecting on the monitoring loss needs eval_every > 0",
        "code": 400
    }));
    assert_eq!(
        why,
        "brain answered 400: ChatFineTune: selecting on the monitoring loss needs eval_every > 0"
    );
    // Untrusted text: control characters become spaces, the length is bounded.
    let why = failed(
        serde_json::json!({"message": format!("a\u{1b}[2Jb\n{}", "x".repeat(5000)), "code": 500}),
    );
    assert!(why.starts_with("brain answered 500: a [2Jb "), "{why}");
    assert!(why.chars().count() <= REASON_CHARS + 32, "{}", why.len());
    assert!(why.ends_with("..."), "a cut reason says so");
    assert!(!why.chars().any(char::is_control));
    assert_eq!(failed(serde_json::json!({})), "brain gave no reason");
    assert_eq!(
        message_of(r#"{"error":{"message":"no room\u0007","code":429}}"#),
        "brain answered 429: no room"
    );
}
