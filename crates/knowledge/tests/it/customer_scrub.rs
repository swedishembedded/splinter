// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping customer secrets and
// personal data out of training material, for its clients. If your team
// needs expertise in personal-data removal for fine-tuning pipelines, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec: a session that carries a host's usage record is a customer's, and
//! its secrets and personal data are removed whatever the reader asked; the
//! origin records which detectors ran and how many of each kind they
//! replaced. A session with no record keeps the reader's choice: redaction
//! stays opt-in for an operator's own sessions.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};
use splinter_core::clock::FixedClock;
use splinter_core::source::Origin;
use splinter_data::pii::DETECTORS_VERSION;
use splinter_knowledge::capture::{capture_session_under, read_session, Secrets};

/// Planted values the stored copy must not hold: a key, an email address, a
/// personal number with a valid check digit and a phone number.
pub const CANARIES: [&str; 4] = [
    "sk-canaryabcdefghijklmnopqrstuvwxyz0123",
    "anna.canary@example.se",
    "850709-1232",
    "+46 70 123 45 67",
];

/// A session whose user, call and observation each hold the canaries; with
/// `terms` a host's usage record naming them.
pub fn planted(terms: Option<&str>) -> Value {
    let said = format!(
        "Use {} and mail {} about pnr {}, phone {}",
        CANARIES[0], CANARIES[1], CANARIES[2], CANARIES[3]
    );
    let mut value = json!({
        "schema_version": "ATIF-v1.7",
        "session_id": "canary",
        "agent": {"name": "sven", "version": "6"},
        "extra": {"sven": {"created_at": "2026-11-03T10:00:00Z"}},
        "steps": [
            {"step_id": 1, "source": "user", "message": said},
            {"step_id": 2, "source": "agent", "message": "",
             "tool_calls": [{"tool_call_id": "c1", "function_name": "send",
                             "arguments": {"to": CANARIES[1], "body": said}}],
             "observation": {"results": [{"source_call_id": "c1", "content": said}]}},
            {"step_id": 3, "source": "agent", "message": "Sent."}
        ]
    });
    if let Some(terms) = terms {
        value["extra"]["sven"]["usage_record"] = json!({"training": true, "terms": terms});
    }
    value
}

fn bytes(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).unwrap()
}

#[test]
fn a_customer_session_is_stored_without_its_secrets_or_personal_data_whatever_was_asked() {
    let captured = capture_session_under(
        &bytes(&planted(Some("terms-2026-12"))),
        &FixedClock::new("2026-12-15T08:00:00.000Z"),
        Secrets::Kept,
        None,
    )
    .unwrap();
    for part in &captured.source().parts {
        let text = String::from_utf8_lossy(captured.content(&part.name).unwrap());
        for canary in CANARIES {
            assert!(!text.contains(canary), "{canary} in part {}", part.name);
        }
    }
    let Origin::Session { scrub, .. } = &captured.source().origin else {
        panic!("not a session origin");
    };
    let scrub = scrub
        .as_ref()
        .expect("a customer session records its scrub");
    assert_eq!(scrub.detectors_version, DETECTORS_VERSION);
    for kind in ["email", "personnummer", "phone"] {
        assert!(
            scrub.counts.get(kind).copied().unwrap_or(0) > 0,
            "{kind}: {scrub:?}"
        );
    }
    // The host's record is kept as written, so its terms still decide.
    let read = read_session(&bytes(&planted(Some("terms-2026-12"))), Secrets::Kept).unwrap();
    assert_eq!(
        read.trajectory.extra.unwrap()["sven"]["usage_record"]["terms"],
        "terms-2026-12"
    );
}

#[test]
fn an_operators_own_session_keeps_the_readers_choice() {
    let kept = read_session(&bytes(&planted(None)), Secrets::Kept).unwrap();
    assert!(kept.scrub.is_none());
    let text = serde_json::to_string(&kept.trajectory).unwrap();
    assert!(CANARIES.iter().all(|c| text.contains(c)), "kept as written");
    let removed = read_session(&bytes(&planted(None)), Secrets::Removed).unwrap();
    assert!(removed.scrub.is_none(), "redaction alone is not a scrub");
    assert!(!serde_json::to_string(&removed.trajectory)
        .unwrap()
        .contains(CANARIES[0]));
}
