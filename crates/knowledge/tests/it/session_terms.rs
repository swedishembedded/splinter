// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or tenant isolation for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: a captured session states the terms it may be used under. The
//! usage record its producer filed decides; a session with none is unknown,
//! which permits nothing; the operator's policy states a session with no
//! record and can narrow one that has it but never widen it.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};
use splinter_core::clock::FixedClock;
use splinter_core::consent::Scope;
use splinter_core::source::Origin;
use splinter_core::terms::{Permission, UsagePolicy, Use};
use splinter_knowledge::capture::{capture_session_under, Secrets, SessionRefusal};

fn session(usage: Option<Value>) -> Value {
    let mut value = json!({
        "schema_version": "ATIF-v1.7",
        "session_id": "s1",
        "agent": {"name": "scripted", "version": "1"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Which port does the dashboard use?"},
            {"step_id": 2, "source": "agent", "message": "Port 8080."}
        ]
    });
    if let Some(usage) = usage {
        value["extra"] = json!({"sven": {"usage": usage}});
    }
    value
}

fn capture(
    value: &Value,
    policy: Option<UsagePolicy>,
) -> Result<splinter_core::source::CapturedSource, SessionRefusal> {
    capture_session_under(
        &serde_json::to_vec(value).unwrap(),
        &FixedClock::new("2026-12-14T08:00:00.000Z"),
        Secrets::Removed,
        policy,
    )
}

fn allowed() -> Value {
    json!({"training": "allowed", "grant_ref": "g-7", "scope": "shared", "owner_ref": "t-a",
           "product_id": "p", "product_version": "2", "execution_id": "e-1"})
}

#[test]
fn a_session_with_no_record_and_no_policy_is_unknown_and_permits_nothing() {
    let terms = capture(&session(None), None)
        .unwrap()
        .source()
        .terms
        .clone();
    let terms = terms.unwrap();
    assert_eq!(terms.training, Permission::Unknown);
    assert!(terms.permits(Use::Training).is_err());
}

#[test]
fn the_usage_record_decides_and_is_kept_verbatim_in_the_origin() {
    let captured = capture(&session(Some(allowed())), None).unwrap();
    let source = captured.source();
    let terms = source.terms.as_ref().unwrap();
    assert!(terms.permits(Use::Training).is_ok());
    assert_eq!(terms.consent.as_ref().unwrap().scope, Scope::Shared);
    let Origin::Session { extra_records, .. } = &source.origin else {
        panic!("not a session origin");
    };
    assert_eq!(extra_records.len(), 1);
    assert_eq!(extra_records[0].path, "sven.usage");
    assert_eq!(extra_records[0].record["execution_id"], "e-1");

    let denied = capture(&session(Some(json!({"training": "denied"}))), None).unwrap();
    assert_eq!(
        denied.source().terms.as_ref().unwrap().training,
        Permission::Forbidden
    );
}

#[test]
fn an_operator_policy_states_a_session_with_no_record() {
    let own = capture(&session(None), Some(UsagePolicy::Redistributable)).unwrap();
    assert!(own
        .source()
        .terms
        .as_ref()
        .unwrap()
        .permits(Use::Training)
        .is_ok());
    let other = capture(&session(None), None).unwrap();
    assert_ne!(
        own.source().id,
        other.source().id,
        "terms are in the address"
    );
}

#[test]
fn a_policy_never_widens_a_record_and_keeps_its_consent() {
    let denied = json!({"training": "denied"});
    let widened = capture(&session(Some(denied)), Some(UsagePolicy::Redistributable)).unwrap();
    assert_eq!(
        widened.source().terms.as_ref().unwrap().training,
        Permission::Forbidden
    );
    let narrowed = capture(&session(Some(allowed())), Some(UsagePolicy::ResearchOnly)).unwrap();
    let terms = narrowed.source().terms.as_ref().unwrap();
    assert!(terms.permits(Use::Training).is_ok());
    assert_eq!(terms.commercial_use, Permission::Forbidden);
    let consent = terms.consent.as_ref().unwrap();
    assert_eq!(consent.grant_ref.as_deref(), Some("g-7"));
    assert_eq!(consent.scope, Scope::Shared);
}

#[test]
fn an_unreadable_record_refuses_the_session() {
    let refused = capture(&session(Some(json!({"training": "allowed"}))), None).err();
    assert!(
        matches!(refused, Some(SessionRefusal::Usage(_))),
        "{refused:?}"
    );
}
