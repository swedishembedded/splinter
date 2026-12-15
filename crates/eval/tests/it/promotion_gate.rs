// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements promotion gates that move a champion only on
// signed, independent evidence, for its clients. If your team needs
// expertise in deciding when a retrained model may replace the one in
// service you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the examiner's verdicts verify in this process with the examiner's
//! public key alone.
//!
//! * A verdict the examiner signed verifies here, on either protocol (a
//!   direct-completion `bench.examination/2` or the paper examiner's
//!   `materials.examination/2`, an agent-protocol `bench.verdict/3`); any
//!   change to it, a signature under another key, a legacy shared-key MAC,
//!   or none at all does not.
//! * The examiner's own outcome is the one its protocol states: whether the
//!   step holds for a direct-completion verdict, `Promote` or `Reject` for an
//!   agent-protocol one.
//! * A verdict about another candidate or predecessor, or at another level, is
//!   rejected, typed.
//! * The examiner's public key is read from its hex line and nothing else.
//! * A release verdict (`bench.release/1`) about one agent configuration
//!   verifies as the candidate's absolute verdict: its model's adapter must be
//!   the candidate, it names no predecessor and is compared with none, and
//!   whether the criterion holds is its outcome.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use ed25519_dalek::{Signer as _, SigningKey};
use serde_json::{json, Value};
use splinter_eval::promotion::canonical::canonical_bytes;
use splinter_eval::promotion::{verify, Outcome, Pair, PublicKey, Reason, Rejection, Role};

/// The level the verdicts were issued at: two-sided 95% intervals.
const ALPHA: f64 = 0.05;

/// The examiner's test signing key: the seed bytes 0 to 31. The fixtures were
/// signed with it by the examiner's own code; only this test holds it.
fn examiner() -> SigningKey {
    let mut seed = [0u8; 32];
    for (i, b) in seed.iter_mut().enumerate() {
        *b = u8::try_from(i).unwrap();
    }
    SigningKey::from_bytes(&seed)
}

/// What the gate holds: the public half.
fn key() -> PublicKey {
    PublicKey::from_bytes(examiner().verifying_key().to_bytes()).unwrap()
}

/// `document` signed as the examiner signs it, under `signer`.
fn signed_by(signer: &SigningKey, document: &Value) -> Value {
    let mut body = document.clone();
    body.as_object_mut().unwrap().remove("signature");
    let signature = signer.sign(&canonical_bytes(&body).unwrap());
    let hex: String = signature
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    body["signature"] = json!({"alg": "ed25519", "key_id": "test", "value": hex});
    body
}

/// `bench examine` over a sealed exam of 60 items, candidate sha256:11..11
/// against the baseline.
fn examination() -> Value {
    serde_json::from_str(include_str!("../fixtures/bench-examination-signed.json")).unwrap()
}

/// The same examination as the paper's examiner signs it, by its own code
/// (`materials.signing`).
fn materials_examination() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/materials-examination-signed.json"
    ))
    .unwrap()
}

/// `bench verdict` on the agent protocol over the sealed exam `exam-s1` and
/// the public anchor, the same pair, retention measured.
fn agentic() -> Value {
    serde_json::from_str(include_str!("../fixtures/bench-verdict-signed.json")).unwrap()
}

const CANDIDATE: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";

fn pair() -> Pair {
    Pair {
        candidate: Some(CANDIDATE.into()),
        predecessor: None,
    }
}

/// `fixture` changed by `edit` and signed again, as the examiner would have
/// signed that verdict.
fn edited(fixture: Value, edit: impl FnOnce(&mut Value)) -> Value {
    let mut doc = fixture;
    edit(&mut doc);
    signed_by(&examiner(), &doc)
}

#[test]
fn a_verdict_the_examiner_signed_verifies_with_the_public_key_and_an_altered_or_forged_one_does_not(
) {
    for (fixture, role) in [
        (examination(), Role::Sealed),
        (materials_examination(), Role::Sealed),
        (agentic(), Role::Sealed),
    ] {
        let verified = verify(&fixture, &key(), &pair(), ALPHA, role).unwrap();
        assert!(verified.aggregate().sealed);
        assert_eq!(
            verified.aggregate().interval.map(|(low, _)| low > 0.0),
            Some(true)
        );

        let mut tampered = fixture.clone();
        let gain = if tampered.get("paired_gain").is_some() {
            "/paired_gain/mean"
        } else {
            "/overall/delta"
        };
        *tampered.pointer_mut(gain).unwrap() = json!(0.5);
        assert_eq!(
            verify(&tampered, &key(), &pair(), ALPHA, role).unwrap_err(),
            Rejection::BadSignature,
            "a tampered aggregate"
        );
        let forger = SigningKey::from_bytes(&[7; 32]);
        assert_eq!(
            verify(&signed_by(&forger, &fixture), &key(), &pair(), ALPHA, role).unwrap_err(),
            Rejection::BadSignature,
            "a verdict signed under another key is forged"
        );
        let mut legacy = fixture.clone();
        legacy["signature"] = json!({"alg": "hmac-sha256", "key_id": "x", "value": "00"});
        assert_eq!(
            verify(&legacy, &key(), &pair(), ALPHA, role).unwrap_err(),
            Rejection::Unsigned,
            "a shared-key MAC is no signature"
        );
        let mut unsigned = fixture;
        unsigned.as_object_mut().unwrap().remove("signature");
        assert_eq!(
            verify(&unsigned, &key(), &pair(), ALPHA, role).unwrap_err(),
            Rejection::Unsigned
        );
    }
}

#[test]
fn a_public_key_file_is_the_examiners_hex_line_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("verdict.key.pub");
    let hex: String = examiner()
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    std::fs::write(&path, format!("{hex}\n")).unwrap();
    let read = PublicKey::read(&path).unwrap();
    assert!(verify(&agentic(), &read, &pair(), ALPHA, Role::Dev).is_ok());
    std::fs::write(&path, [0u8; 32]).unwrap();
    assert!(
        PublicKey::read(&path).is_err(),
        "a 32-byte shared key is not a public key"
    );
}

#[test]
fn a_verdict_about_another_candidate_or_predecessor_or_at_another_level_is_rejected() {
    for fixture in [examination(), agentic()] {
        let other = Pair {
            candidate: Some("sha256:22".into()),
            predecessor: None,
        };
        assert!(matches!(
            verify(&fixture, &key(), &other, ALPHA, Role::Dev).unwrap_err(),
            Rejection::Candidate { .. }
        ));
        let against = Pair {
            candidate: Some(CANDIDATE.into()),
            predecessor: Some("sha256:00".into()),
        };
        assert!(matches!(
            verify(&fixture, &key(), &against, ALPHA, Role::Dev).unwrap_err(),
            Rejection::Predecessor { .. }
        ));
    }
    let invalid = edited(examination(), |d| {
        d["valid"] = json!(false);
        d["invalid_reasons"] = json!(["candidate: 3 items missing"]);
    });
    assert!(matches!(
        verify(&invalid, &key(), &pair(), ALPHA, Role::Dev).unwrap_err(),
        Rejection::Invalid { reasons } if reasons == ["candidate: 3 items missing"]
    ));
    let invalid = edited(agentic(), |d| {
        d["verdict"] = json!("Invalid");
        d["reasons"] =
            json!(["served_model: candidate: requests were answered by adapter(s) sha256:99"]);
    });
    assert!(matches!(
        verify(&invalid, &key(), &pair(), ALPHA, Role::Dev).unwrap_err(),
        Rejection::Invalid { reasons } if reasons[0].starts_with("served_model")
    ));
    let anonymous = edited(agentic(), |d| d["candidate"] = Value::Null);
    assert!(matches!(
        verify(&anonymous, &key(), &pair(), ALPHA, Role::Dev).unwrap_err(),
        Rejection::Malformed { field } if field == "candidate"
    ));
    let flagged = edited(examination(), |d| {
        d["integrity_flags"] = json!(["training_material_overlaps_collection"]);
    });
    assert!(matches!(
        verify(&flagged, &key(), &pair(), ALPHA, Role::Dev).unwrap_err(),
        Rejection::Flagged { .. }
    ));
    let level = edited(examination(), |d| d["alpha"] = json!(0.1));
    assert!(matches!(
        verify(&level, &key(), &pair(), ALPHA, Role::Dev).unwrap_err(),
        Rejection::Level { .. }
    ));
    let level = edited(agentic(), |d| d["policy"]["alpha"] = json!(0.1));
    assert!(matches!(
        verify(&level, &key(), &pair(), ALPHA, Role::Dev).unwrap_err(),
        Rejection::Level { .. }
    ));
}

#[test]
fn the_outcome_is_the_one_the_examiners_protocol_states() {
    let outcome = |doc: &Value| {
        verify(doc, &key(), &pair(), ALPHA, Role::Sealed)
            .unwrap()
            .outcome()
    };
    for fixture in [examination(), materials_examination()] {
        assert_eq!(outcome(&fixture), Outcome::Promote, "the step holds");
        let failed = edited(fixture, |d| d["step_holds"] = json!(false));
        assert_eq!(outcome(&failed), Outcome::Reject);
    }
    assert_eq!(outcome(&agentic()), Outcome::Promote);
    let rejected = edited(agentic(), |d| d["verdict"] = json!("Reject"));
    assert_eq!(outcome(&rejected), Outcome::Reject);
    let undecided = edited(agentic(), |d| d["verdict"] = json!("Inconclusive"));
    assert_eq!(outcome(&undecided), Outcome::Inconclusive);
}

#[test]
fn a_stored_no_gain_reason_reads_as_numbers_and_says_the_interval_is_not_above_zero() {
    let below = Reason::NoDevGain {
        gain: Some(-0.1875),
        low: -0.31,
        high: -0.06,
    };
    assert_eq!(
        below.to_string(),
        "no dev gain shown: gain -0.1875, 95% interval [-0.3100, -0.0600] is not above 0"
    );
    let unknown = Reason::NoDevGain {
        gain: None,
        low: -0.1,
        high: 0.2,
    };
    assert!(unknown.to_string().contains("gain unreported"), "{unknown}");
}

/// A release verdict as the examiner writes it (`bench.release/1`): the
/// configuration whose model is the candidate, the criterion it was held to,
/// the sealed collection and whether the criterion holds.
fn release_verdict(holds: bool) -> Value {
    signed_by(
        &examiner(),
        &json!({
            "schema": "bench.release/1", "role": "release",
            "configuration": {"schema": "bench.configuration/1", "harness_package": null,
                              "model": {"served_by": "brain", "id": "student",
                                        "base_digest": "sha256:aa", "adapter_digest": CANDIDATE,
                                        "proof": "served"},
                              "sven_sha256": "bb"},
            "configuration_sha256": "cc",
            "criterion": {"schema": "bench.criterion/1", "id": "commercial-leads.precision-at-10",
                          "statistic": "clustered-mean-reward", "threshold": 0.7, "alpha": ALPHA,
                          "min_items": 40, "min_families": 8, "limitations": "", "veto": []},
            "collection": {"name": "commercial-leads", "exam_sha256": "dd", "items": 60, "sealed": true},
            "valid": true, "invalid_reasons": [],
            "estimate": {"mean": 0.82, "lower_bound": 0.74, "design_effect": 1.3},
            "holds": holds, "integrity_flags": [],
            "burn": {"exam_sha256": "dd", "candidate": "cc", "predecessor": null},
        }),
    )
}

#[test]
fn a_release_verdict_is_the_candidates_absolute_verdict_with_no_predecessor() {
    // The champion it would replace does not enter an absolute criterion.
    let against_champion = Pair {
        candidate: Some(CANDIDATE.into()),
        predecessor: Some("sha256:00".into()),
    };
    let held = verify(
        &release_verdict(true),
        &key(),
        &against_champion,
        ALPHA,
        Role::Sealed,
    )
    .unwrap();
    assert_eq!(held.outcome(), Outcome::Promote);
    assert_eq!(held.aggregate().collection, "commercial-leads");
    assert!(held.aggregate().sealed);
    let missed = verify(
        &release_verdict(false),
        &key(),
        &pair(),
        ALPHA,
        Role::Sealed,
    )
    .unwrap();
    assert_eq!(missed.outcome(), Outcome::Reject);

    let other = Pair {
        candidate: Some("sha256:22".into()),
        predecessor: None,
    };
    assert!(matches!(
        verify(&release_verdict(true), &key(), &other, ALPHA, Role::Sealed).unwrap_err(),
        Rejection::Candidate { .. }
    ));
    let invalid = edited(release_verdict(true), |d| {
        d["valid"] = json!(false);
        d["invalid_reasons"] = json!(["configuration: 5 items without a log"]);
    });
    assert!(matches!(
        verify(&invalid, &key(), &pair(), ALPHA, Role::Sealed).unwrap_err(),
        Rejection::Invalid { .. }
    ));
    let mut forged = release_verdict(true);
    forged["holds"] = json!(true);
    forged["estimate"]["lower_bound"] = json!(0.9);
    assert_eq!(
        verify(&forged, &key(), &pair(), ALPHA, Role::Sealed).unwrap_err(),
        Rejection::BadSignature
    );
}
