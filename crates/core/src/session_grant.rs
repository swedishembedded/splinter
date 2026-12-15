// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or tenant isolation for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The usage record a session's producer files in the trajectory's `extra`,
//! read as terms.
//!
//! A host that runs an agent for a customer records, when the execution
//! happens, whether what was said and done may be learned from, and the
//! reference of the terms that granted it. sven writes it as
//! `extra.sven.usage_record`:
//!
//! ```json
//! {"sven": {"usage_record": {"training": true, "terms": "terms-2026-12"}}}
//! ```
//!
//! `terms` is the grant reference: what a withdrawal names. A host that
//! knows more may add `owner_ref` (an opaque tenant id), `scope` (`shared`
//! or `tenant_only`) and `expires_at` (a UTC instant); absent, the record
//! is unscoped (the owner's own model only) and does not expire.
//!
//! No record is no consent: the reader returns nothing and the caller states
//! the session's terms as unknown. A record is read strictly: a value it does
//! not define, or an allowance that names no terms (nothing a withdrawal
//! could name), is refused rather than guessed at, since a misread
//! allowance would train on data nobody agreed to. Keys the reader does not
//! know stay in the record, which the session's origin keeps verbatim; only
//! what decides use becomes [`Terms`].

use atif::Trajectory;
use serde::Deserialize;

use crate::consent::{Consent, Scope};
use crate::terms::{Permission, Terms};

/// Where the record sits under `extra`: `extra.<namespace>.<name>`.
pub const USAGE_RECORD: &str = "sven.usage_record";

#[derive(Debug, Deserialize)]
struct UsageRecord {
    /// Whether the execution may be trained on.
    training: bool,
    /// The reference of the terms that granted it.
    #[serde(default)]
    terms: Option<String>,
    #[serde(default)]
    owner_ref: Option<String>,
    #[serde(default)]
    scope: Option<Scope>,
    #[serde(default)]
    expires_at: Option<String>,
}

/// Why a usage record cannot be read.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum UsageRecordError {
    /// The record is not the shape this reader knows.
    #[error("the usage record ({USAGE_RECORD}) is unreadable: {0}")]
    Unreadable(String),
    /// An allowance with no terms reference to withdraw it by.
    #[error("the usage record ({USAGE_RECORD}) allows training but names no terms")]
    NoGrant,
    /// The expiry is not a UTC instant.
    #[error("the usage record ({USAGE_RECORD}): {0}")]
    Expiry(String),
}

/// The terms of a session nobody stated anything about: every axis unknown,
/// under a consent that names no grant and no owner and limits the result to
/// the owner's own model. The consent is what marks the terms as those of a
/// recorded session, whose unknown training refuses a training run
/// ([`crate::terms::training_refusal`]).
#[must_use]
pub fn unstated_session() -> Terms {
    let mut terms = Terms::unknown("unstated");
    terms.consent = Some(Consent {
        grant_ref: None,
        owner_ref: None,
        scope: Scope::TenantOnly,
        expires_at: None,
    });
    terms
}

/// The terms the trajectory's usage record states, or `None` when it has
/// none. `training` is the training axis (`false` forbids it); commercial
/// use and redistribution stay unknown, since a usage record grants neither.
pub fn usage_terms(trajectory: &Trajectory) -> Result<Option<Terms>, UsageRecordError> {
    let Some(value) = trajectory
        .extra
        .as_ref()
        .and_then(|extra| extra.get("sven"))
        .and_then(|sven| sven.get("usage_record"))
    else {
        return Ok(None);
    };
    let record: UsageRecord = serde_json::from_value(value.clone())
        .map_err(|e| UsageRecordError::Unreadable(e.to_string()))?;
    let grant_ref = record.terms.filter(|g| !g.trim().is_empty());
    if record.training && grant_ref.is_none() {
        return Err(UsageRecordError::NoGrant);
    }
    let consent = Consent {
        grant_ref: grant_ref.clone(),
        owner_ref: record.owner_ref,
        // A record that states no scope is not known to be shareable.
        scope: record.scope.unwrap_or(Scope::TenantOnly),
        expires_at: record.expires_at,
    };
    consent.validate().map_err(UsageRecordError::Expiry)?;
    let name = grant_ref.map_or_else(
        || "usage record".to_string(),
        |grant| format!("grant {grant}"),
    );
    let mut terms = Terms::unknown(name);
    terms.training = if record.training {
        Permission::Allowed
    } else {
        Permission::Forbidden
    };
    terms.consent = Some(consent);
    Ok(Some(terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terms::Use;
    use serde_json::{json, Value};

    /// A trajectory whose root `extra` is `extra`, as the producer wrote it.
    fn session(extra: Option<Value>) -> Trajectory {
        let mut value = json!({
            "schema_version": "ATIF-v1.7",
            "session_id": "s-1",
            "agent": {"name": "sven", "version": "1"},
            "steps": [{"step_id": 1, "source": "user", "message": "hi"}]
        });
        if let Some(extra) = extra {
            value["extra"] = extra;
        }
        serde_json::from_value(value).expect("a valid trajectory")
    }

    fn recorded(usage: Value) -> Trajectory {
        session(Some(json!({"sven": {"usage_record": usage}})))
    }

    #[test]
    fn the_record_sven_writes_allows_training_under_its_terms_and_nothing_more() {
        // The literal sven's own harness test asserts its trajectory carries.
        let terms = usage_terms(&session(Some(json!({
            "sven": {"usage_record": { "training": true, "terms": "terms-2026-12" }},
            "harness": {"plan_digest": "sha256:0"}
        }))))
        .unwrap()
        .unwrap();
        assert!(terms.permits(Use::Training).is_ok());
        assert!(terms.permits(Use::CommercialUse).is_err());
        assert!(terms.permits(Use::Redistribution).is_err());
        let consent = terms.consent.unwrap();
        assert_eq!(consent.grant_ref.as_deref(), Some("terms-2026-12"));
        assert_eq!(consent.owner_ref, None);
        assert_eq!(consent.scope, Scope::TenantOnly, "unscoped is owner-only");
        assert_eq!(consent.expires_at, None, "no expiry stated, none applies");
    }

    #[test]
    fn a_host_may_scope_the_record_to_an_owner_and_an_expiry() {
        let terms = usage_terms(&recorded(json!({
            "training": true, "terms": "g-7", "scope": "shared",
            "owner_ref": "tenant-a", "expires_at": "2027-06-01T00:00:00Z",
            "execution_id": "e-1"
        })))
        .unwrap()
        .unwrap();
        let consent = terms.consent.unwrap();
        assert_eq!(consent.owner_ref.as_deref(), Some("tenant-a"));
        assert_eq!(consent.scope, Scope::Shared);
        assert_eq!(consent.expires_at.as_deref(), Some("2027-06-01T00:00:00Z"));
    }

    #[test]
    fn no_record_states_nothing_and_a_refusal_forbids() {
        assert_eq!(usage_terms(&session(None)), Ok(None));
        let denied = usage_terms(&recorded(json!({"training": false})))
            .unwrap()
            .unwrap();
        assert_eq!(denied.training, Permission::Forbidden);
        assert_eq!(denied.consent.unwrap().scope, Scope::TenantOnly);
    }

    #[test]
    fn a_record_that_cannot_be_trusted_is_refused_not_guessed() {
        for bad in [
            json!({"training": "yes"}),
            json!({"training": "allowed", "terms": "t"}),
            json!({"terms": "t"}),
            json!({"training": true}),
            json!({"training": true, "terms": " "}),
            json!({"training": true, "terms": "t", "scope": "world"}),
            json!({"training": true, "terms": "t", "expires_at": "soon"}),
            json!(true),
        ] {
            assert!(
                usage_terms(&recorded(bad.clone())).is_err(),
                "{bad} must be refused"
            );
        }
    }
}
