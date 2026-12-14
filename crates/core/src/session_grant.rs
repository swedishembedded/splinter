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
//! happens, whether what was said and done may be learned from:
//!
//! ```json
//! {"sven": {"usage": {
//!   "training": "allowed",
//!   "grant_ref": "grant-7", "scope": "tenant_only", "owner_ref": "tenant-a",
//!   "expires_at": "2027-06-01T00:00:00Z",
//!   "product_id": "p", "product_version": "1", "execution_id": "e-1"
//! }}}
//! ```
//!
//! No record is no consent: the reader returns nothing and the caller states
//! the session's terms as unknown. A record is read strictly: a value it does
//! not define, or an allowance that names no grant (nothing a withdrawal
//! could name), is refused rather than guessed at, since a misread
//! allowance would train on data nobody agreed to. The product and
//! execution fields stay in the record, which the session's origin keeps
//! verbatim; only what decides use becomes [`Terms`].

use atif::Trajectory;
use serde::Deserialize;

use crate::consent::{Consent, Scope};
use crate::terms::{Permission, Terms};

/// Where the record sits under `extra`: `extra.<namespace>.<name>`.
pub const USAGE_RECORD: &str = "sven.usage";

/// Whether the record lets the execution be trained on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Training {
    Allowed,
    Denied,
}

#[derive(Debug, Deserialize)]
struct UsageRecord {
    training: Training,
    #[serde(default)]
    grant_ref: Option<String>,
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
    /// An allowance with no grant to withdraw it by.
    #[error("the usage record ({USAGE_RECORD}) allows training but names no grant_ref")]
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
/// none. Allowed or denied is the training axis; commercial use and
/// redistribution stay unknown, since a usage record grants neither.
pub fn usage_terms(trajectory: &Trajectory) -> Result<Option<Terms>, UsageRecordError> {
    let Some(value) = trajectory
        .extra
        .as_ref()
        .and_then(|extra| extra.get("sven"))
        .and_then(|sven| sven.get("usage"))
    else {
        return Ok(None);
    };
    let record: UsageRecord = serde_json::from_value(value.clone())
        .map_err(|e| UsageRecordError::Unreadable(e.to_string()))?;
    let grant_ref = record.grant_ref.filter(|g| !g.trim().is_empty());
    if record.training == Training::Allowed && grant_ref.is_none() {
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
    terms.training = match record.training {
        Training::Allowed => Permission::Allowed,
        Training::Denied => Permission::Forbidden,
    };
    terms.consent = Some(consent);
    Ok(Some(terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terms::Use;
    use serde_json::{json, Value};

    fn session(usage: Option<Value>) -> Trajectory {
        let mut value = json!({
            "schema_version": "ATIF-v1.7",
            "session_id": "s-1",
            "agent": {"name": "sven", "version": "1"},
            "steps": [{"step_id": 1, "source": "user", "message": "hi"}]
        });
        if let Some(usage) = usage {
            value["extra"] = json!({"sven": {"usage": usage}});
        }
        serde_json::from_value(value).expect("a valid trajectory")
    }

    #[test]
    fn an_allowing_record_states_training_allowed_under_its_grant_and_nothing_more() {
        let terms = usage_terms(&session(Some(json!({
            "training": "allowed", "grant_ref": "g-7", "scope": "shared",
            "owner_ref": "tenant-a", "product_id": "p", "execution_id": "e-1"
        }))))
        .unwrap()
        .unwrap();
        assert!(terms.permits(Use::Training).is_ok());
        assert!(terms.permits(Use::CommercialUse).is_err());
        assert!(terms.permits(Use::Redistribution).is_err());
        let consent = terms.consent.unwrap();
        assert_eq!(consent.grant_ref.as_deref(), Some("g-7"));
        assert_eq!(consent.owner_ref.as_deref(), Some("tenant-a"));
        assert_eq!(consent.scope, Scope::Shared);
    }

    #[test]
    fn no_record_states_nothing_and_a_denial_forbids() {
        assert_eq!(usage_terms(&session(None)), Ok(None));
        let denied = usage_terms(&session(Some(json!({"training": "denied"}))))
            .unwrap()
            .unwrap();
        assert_eq!(denied.training, Permission::Forbidden);
        assert_eq!(denied.consent.unwrap().scope, Scope::TenantOnly);
    }

    #[test]
    fn a_record_that_cannot_be_trusted_is_refused_not_guessed() {
        for bad in [
            json!({"training": "yes"}),
            json!({"training": "allowed"}),
            json!({"training": "allowed", "grant_ref": " "}),
            json!({"training": "allowed", "grant_ref": "g", "scope": "world"}),
            json!({"training": "allowed", "grant_ref": "g", "expires_at": "soon"}),
            json!("allowed"),
        ] {
            assert!(
                usage_terms(&session(Some(bad.clone()))).is_err(),
                "{bad} must be refused"
            );
        }
    }
}
