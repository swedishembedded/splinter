// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or tenant isolation for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The consent a person or tenant gave for data to be learned from: whose it
//! is, for whom the result may be used, until when, and the grant that
//! records it.
//!
//! [`Terms`](crate::terms::Terms) says what a licence permits; a [`Consent`]
//! says what one grant permits, and so carries what a licence has no
//! place for: an owner, a [`Scope`] (the owner's own model or the shared
//! one), an expiry, and the reference a withdrawal is keyed by. It is part of
//! the terms and therefore of a source's address; terms that carry none
//! serialize exactly as they did before consent existed, so no stored source
//! changes its id.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// For whom what is learned from the data may be used. Ordered by how much it
/// restricts: the greater is the more restrictive.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// The model that improves may be shared across tenants.
    Shared,
    /// Only the owner's own model may improve from it.
    TenantOnly,
}

/// One grant of consent, or the strongest restriction of several.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Consent {
    /// The reference of the grant that recorded it; what a withdrawal names.
    /// `None` on the combination of several grants, which have no one grant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grant_ref: Option<String>,
    /// An opaque identifier of whose data it is, carrying no personal data.
    /// `None` when several owners' data is combined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_ref: Option<String>,
    /// For whom the result may be used.
    pub scope: Scope,
    /// The UTC instant (`YYYY-MM-DDTHH:MM:SS` with optional fraction, then
    /// `Z`) after which the consent no longer covers training; `None` for
    /// no expiry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

impl Consent {
    /// Whether `expires_at` is a UTC instant in the form the clock writes.
    pub fn validate(&self) -> Result<(), String> {
        match &self.expires_at {
            Some(at) if !is_utc_instant(at) => Err(format!(
                "expiry {at:?} is not a UTC instant like 2027-01-31T00:00:00Z"
            )),
            _ => Ok(()),
        }
    }

    /// Whether the consent has expired at `now` (a UTC instant in the form of
    /// [`crate::clock::utc_now`]). Compared to the second.
    #[must_use]
    pub fn expired_at(&self, now: &str) -> bool {
        self.expires_at
            .as_deref()
            .is_some_and(|at| seconds_of(at) <= seconds_of(now))
    }

    /// The consent covering data under all of `parts`: the most restrictive
    /// scope, the earliest expiry, and the grant and owner only when every
    /// part names the same one. A part is `None` when it states none: its
    /// scope is unknown, which counts as [`Scope::TenantOnly`].
    #[must_use]
    pub fn combine(parts: &[Option<&Consent>]) -> Option<Consent> {
        if parts.iter().all(Option::is_none) {
            return None;
        }
        let same = |pick: fn(&Consent) -> &Option<String>| -> Option<String> {
            let first = pick(parts.first().copied().flatten()?).clone()?;
            parts
                .iter()
                .all(|p| p.is_some_and(|c| pick(c).as_ref() == Some(&first)))
                .then_some(first)
        };
        let scope = parts
            .iter()
            .map(|p| p.map_or(Scope::TenantOnly, |c| c.scope))
            .max()?;
        let expires_at = parts
            .iter()
            .filter_map(|p| p.and_then(|c| c.expires_at.as_ref()))
            .min_by_key(|at| seconds_of(at))
            .cloned();
        Some(Consent {
            grant_ref: same(|c| &c.grant_ref),
            owner_ref: same(|c| &c.owner_ref),
            scope,
            expires_at,
        })
    }
}

/// The instant up to the second: the first 19 characters of a UTC stamp.
fn seconds_of(instant: &str) -> &str {
    instant.get(..19).unwrap_or(instant)
}

fn is_utc_instant(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 20 || bytes.last() != Some(&b'Z') {
        return false;
    }
    let shape_ok = bytes[..19].iter().enumerate().all(|(i, b)| match i {
        4 | 7 => *b == b'-',
        10 => *b == b'T',
        13 | 16 => *b == b':',
        _ => b.is_ascii_digit(),
    });
    let fraction = &bytes[19..bytes.len() - 1];
    let fraction_ok = fraction.is_empty()
        || (fraction[0] == b'.'
            && fraction.len() > 1
            && fraction[1..].iter().all(u8::is_ascii_digit));
    shape_ok && fraction_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant(reference: &str, scope: Scope, expires_at: Option<&str>) -> Consent {
        Consent {
            grant_ref: Some(reference.into()),
            owner_ref: Some("tenant-a".into()),
            scope,
            expires_at: expires_at.map(str::to_string),
        }
    }

    #[test]
    fn combining_grants_keeps_the_strongest_restriction_of_each_axis() {
        let shared = grant("g1", Scope::Shared, Some("2027-06-01T00:00:00Z"));
        let own = grant("g2", Scope::TenantOnly, Some("2027-01-01T00:00:00Z"));
        let both = Consent::combine(&[Some(&shared), Some(&own)]).unwrap();
        assert_eq!(both.scope, Scope::TenantOnly);
        assert_eq!(both.expires_at.as_deref(), Some("2027-01-01T00:00:00Z"));
        assert_eq!(both.grant_ref, None, "two grants are no one grant");
        assert_eq!(both.owner_ref.as_deref(), Some("tenant-a"));

        let twice = Consent::combine(&[Some(&shared), Some(&shared)]).unwrap();
        assert_eq!(twice, shared);

        // A part that states no consent has no known scope: it never widens.
        let partial = Consent::combine(&[Some(&shared), None]).unwrap();
        assert_eq!(partial.scope, Scope::TenantOnly);
        assert_eq!(partial.grant_ref, None);
        assert_eq!(Consent::combine(&[None, None]), None);
    }

    #[test]
    fn a_consent_expires_at_its_instant_and_a_malformed_expiry_is_refused() {
        let consent = grant("g1", Scope::Shared, Some("2027-01-01T00:00:00Z"));
        assert!(!consent.expired_at("2026-12-31T23:59:59.999Z"));
        assert!(consent.expired_at("2027-01-01T00:00:00.000Z"));
        assert!(!grant("g1", Scope::Shared, None).expired_at("2999-01-01T00:00:00.000Z"));
        assert!(consent.validate().is_ok());
        for bad in ["2027-01-01", "tomorrow", "2027-01-01T00:00:00+02:00"] {
            let consent = grant("g1", Scope::Shared, Some(bad));
            assert!(consent.validate().is_err(), "{bad} must be refused");
        }
    }
}
