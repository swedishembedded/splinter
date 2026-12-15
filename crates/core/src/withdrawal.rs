// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or deletion obligations for model improvement, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Withdrawals: what an owner took back, and the rule that keeps it out of
//! every dataset built afterwards.
//!
//! A [`Withdrawal`] names what was withdrawn: a grant (everything taken in
//! under that grant reference), one session file by the digest of its bytes,
//! or one source. It is a record kept beside the data, never an edit of it:
//! a dataset made before the withdrawal still holds the records, and a model
//! trained on it still holds what it learned. What a withdrawal guarantees is
//! that a dataset made after it contains none of what it names, and says how
//! many records it left out for that reason.

use serde::{Deserialize, Serialize};

use crate::digest::Digest;
use crate::experience::ExperienceId;
use crate::source::SourceId;
use crate::terms::Terms;

/// What was withdrawn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "by", rename_all = "snake_case")]
pub enum Withdrawn {
    /// Everything taken in under the grant `grant_ref`.
    Grant {
        /// The grant reference ([`crate::consent::Consent::grant_ref`]).
        grant_ref: String,
    },
    /// One session file, by the SHA-256 of its bytes as read.
    Session {
        /// The digest.
        sha256: Digest,
    },
    /// One stored source.
    Source {
        /// Its id.
        source: SourceId,
    },
}

impl Withdrawn {
    /// Whether data taken in under `terms` is named: its consent names this
    /// grant.
    #[must_use]
    pub fn covers_terms(&self, terms: &Terms) -> bool {
        let Self::Grant { grant_ref } = self else {
            return false;
        };
        terms
            .consent
            .as_ref()
            .and_then(|consent| consent.grant_ref.as_deref())
            .is_some_and(|grant| grant == grant_ref)
    }

    /// Whether the session file with digest `sha256` is named, itself or by
    /// the grant its `terms` name.
    #[must_use]
    pub fn covers_session(&self, sha256: &Digest, terms: &Terms) -> bool {
        self.covers_terms(terms) || matches!(self, Self::Session { sha256: s } if s == sha256)
    }

    /// Whether the source `id`, stored under `terms` (`None` when it states
    /// none), is named, itself or by its grant.
    #[must_use]
    pub fn covers_source(&self, id: &SourceId, terms: Option<&Terms>) -> bool {
        terms.is_some_and(|t| self.covers_terms(t))
            || matches!(self, Self::Source { source } if source == id)
    }
}

/// One withdrawal, as it was recorded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Withdrawal {
    /// What was withdrawn.
    pub withdrawn: Withdrawn,
    /// When it was recorded, from the injected clock.
    pub at: String,
    /// Why, in the words of whoever recorded it; may be empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Every withdrawal on record: what a dataset build asks about each record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Withdrawals(Vec<Withdrawal>);

impl Withdrawals {
    /// The withdrawals `records` are.
    #[must_use]
    pub fn new(records: Vec<Withdrawal>) -> Self {
        Self(records)
    }

    /// The withdrawals, in the order they were recorded.
    #[must_use]
    pub fn records(&self) -> &[Withdrawal] {
        &self.0
    }

    /// Whether nothing is withdrawn.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether data taken in under `terms` is withdrawn: its consent names a
    /// grant that was.
    #[must_use]
    pub fn covers_terms(&self, terms: &Terms) -> bool {
        self.0.iter().any(|w| w.withdrawn.covers_terms(terms))
    }

    /// Whether the session file with digest `sha256` is withdrawn, itself or
    /// by the grant its `terms` name.
    #[must_use]
    pub fn covers_session(&self, sha256: &Digest, terms: &Terms) -> bool {
        self.0
            .iter()
            .any(|w| w.withdrawn.covers_session(sha256, terms))
    }

    /// Whether the source `id`, stored under `terms` (`None` when it states
    /// none), is withdrawn, itself or by its grant.
    #[must_use]
    pub fn covers_source(&self, id: &SourceId, terms: Option<&Terms>) -> bool {
        self.0.iter().any(|w| w.withdrawn.covers_source(id, terms))
    }
}

/// What one erasure took out, as lineage metadata without content: the ids
/// of the erased sources and experiences and the facts a withdrawal is
/// matched against (grant terms, session digests, part content digests).
/// Kept beside the withdrawals, never rewritten, so what descended from an
/// erased record can still be found after its record is gone.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasureRecord {
    /// When it was recorded, from the injected clock.
    pub at: String,
    /// The erased sources.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<ErasedSource>,
    /// The erased experiences.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub experiences: Vec<ErasedExperience>,
}

/// An erased source's lineage metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasedSource {
    /// Its id.
    pub id: SourceId,
    /// The terms it was stored under; `None` when it stated none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terms: Option<Terms>,
    /// The content digest of each of its parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contents: Vec<Digest>,
}

impl ErasedSource {
    /// Whether `withdrawn` names this source, itself or by its grant.
    #[must_use]
    pub fn covered_by(&self, withdrawn: &Withdrawn) -> bool {
        withdrawn.covers_source(&self.id, self.terms.as_ref())
    }
}

/// An erased experience's lineage metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasedExperience {
    /// Its id.
    pub id: ExperienceId,
    /// Each intake statement it carried: the session file's digest and the
    /// terms it was taken in under.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intakes: Vec<(Digest, Terms)>,
    /// The sources its evidence lay in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceId>,
}

impl ErasedExperience {
    /// Whether `withdrawn` names a session this experience was taken in
    /// from (`grounded` answers for the sources its evidence lay in).
    #[must_use]
    pub fn covered_by(&self, withdrawn: &Withdrawn, grounded: impl Fn(&SourceId) -> bool) -> bool {
        self.intakes
            .iter()
            .any(|(sha256, terms)| withdrawn.covers_session(sha256, terms))
            || self.sources.iter().any(grounded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consent::{Consent, Scope};
    use crate::terms::UsagePolicy;

    fn granted(reference: &str) -> Terms {
        Terms {
            consent: Some(Consent {
                grant_ref: Some(reference.into()),
                owner_ref: None,
                scope: Scope::TenantOnly,
                expires_at: None,
            }),
            ..UsagePolicy::Redistributable.terms(reference)
        }
    }

    fn record(withdrawn: Withdrawn) -> Withdrawal {
        Withdrawal {
            withdrawn,
            at: "2026-12-14T00:00:00.000Z".into(),
            reason: String::new(),
        }
    }

    #[test]
    fn a_withdrawal_covers_exactly_what_it_names() {
        let file = Digest::sha256_of(b"session");
        let other = Digest::sha256_of(b"another");
        let withdrawals = Withdrawals::new(vec![
            record(Withdrawn::Grant {
                grant_ref: "g-1".into(),
            }),
            record(Withdrawn::Session {
                sha256: other.clone(),
            }),
        ]);
        assert!(withdrawals.covers_session(&file, &granted("g-1")));
        assert!(!withdrawals.covers_session(&file, &granted("g-2")));
        assert!(withdrawals.covers_session(&other, &granted("g-2")));
        assert!(!withdrawals.covers_session(&file, &UsagePolicy::Redistributable.terms("own")));
        assert!(Withdrawals::default().is_empty());
    }

    #[test]
    fn a_source_is_withdrawn_by_its_id_or_its_grant() {
        let id = SourceId(Digest::of(b"source"));
        let by_id = Withdrawals::new(vec![record(Withdrawn::Source { source: id.clone() })]);
        assert!(by_id.covers_source(&id, None));
        assert!(!by_id.covers_source(&SourceId(Digest::of(b"x")), None));
        let by_grant = Withdrawals::new(vec![record(Withdrawn::Grant {
            grant_ref: "g-1".into(),
        })]);
        assert!(by_grant.covers_source(&id, Some(&granted("g-1"))));
        assert!(!by_grant.covers_source(&id, None));
    }
}
