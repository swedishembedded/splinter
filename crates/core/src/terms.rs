// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The terms data came under, carried from a source to every dataset and
//! release made from it.
//!
//! Access to research data is not permission to use it for anything: one
//! cohort forbids commercial use, another forbids redistribution, a third
//! allows training only under an approved project. A [`Terms`] states, per
//! kind of use, whether it is allowed, forbidden or unknown; combining the
//! terms of several sources keeps the most restrictive of each, and
//! "unknown" never permits - an unread licence is not a granted one.
//!
//! A source states its terms as one of five machine-readable
//! [`UsagePolicy`] labels, each a fixed setting of the three axes
//! ([`UsagePolicy::terms`]); a dataset, a training run, a candidate and a
//! release carry the combination of everything they were made from
//! ([`combine_stated`]), so the strongest restriction of any ancestor is the
//! one that binds. Whether a release may be handed to others is decided from
//! those terms by [`Terms::permits_unrestricted_release`].

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::consent::{Consent, Scope};

/// Whether one kind of use is permitted.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Permission {
    /// Explicitly allowed.
    Allowed,
    /// Not stated, or not yet read: treated as not allowed.
    Unknown,
    /// Explicitly forbidden.
    Forbidden,
}

/// A kind of use a campaign makes of data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    /// Training a model on it.
    Training,
    /// Releasing a model trained on it for commercial use.
    CommercialUse,
    /// Passing the data, or a dataset built from it, to others.
    Redistribution,
}

/// The usage-policy classification a source's data is under: the label a
/// person states, mapped by [`UsagePolicy::terms`] onto the three axes of
/// [`Terms`]. The mapping is a decision recorded here, not inferred:
///
/// | label | training | commercial use | redistribution |
/// |---|---|---|---|
/// | `redistributable` | allowed | allowed | allowed |
/// | `research_only` | allowed | forbidden | forbidden |
/// | `noncommercial` | allowed | forbidden | allowed |
/// | `restricted_DUA` | allowed | forbidden | forbidden, plus the condition that the data use agreement governs every use |
/// | `unknown` | unknown | unknown | unknown |
///
/// `unknown` fails closed: no axis is allowed, so no release made from it is
/// distributable. A label allows training only where the data holder permits
/// it; a source whose licence forbids training has no label here and is
/// stated as explicit [`Terms`] instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum UsagePolicy {
    /// Free to use, release and pass on.
    #[serde(rename = "redistributable")]
    Redistributable,
    /// Research use only: no commercial use, no redistribution.
    #[serde(rename = "research_only")]
    ResearchOnly,
    /// Any non-commercial use; may be passed on.
    #[serde(rename = "noncommercial")]
    Noncommercial,
    /// Held under a data use agreement that restricts every use.
    #[serde(rename = "restricted_DUA")]
    RestrictedDua,
    /// Not stated or not read.
    #[serde(rename = "unknown")]
    Unknown,
}

impl UsagePolicy {
    /// Every label, in the order the table above lists them.
    pub const ALL: [UsagePolicy; 5] = [
        UsagePolicy::Redistributable,
        UsagePolicy::ResearchOnly,
        UsagePolicy::Noncommercial,
        UsagePolicy::RestrictedDua,
        UsagePolicy::Unknown,
    ];

    /// The label as it is written in data and on a command line.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Redistributable => "redistributable",
            Self::ResearchOnly => "research_only",
            Self::Noncommercial => "noncommercial",
            Self::RestrictedDua => "restricted_DUA",
            Self::Unknown => "unknown",
        }
    }

    /// The label written as `text`, or why it is not one.
    pub fn parse(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|p| p.as_str() == text)
            .ok_or_else(|| {
                let known: Vec<&str> = Self::ALL.iter().map(|p| p.as_str()).collect();
                format!(
                    "{text:?} is not a usage policy; the labels are {}",
                    known.join(", ")
                )
            })
    }

    /// The terms this label states for the data called `name`.
    #[must_use]
    pub fn terms(self, name: impl Into<String>) -> Terms {
        use Permission::{Allowed, Forbidden, Unknown};
        let (training, commercial_use, redistribution) = match self {
            Self::Redistributable => (Allowed, Allowed, Allowed),
            Self::ResearchOnly | Self::RestrictedDua => (Allowed, Forbidden, Forbidden),
            Self::Noncommercial => (Allowed, Forbidden, Allowed),
            Self::Unknown => (Unknown, Unknown, Unknown),
        };
        let conditions = if self == Self::RestrictedDua {
            vec![DUA_CONDITION.to_string()]
        } else {
            Vec::new()
        };
        Terms {
            name: name.into(),
            training,
            commercial_use,
            redistribution,
            conditions,
            consent: None,
        }
    }
}

/// The condition `restricted_DUA` terms carry, and what marks terms (alone or
/// combined with others') as covering data under a data use agreement.
const DUA_CONDITION: &str = "the data use agreement governs every use";

/// How widely a release may be handed on, as its maker asks and the manifest
/// records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Distribution {
    /// Kept where it was made, recording the restrictions on it. The default:
    /// nothing is distributed unless it is asked to be and allowed to be.
    #[default]
    Restricted,
    /// Handed to others and used commercially: every axis of the terms must
    /// be allowed ([`Terms::permits_unrestricted_release`]).
    Unrestricted,
}

/// The terms of one source, or of several combined.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Terms {
    /// What the terms are called (a licence, a data use agreement).
    pub name: String,
    /// Training a model on the data.
    pub training: Permission,
    /// Commercial use of what is built from it.
    pub commercial_use: Permission,
    /// Redistributing the data or derived datasets.
    pub redistribution: Permission,
    /// Conditions that travel with every use (attribution, citation,
    /// disclosure rules).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<String>,
    /// The consent a grant recorded for the data, when the terms come from
    /// one ([`Consent`]); `None` for a licence. Left out of the canonical
    /// form when unset, so terms stated before consent existed keep their
    /// address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consent: Option<Consent>,
}

impl Terms {
    /// Terms of public-domain data: every use allowed.
    #[must_use]
    pub fn public_domain(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            training: Permission::Allowed,
            commercial_use: Permission::Allowed,
            redistribution: Permission::Allowed,
            conditions: Vec::new(),
            consent: None,
        }
    }

    /// Terms that state nothing, named `name`: every axis unknown, so nothing
    /// is permitted. What data with no stated terms is treated as.
    #[must_use]
    pub fn unknown(name: impl Into<String>) -> Self {
        UsagePolicy::Unknown.terms(name)
    }

    /// `Ok` when a release made under these terms may be handed to others
    /// and used commercially: training, commercial use and redistribution
    /// are all allowed. Else every axis that is not, so the refusal names
    /// what to resolve.
    pub fn permits_unrestricted_release(&self) -> Result<(), String> {
        let blocked: Vec<String> = [Use::Training, Use::CommercialUse, Use::Redistribution]
            .into_iter()
            .filter_map(|u| match self.permission(u) {
                Permission::Allowed => None,
                p => Some(format!("{u:?} is {p:?}")),
            })
            .collect();
        if blocked.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "terms {:?} do not allow an unrestricted release: {}",
                self.name,
                blocked.join(", ")
            ))
        }
    }

    /// Whether the data these terms cover includes any under a data use
    /// agreement ([`UsagePolicy::RestrictedDua`]), alone or combined.
    #[must_use]
    pub fn is_restricted_dua(&self) -> bool {
        self.conditions.iter().any(|c| c == DUA_CONDITION)
    }

    /// The permission for `use_`.
    #[must_use]
    pub fn permission(&self, use_: Use) -> Permission {
        match use_ {
            Use::Training => self.training,
            Use::CommercialUse => self.commercial_use,
            Use::Redistribution => self.redistribution,
        }
    }

    /// `Ok` when `use_` is allowed, else why not.
    pub fn permits(&self, use_: Use) -> Result<(), String> {
        match self.permission(use_) {
            Permission::Allowed => Ok(()),
            p => Err(format!(
                "{}: {use_:?} is {p:?} under these terms",
                self.name
            )),
        }
    }

    /// `Ok` when `use_` is allowed at `now` (a UTC instant in the form of
    /// [`crate::clock::utc_now`]): [`Self::permits`], and the consent behind
    /// the terms, if any, has not expired.
    pub fn permits_at(&self, use_: Use, now: &str) -> Result<(), String> {
        self.permits(use_)?;
        match &self.consent {
            Some(consent) if consent.expired_at(now) => Err(format!(
                "{}: the consent expired at {}",
                self.name,
                consent.expires_at.as_deref().unwrap_or_default()
            )),
            _ => Ok(()),
        }
    }

    /// The terms of data drawn from all of `parts`: the most restrictive
    /// permission of each kind, every condition kept. `None` for no parts.
    #[must_use]
    pub fn combine(parts: &[Terms]) -> Option<Terms> {
        let first = parts.first()?;
        let mut out = first.clone();
        out.consent =
            Consent::combine(&parts.iter().map(|t| t.consent.as_ref()).collect::<Vec<_>>());
        for t in &parts[1..] {
            out.name = format!("{} + {}", out.name, t.name);
            out.training = out.training.max(t.training);
            out.commercial_use = out.commercial_use.max(t.commercial_use);
            out.redistribution = out.redistribution.max(t.redistribution);
            for c in &t.conditions {
                if !out.conditions.contains(c) {
                    out.conditions.push(c.clone());
                }
            }
        }
        Some(out)
    }
}

/// Which data a state root takes in: the rule that keeps one tenant's data
/// out of another's state and out of the shared one.
///
/// A tenant's root admits only data whose consent names that tenant as its
/// owner; the shared root admits only data whose consent allows the result to
/// be shared. Data under no consent (a licence, or sessions nobody stated)
/// is admitted by neither: its owner and scope are unknown.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "root", rename_all = "snake_case")]
pub enum Admission {
    /// Anything: a root of one person's own work. The default.
    Any,
    /// Only data owned by `owner_ref`.
    Tenant {
        /// The owner's opaque reference ([`Consent::owner_ref`]).
        owner_ref: String,
    },
    /// Only data whose consent has scope [`Scope::Shared`].
    Shared,
}

impl Admission {
    /// `Ok` when data under `terms` may be taken into a root with this rule,
    /// else why not.
    pub fn admits(&self, terms: &Terms) -> Result<(), String> {
        let consent = terms.consent.as_ref();
        match self {
            Self::Any => Ok(()),
            Self::Tenant { owner_ref } => match consent.and_then(|c| c.owner_ref.as_deref()) {
                Some(owner) if owner == owner_ref => Ok(()),
                Some(owner) => Err(format!(
                    "this state root takes in data of tenant {owner_ref} only; this is tenant {owner}'s"
                )),
                None => Err(format!(
                    "this state root takes in data of tenant {owner_ref} only; this names no owner"
                )),
            },
            Self::Shared => match consent {
                Some(c) if c.scope == Scope::Shared => Ok(()),
                Some(_) => Err("this state root takes in shareable data only; this is for its owner's model alone".into()),
                None => Err("this state root takes in shareable data only; this states no consent".into()),
            },
        }
    }
}

/// Why a model may not be trained on data under `terms` at `now` (a UTC
/// instant in the form of [`crate::clock::utc_now`]); `None` when it may.
///
/// Terms that are stated and do not allow training refuse it: forbidden by
/// the grant or licence, the consent behind them expired, or - for data
/// under a consent, that is a recorded session - unknown because nobody said.
/// A licence nobody read (unknown, with no consent) keeps its older meaning:
/// it stops an unrestricted release, not training. Data that no source states
/// terms for (tasks a campaign generated itself) is not refused here. The
/// refusal for unknown terms says how an owner states their own sessions.
#[must_use]
pub fn training_refusal(terms: Option<&Terms>, now: &str) -> Option<String> {
    let terms = terms?;
    if terms.training == Permission::Unknown && terms.consent.is_none() {
        return None;
    }
    let why = terms.permits_at(Use::Training, now).err()?;
    Some(if terms.training == Permission::Unknown {
        format!(
            "{why}. If these are your own sessions, state it when taking them in \
             (`--usage-policy redistributable` says every use is yours to give); \
             sessions from a customer carry their own record of what was granted"
        )
    } else {
        why
    })
}

/// The terms of something made from parts whose terms may not be stated:
/// `None` when no part states any (nothing is known, and the consumer treats
/// it as [`Terms::unknown`]); otherwise the combination, where a part that
/// states none counts as unknown, so one unread licence among stated ones
/// still fails closed.
#[must_use]
pub fn combine_stated<'a>(parts: impl IntoIterator<Item = Option<&'a Terms>>) -> Option<Terms> {
    let parts: Vec<Option<&Terms>> = parts.into_iter().collect();
    if parts.iter().all(Option::is_none) {
        return None;
    }
    let stated: Vec<Terms> = parts
        .into_iter()
        .map(|t| t.cloned().unwrap_or_else(|| Terms::unknown("unstated")))
        .collect();
    Terms::combine(&stated)
}

/// The terms of data made from parts that came under `policies` (`None`: a
/// part that states none), each distinct label counted once; see
/// [`combine_stated`].
#[must_use]
pub fn combine_policies(policies: impl IntoIterator<Item = Option<UsagePolicy>>) -> Option<Terms> {
    let mut distinct: Vec<Option<UsagePolicy>> = Vec::new();
    for policy in policies {
        if !distinct.contains(&policy) {
            distinct.push(policy);
        }
    }
    let terms: Vec<Option<Terms>> = distinct
        .into_iter()
        .map(|policy| policy.map(|p| p.terms(p.as_str())))
        .collect();
    combine_stated(terms.iter().map(Option::as_ref))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combining_keeps_the_most_restrictive_and_unknown_never_permits() {
        let survey = Terms::public_domain("survey");
        let cohort = Terms {
            name: "cohort DUA".into(),
            training: Permission::Allowed,
            commercial_use: Permission::Forbidden,
            redistribution: Permission::Forbidden,
            conditions: vec!["cite the cohort".into()],
            consent: None,
        };
        let unread = Terms {
            name: "trial".into(),
            training: Permission::Unknown,
            commercial_use: Permission::Allowed,
            redistribution: Permission::Allowed,
            conditions: vec![],
            consent: None,
        };
        let both = Terms::combine(&[survey.clone(), cohort.clone()]).unwrap();
        assert!(both.permits(Use::Training).is_ok());
        assert!(both.permits(Use::CommercialUse).is_err());
        assert_eq!(both.conditions, vec!["cite the cohort".to_string()]);
        let three = Terms::combine(&[survey.clone(), unread]).unwrap();
        assert_eq!(three.training, Permission::Unknown);
        assert!(three
            .permits(Use::Training)
            .unwrap_err()
            .contains("Unknown"));
        assert!(Terms::combine(&[]).is_none());
        assert!(survey.permits(Use::Redistribution).is_ok());
    }

    #[test]
    fn every_label_maps_to_fixed_axes_and_unknown_fails_closed() {
        let redistributable = UsagePolicy::Redistributable.terms("open");
        assert!(redistributable.permits_unrestricted_release().is_ok());
        for label in [
            UsagePolicy::ResearchOnly,
            UsagePolicy::Noncommercial,
            UsagePolicy::RestrictedDua,
            UsagePolicy::Unknown,
        ] {
            let terms = label.terms("data");
            assert!(
                terms.permits_unrestricted_release().is_err(),
                "{label:?} must not allow an unrestricted release"
            );
        }
        let unknown = UsagePolicy::Unknown.terms("unread");
        assert!(unknown.permits(Use::Training).is_err());
        assert!(unknown.permits(Use::Redistribution).is_err());
        assert_eq!(
            UsagePolicy::Noncommercial.terms("nc").redistribution,
            Permission::Allowed
        );
        assert!(!UsagePolicy::RestrictedDua
            .terms("dua")
            .conditions
            .is_empty());
        for label in UsagePolicy::ALL {
            assert_eq!(UsagePolicy::parse(label.as_str()), Ok(label));
            let json = serde_json::to_string(&label).unwrap();
            assert_eq!(json, format!("\"{}\"", label.as_str()));
        }
        assert!(UsagePolicy::parse("open")
            .unwrap_err()
            .contains("research_only"));
    }

    #[test]
    fn terms_unstated_anywhere_fail_closed_and_none_stated_stays_none() {
        let open = UsagePolicy::Redistributable.terms("open");
        assert!(combine_stated([None, None]).is_none());
        assert!(combine_stated([]).is_none());
        let mixed = combine_stated([Some(&open), None]).unwrap();
        assert_eq!(mixed.training, Permission::Unknown);
        assert!(mixed.permits_unrestricted_release().is_err());
        let both = combine_stated([Some(&open), Some(&open)]).unwrap();
        assert!(both.permits_unrestricted_release().is_ok());
    }

    #[test]
    fn policies_combine_by_label_and_one_unstated_part_fails_closed() {
        use UsagePolicy::{Noncommercial, Redistributable};
        assert_eq!(combine_policies([None, None]), None);
        let both = combine_policies([
            Some(Redistributable),
            Some(Noncommercial),
            Some(Noncommercial),
        ])
        .unwrap();
        assert_eq!(both.name, "redistributable + noncommercial");
        assert_eq!(both.commercial_use, Permission::Forbidden);
        let unstated = combine_policies([Some(Redistributable), None]).unwrap();
        assert_eq!(unstated.training, Permission::Unknown);
    }

    #[test]
    fn consent_travels_with_terms_and_stated_terms_keep_their_form() {
        let licence = UsagePolicy::Redistributable.terms("open");
        let json = serde_json::to_value(&licence).unwrap();
        assert!(
            json.get("consent").is_none(),
            "unset consent is not written"
        );

        let grant = |reference: &str, scope, expires: Option<&str>| Terms {
            consent: Some(Consent {
                grant_ref: Some(reference.into()),
                owner_ref: Some("tenant-a".into()),
                scope,
                expires_at: expires.map(str::to_string),
            }),
            ..UsagePolicy::Redistributable.terms(reference)
        };
        let shared = grant("g1", Scope::Shared, Some("2027-01-01T00:00:00Z"));
        let own = grant("g2", Scope::TenantOnly, None);
        let both = Terms::combine(&[shared.clone(), own]).unwrap();
        let consent = both.consent.as_ref().unwrap();
        assert_eq!(consent.scope, Scope::TenantOnly);
        assert_eq!(consent.expires_at.as_deref(), Some("2027-01-01T00:00:00Z"));

        assert!(shared
            .permits_at(Use::Training, "2026-12-31T00:00:00.000Z")
            .is_ok());
        let why = shared
            .permits_at(Use::Training, "2027-01-01T00:00:00.000Z")
            .unwrap_err();
        assert!(why.contains("expired"), "{why}");
        assert!(licence
            .permits_at(Use::Training, "2999-01-01T00:00:00.000Z")
            .is_ok());
    }

    #[test]
    fn training_is_refused_for_stated_terms_that_do_not_allow_it() {
        let now = "2026-12-14T00:00:00.000Z";
        assert_eq!(training_refusal(None, now), None);
        let open = UsagePolicy::Redistributable.terms("open");
        assert_eq!(training_refusal(Some(&open), now), None);
        let unread_licence = Terms::unknown("unread licence");
        assert_eq!(training_refusal(Some(&unread_licence), now), None);
        let session = crate::session_grant::unstated_session();
        let unknown = training_refusal(Some(&session), now).unwrap();
        assert!(unknown.contains("--usage-policy"), "{unknown}");
        let forbidden = Terms {
            training: Permission::Forbidden,
            ..open.clone()
        };
        let why = training_refusal(Some(&forbidden), now).unwrap();
        assert!(
            !why.contains("--usage-policy"),
            "no advice to override a denial: {why}"
        );
        let lapsed = Terms {
            consent: Some(Consent {
                grant_ref: Some("g".into()),
                owner_ref: None,
                scope: Scope::Shared,
                expires_at: Some("2026-12-01T00:00:00Z".into()),
            }),
            ..open
        };
        assert!(training_refusal(Some(&lapsed), now)
            .unwrap()
            .contains("expired"));
    }

    #[test]
    fn a_root_admits_only_what_its_rule_names() {
        let owned = |owner: &str, scope| Terms {
            consent: Some(Consent {
                grant_ref: Some("g".into()),
                owner_ref: Some(owner.into()),
                scope,
                expires_at: None,
            }),
            ..UsagePolicy::Redistributable.terms("grant")
        };
        let licence = UsagePolicy::Redistributable.terms("open");
        let a_shared = owned("tenant-a", Scope::Shared);
        let a_own = owned("tenant-a", Scope::TenantOnly);
        let tenant_a = Admission::Tenant {
            owner_ref: "tenant-a".into(),
        };
        assert!(tenant_a.admits(&a_own).is_ok() && tenant_a.admits(&a_shared).is_ok());
        assert!(tenant_a
            .admits(&owned("tenant-b", Scope::Shared))
            .unwrap_err()
            .contains("tenant-b"));
        assert!(
            tenant_a.admits(&licence).is_err(),
            "no consent names no owner"
        );

        assert!(Admission::Shared.admits(&a_shared).is_ok());
        assert!(Admission::Shared.admits(&a_own).is_err());
        assert!(Admission::Shared.admits(&licence).is_err());
        assert!(Admission::Any.admits(&licence).is_ok());
        assert!(Admission::Any.admits(&a_own).is_ok());
    }
}
