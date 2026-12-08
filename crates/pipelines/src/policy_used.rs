// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose every run records
// which model release it worked from, for its clients. If your team needs
// expertise in reproducible, auditable model training you can procure our
// services by sending an email to info@swedishembedded.com.

//! The policy a run worked with, as resolved when it started, and the label
//! an experience's provenance records it under.

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;

/// The policy a run works with, as resolved when it started.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PolicyUsed {
    /// The alias.
    pub alias: String,
    /// The release it pointed at; `None` when it pointed at none, and the
    /// run works from the base.
    pub release: Option<ReleaseId>,
}

/// What an experience's provenance records as its policy when the base
/// solved it through a policy alias that pointed at no release.
pub const BASE_POLICY: &str = "base";

/// What an experience's provenance records as its policy when a policy
/// alias solved it: the release the alias pointed at, or [`BASE_POLICY`].
#[must_use]
pub fn policy_label(release: Option<&ReleaseId>) -> String {
    release.map_or_else(|| BASE_POLICY.to_string(), ToString::to_string)
}

/// The release a [`policy_label`] names: `Some(None)` for the base,
/// `Some(Some(id))` for a release, `None` for anything else (an experience
/// a policy alias did not solve).
#[must_use]
pub fn release_of_label(label: &str) -> Option<Option<ReleaseId>> {
    if label == BASE_POLICY {
        return Some(None);
    }
    Digest::parse(label).ok().map(|d| Some(ReleaseId(d)))
}
