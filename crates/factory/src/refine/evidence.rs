// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The evidence class of a trajectory: what its record is evidence of, by
//! which a dataset admits it.

use serde::{Deserialize, Serialize};

use super::CausalReport;

/// What a trajectory's record is evidence of.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum EvidenceClass {
    /// The recorded execution itself: nothing was refined, or only what
    /// supervises it and what leaves the environment history the kept
    /// actions ran in as recorded.
    Original,
    /// A refinement that changed the environment history, replayed, and
    /// passed by the task's verifier.
    VerifiedDerived,
    /// A refinement that changed the environment history or holds a
    /// written action, not (or not successfully) replayed.
    UnverifiedSynthetic,
    /// A refinement whose record is structurally unsound, or that asks what
    /// the record cannot honour.
    Invalid,
}

impl EvidenceClass {
    /// The classes a dataset admits when it names none.
    pub const DEFAULT_ADMITTED: [EvidenceClass; 2] =
        [EvidenceClass::Original, EvidenceClass::VerifiedDerived];

    /// The class as a dataset and a report name it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::VerifiedDerived => "verified-derived",
            Self::UnverifiedSynthetic => "unverified-synthetic",
            Self::Invalid => "invalid",
        }
    }

    /// The class of a refined trajectory: invalid when it has structural
    /// problems; else original when its causal validation needs no replay;
    /// else verified when a replay passed, unverified otherwise.
    #[must_use]
    pub fn of(structurally_sound: bool, causal: &CausalReport, replay_passed: bool) -> Self {
        if !structurally_sound {
            Self::Invalid
        } else if !causal.replay_required {
            Self::Original
        } else if replay_passed {
            Self::VerifiedDerived
        } else {
            Self::UnverifiedSynthetic
        }
    }
}

impl std::fmt::Display for EvidenceClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
