// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The review queue: where each trajectory stands, and a person's verdict
//! on a proposal (`splinter.curation-decision/v1`, appended to
//! `curation/decisions.jsonl`).
//!
//! A trajectory is in one [`Group`]: `approved` or `rejected` by a person's
//! latest review decision; `needs-replay` when approved and its committed
//! derived trajectory changed the environment history and no replay
//! verified it; `conflicting` when a person decided it and its latest
//! proposal, which no verdict answered, says otherwise; `needs-person` when
//! undecided and its proposal must be reviewed ([`routing`]); `unreviewed`
//! otherwise.

use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::calibration::CalibrationRecord;
use super::policy::ReviewRule;
use super::proposal::{Admit, DecisionReply, Proposal};
use crate::project_records::{self, RecordError};

/// The schema of a verdict on a proposal.
pub const DECISION_SCHEMA: &str = "splinter.curation-decision/v1";

/// Where a trajectory stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Group {
    /// No person decided it, and no proposal asks for one.
    Unreviewed,
    /// A person approved it.
    Approved,
    /// A person rejected it.
    Rejected,
    /// Approved, and its refinement needs a replay that has not passed.
    NeedsReplay,
    /// Undecided, and its proposal must be reviewed by a person.
    NeedsPerson,
    /// A person's decision and the latest proposal disagree.
    Conflicting,
}

impl Group {
    /// Every group, in the order a queue lists them.
    pub const ALL: [Group; 6] = [
        Group::NeedsPerson,
        Group::Conflicting,
        Group::Unreviewed,
        Group::NeedsReplay,
        Group::Approved,
        Group::Rejected,
    ];
}

/// A person's verdict on a proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    /// Accepted as proposed.
    Accepted,
    /// Rejected: the other admission is the person's decision.
    Rejected,
    /// Changed: the person's own decision replaces it.
    Changed,
}

/// A verdict on a proposal, with the decision it wrote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurationDecision {
    /// Always [`DECISION_SCHEMA`].
    pub schema: String,
    /// The proposal.
    pub proposal: Digest,
    /// Its trace.
    pub trace: Digest,
    /// The verdict.
    pub verdict: Verdict,
    /// The decision written through the review and annotation files.
    pub decision: DecisionReply,
    /// The curation example a correction became.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example: Option<Digest>,
    /// Who.
    pub author: String,
    /// When, in Unix seconds.
    pub at: u64,
}

/// Appends `decision` to the verdict file `file`.
///
/// # Errors
/// The file cannot be written.
pub fn append(file: &Path, decision: &CurationDecision) -> Result<(), RecordError> {
    project_records::append_to(file, decision)
}

/// Every verdict of the verdict file `file`, in the order written.
///
/// # Errors
/// The file cannot be read, or a line is not a verdict.
pub fn read(file: &Path) -> Result<Vec<CurationDecision>, RecordError> {
    project_records::read_from(file)
}

/// Why `proposal` must be reviewed by a person under the review rule
/// `review`, given the latest calibration of its policy, examples and
/// binding; none when its decision may be accepted as it stands.
#[must_use]
pub fn routing(
    proposal: &Proposal,
    review: &ReviewRule,
    calibration: Option<&CalibrationRecord>,
) -> Vec<String> {
    let mut out = Vec::new();
    match &proposal.decision {
        None => out.push(format!(
            "the model gave no decision that stands: {}",
            proposal.problems.join("; ")
        )),
        Some(d) if d.needs_person => out.push("the model asked for a person".into()),
        Some(_) => {}
    }
    if review.always {
        out.push("the policy has a person review every proposal".into());
    }
    match calibration {
        None => out.push(
            "the decision model is not calibrated under this policy, its examples and its binding"
                .into(),
        ),
        Some(c) if !c.meets() => out.push(format!(
            "the decision model's calibration falls short: {}",
            c.shortfalls.join("; ")
        )),
        Some(_) => {}
    }
    out
}

/// The group of a trajectory a person decided `person` (none when
/// undecided), whose latest proposal is `proposal` (`answered` when a
/// verdict answered it), that `needs_replay`, and whose proposal's routing
/// gave `routed`.
#[must_use]
pub fn group(
    person: Option<Admit>,
    proposal: Option<&Proposal>,
    answered: bool,
    needs_replay: bool,
    routed: &[String],
) -> Group {
    let proposed = proposal
        .filter(|_| !answered)
        .and_then(|p| p.decision.as_ref())
        .map(|d| d.admission.decision);
    match person {
        Some(decided) if proposed.is_some_and(|p| p != decided) => Group::Conflicting,
        Some(Admit::Approve) if needs_replay => Group::NeedsReplay,
        Some(Admit::Approve) => Group::Approved,
        Some(Admit::Reject) => Group::Rejected,
        None if proposal.is_some() && !routed.is_empty() => Group::NeedsPerson,
        None => Group::Unreviewed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_person_decision_groups_first_unless_an_unanswered_proposal_disagrees() {
        assert_eq!(group(None, None, false, false, &[]), Group::Unreviewed);
        assert_eq!(
            group(Some(Admit::Approve), None, false, true, &[]),
            Group::NeedsReplay
        );
        assert_eq!(
            group(Some(Admit::Reject), None, false, false, &[]),
            Group::Rejected
        );
    }
}
