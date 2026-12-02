// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that fits
// small local models without failed requests, for its clients. If your
// team needs expertise in synthetic data generation under a tight model
// context, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The corrections a brief carries after refusals.
//!
//! A generator whose proposals were refused is asked again with the advice
//! for those refusals appended to its brief. The advice a brief carries is
//! bounded - [`MAX_CORRECTIONS`] distinct lines, the newest kept - so that
//! the largest brief a request can be sent with is known, and a window sized
//! to the model's context (see [`super::generator::ModelTaskGenerator::shown_windows`])
//! leaves room for it.

use super::Rejection;

/// The most corrections a request carries for one kind: more is a list the
/// model does not follow, and each costs prompt tokens on every request.
pub const MAX_CORRECTIONS: usize = 2;

/// Introduces the corrections in a brief.
pub(super) const CORRECTIONS_HEADING: &str =
    "\nEarlier tasks of this kind were refused. Correct for it:\n";

impl Rejection {
    /// Every reason a proposal is refused for.
    const ALL: [Self; 23] = [
        Self::Malformed,
        Self::NoReply,
        Self::OverCount,
        Self::UnknownSection,
        Self::QuoteNotFound,
        Self::TooFewSections,
        Self::Unresolved,
        Self::MissingMaterial,
        Self::MaterialNotShown,
        Self::NotSelfContained,
        Self::WrongForm,
        Self::Ungrounded,
        Self::NotQuoted,
        Self::NotDerived,
        Self::Ungradable,
        Self::ChecksFailed,
        Self::TestNotAdmitted,
        Self::Duplicate,
        Self::NearDuplicate,
        Self::ReferenceChanged,
        Self::NoSubject,
        Self::Contradiction,
        Self::Invalid,
    ];
}

/// The advice for `refused`, oldest first: one line for each of the
/// [`MAX_CORRECTIONS`] most recent distinct pieces of advice, however many
/// refusals there are. `refused` is in the order the refusals happened.
pub(super) fn correction_lines(refused: &[Rejection]) -> Vec<&'static str> {
    let mut newest: Vec<&'static str> = Vec::with_capacity(MAX_CORRECTIONS);
    for advice in refused.iter().rev().filter_map(|r| r.advice()) {
        if newest.len() == MAX_CORRECTIONS {
            break;
        }
        if !newest.contains(&advice) {
            newest.push(advice);
        }
    }
    newest.reverse();
    newest
}

/// The writing of [`correction_lines`] into a brief.
pub(super) fn write_corrections(out: &mut String, refused: &[Rejection]) {
    let lines = correction_lines(refused);
    if lines.is_empty() {
        return;
    }
    out.push_str(CORRECTIONS_HEADING);
    for line in lines {
        out.push_str("- ");
        out.push_str(line);
        out.push('\n');
    }
}

/// The most bytes the corrections of any brief take: the heading and the
/// [`MAX_CORRECTIONS`] longest distinct pieces of advice.
pub(super) fn max_corrections_bytes() -> usize {
    let mut advice: Vec<&str> = Rejection::ALL.iter().filter_map(|r| r.advice()).collect();
    advice.sort_unstable();
    advice.dedup();
    advice.sort_unstable_by_key(|line| std::cmp::Reverse(line.len()));
    CORRECTIONS_HEADING.len()
        + advice
            .iter()
            .take(MAX_CORRECTIONS)
            .map(|line| "- ".len() + line.len() + "\n".len())
            .sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The place of `reason` in [`Rejection::ALL`]. The match is exhaustive,
    /// so a new reason does not compile until it is placed here and listed.
    fn place(reason: Rejection) -> usize {
        match reason {
            Rejection::Malformed => 0,
            Rejection::NoReply => 1,
            Rejection::OverCount => 2,
            Rejection::UnknownSection => 3,
            Rejection::QuoteNotFound => 4,
            Rejection::TooFewSections => 5,
            Rejection::Unresolved => 6,
            Rejection::MissingMaterial => 7,
            Rejection::MaterialNotShown => 8,
            Rejection::NotSelfContained => 9,
            Rejection::WrongForm => 10,
            Rejection::Ungrounded => 11,
            Rejection::NotQuoted => 12,
            Rejection::NotDerived => 13,
            Rejection::Ungradable => 14,
            Rejection::ChecksFailed => 15,
            Rejection::TestNotAdmitted => 16,
            Rejection::Duplicate => 17,
            Rejection::NearDuplicate => 18,
            Rejection::ReferenceChanged => 19,
            Rejection::NoSubject => 20,
            Rejection::Contradiction => 21,
            Rejection::Invalid => 22,
        }
    }

    #[test]
    fn every_reason_is_listed_in_its_place() {
        for (at, reason) in Rejection::ALL.iter().enumerate() {
            assert_eq!(place(*reason), at, "{reason:?}");
        }
        assert_eq!(Rejection::ALL.len(), 23);
    }
}
