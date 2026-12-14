// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements review workflows whose every decision about
// training data is seen again where the data is, for its clients. If your
// team needs expertise in human review of machine-learning datasets, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Review decisions as the read model holds them: each decision of the
//! project's review file on the trial or record it concerns, and the one
//! that stands.

pub use splinter_sdk::review::Decision;

/// What a decision was recorded about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reviewed {
    /// The trial itself (`trial:STAGE:TASK#SLOT.ATTEMPT`).
    Trial,
    /// The trial's task (`task:TASK`), in the same run.
    Task,
    /// A file of the trial, by its path in the run, as `splinter view`
    /// names what it decides about.
    File(String),
    /// The record itself (`record:DATASET:SPLIT:LINE`).
    Record,
}

/// One decision about a trial, its task or a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReviewMark {
    /// What it was recorded about.
    pub about: Reviewed,
    /// What was decided.
    pub decision: Decision,
    /// Why, in the person's words; may be empty.
    pub note: String,
    /// Who decided; may be empty.
    pub reviewer: String,
    /// When, in Unix seconds, when the line says.
    pub at: Option<u64>,
}

/// The decision that stands among `marks` (in the order written): the last
/// approval or rejection of the thing itself, else the last of its task, else
/// a note when there are only notes; `None` when nobody decided anything.
#[must_use]
pub fn standing(marks: &[ReviewMark]) -> Option<Decision> {
    let last = |own: bool| {
        marks
            .iter()
            .rev()
            .filter(|m| (m.about != Reviewed::Task) == own)
            .find(|m| m.decision != Decision::Note)
            .map(|m| m.decision)
    };
    last(true)
        .or_else(|| last(false))
        .or_else(|| (!marks.is_empty()).then_some(Decision::Note))
}

/// The decision that stands as the filter and the review column say it:
/// `approved`, `rejected`, `note`, or `none`.
#[must_use]
pub fn standing_word(marks: &[ReviewMark]) -> &'static str {
    standing(marks).map_or("none", Decision::as_str)
}
