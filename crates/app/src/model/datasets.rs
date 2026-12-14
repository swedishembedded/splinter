// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to the trial it came from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A run's datasets as the read model holds them: what each admitted and
//! excluded and why (the filtering waterfall and every excluded trial with
//! its reason), a page of its records with the provenance each recorded,
//! and, for one trial, the records it became.

use super::{RunId, TrialKey};

/// One trial a dataset excluded, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExcludedTrial {
    /// The attempt stage it was recorded in.
    pub pass: String,
    /// Its slot, as the dataset names it.
    pub slot: String,
    /// Its task.
    pub task: String,
    /// The reason code.
    pub reason: String,
    /// What exactly, for a person.
    pub detail: String,
}

/// One dataset stage of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetSummary {
    /// The stage.
    pub stage: String,
    /// Its objective (`sft`, `preference`, ...).
    pub objective: String,
    /// Its projection.
    pub projection: String,
    /// Its admission rule.
    pub admission: String,
    /// The model its records are rendered for.
    pub target: String,
    /// Training records.
    pub train: Option<u64>,
    /// Validation records.
    pub validation: Option<u64>,
    /// The filtering waterfall in order: what each step counts and how many
    /// remained after it.
    pub waterfall: Vec<(String, u64)>,
    /// Exclusions by exact reason, most first.
    pub exclusions: Vec<(String, u64)>,
    /// The trials excluded, as many as are read.
    pub excluded: Vec<ExcludedTrial>,
    /// Excluded trials beyond those read.
    pub excluded_unread: u64,
}

/// Which records of a dataset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecordSplit {
    /// The training records.
    #[default]
    Train,
    /// The validation records.
    Validation,
}

impl RecordSplit {
    /// Its name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            RecordSplit::Train => "train",
            RecordSplit::Validation => "validation",
        }
    }
}

/// One record of a dataset, with where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordRow {
    /// Its line in its split's file, from 0.
    pub line: u64,
    /// The attempt stage its trial was recorded in, when recorded.
    pub pass: Option<String>,
    /// Its trial's slot, when recorded.
    pub slot: Option<String>,
    /// Its task, when recorded.
    pub task: Option<String>,
    /// How many messages it holds.
    pub messages: usize,
    /// The indexes of its supervised messages.
    pub supervised: Vec<u64>,
    /// The attempt of the trial it was made from, when the trial whose
    /// trace it names is found.
    pub attempt: Option<u32>,
    /// Its first message from the person or task, cut short.
    pub request: String,
    /// The decisions about it, in the order written.
    pub reviews: Vec<super::ReviewMark>,
}

impl RecordRow {
    /// The decision that stands on it ([`super::standing`]).
    #[must_use]
    pub fn standing(&self) -> Option<super::Decision> {
        super::standing(&self.reviews)
    }
}

/// A page of a dataset's records.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordPage {
    /// The records of the page.
    pub records: Vec<RecordRow>,
    /// The offset of its first record.
    pub offset: u64,
    /// How many records the split holds.
    pub total: u64,
}

/// Which page of which dataset's records.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordsAt {
    /// The run.
    pub run: RunId,
    /// The dataset stage.
    pub dataset: String,
    /// The split.
    pub split: RecordSplit,
    /// The offset of the page's first record.
    pub offset: u64,
}

/// A record a trial became.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordLink {
    /// The dataset stage.
    pub dataset: String,
    /// The split.
    pub split: RecordSplit,
    /// Its line.
    pub line: u64,
    /// The indexes of its supervised messages.
    pub supervised: Vec<u64>,
    /// The ids of the steps of the trial's trace its supervised messages
    /// render, where the dataset recorded them.
    pub steps: Vec<u64>,
}

/// The records one trial became, in every dataset of its run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrialRecords {
    /// The trial.
    pub trial: TrialKey,
    /// Its records.
    pub records: Vec<RecordLink>,
}
