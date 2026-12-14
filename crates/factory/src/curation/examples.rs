// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Curation examples (`splinter.curation-example/v1`, appended to
//! `curation/examples.jsonl`): a trajectory a person decided, with the
//! decision (admission, objectives, message dispositions, each with its
//! reason), the grading policy it was graded under, and the derived
//! trajectory its dispositions were committed as (its projection). An
//! example comes from a person's review, or from a person's correction of
//! a proposal.
//!
//! A decision model is shown the latest examples ([`select`]), as
//! [`ExampleInput`]s; their digest is part of every proposal's identity.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::digest::{digest_of, Digest};

use super::grading::PolicyRef;
use super::proposal::DecisionReply;
use crate::project_records::{self, RecordError};
use crate::refine::TrialName;

/// The schema of a curation example.
pub const EXAMPLE_SCHEMA: &str = "splinter.curation-example/v1";

/// Where an example comes from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExampleSource {
    /// A person's review of the trajectory.
    Review,
    /// A person's correction of a proposal.
    Correction {
        /// The proposal corrected.
        proposal: Digest,
    },
}

/// A trajectory a person decided.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurationExample {
    /// Always [`EXAMPLE_SCHEMA`].
    pub schema: String,
    /// Its identity: the digest of the trace, the decision and the source.
    pub id: Digest,
    /// The trace.
    pub trace: Digest,
    /// Its trial.
    pub trial: TrialName,
    /// The task.
    pub task: String,
    /// The decision.
    pub decision: DecisionReply,
    /// The grading policy it was graded under, when it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grading: Option<PolicyRef>,
    /// The derived trajectory its dispositions were committed as.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<Digest>,
    /// Where it comes from.
    pub source: ExampleSource,
    /// Who decided.
    pub author: String,
    /// When, in Unix seconds.
    pub at: u64,
}

impl CurationExample {
    /// An example of `decision` about `trace`, stamped now.
    #[must_use]
    pub fn new(
        trace: Digest,
        trial: TrialName,
        task: String,
        decision: DecisionReply,
        source: ExampleSource,
        author: &str,
    ) -> Self {
        Self {
            schema: EXAMPLE_SCHEMA.into(),
            id: digest_of(&(&trace, &decision, &source)),
            trace,
            trial,
            task,
            decision,
            grading: None,
            projection: None,
            source,
            author: author.to_owned(),
            at: super::now(),
        }
    }
}

/// Appends `example` to the example file `file`.
///
/// # Errors
/// It names no author, or the file cannot be written.
pub fn append(file: &Path, example: &CurationExample) -> Result<(), RecordError> {
    if example.author.trim().is_empty() {
        return Err(RecordError {
            path: file.to_path_buf(),
            message: "a curation example names who decided".into(),
        });
    }
    project_records::append_to(file, example)
}

/// Every example of the example file `file`, in the order written.
///
/// # Errors
/// The file cannot be read, or a line is not an example.
pub fn read(file: &Path) -> Result<Vec<CurationExample>, RecordError> {
    project_records::read_from(file)
}

/// The latest example of each trace, newest first, at most `max`.
#[must_use]
pub fn select(examples: &[CurationExample], max: usize) -> Vec<&CurationExample> {
    let mut seen = std::collections::BTreeSet::new();
    examples
        .iter()
        .rev()
        .filter(|e| seen.insert(&e.trace))
        .take(max)
        .collect()
}

/// An example as a decision model is shown it: the trajectory as the
/// model reads any item, and the decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExampleInput {
    /// The example.
    pub example: Digest,
    /// The trace it decides.
    pub trace: Digest,
    /// The trajectory, as [`super::item::CurationItem::view`] gives it.
    pub view: Value,
    /// The decision.
    pub decision: DecisionReply,
}

/// The digest of the examples `inputs`, in order: what a proposal names
/// them by.
#[must_use]
pub fn digest(inputs: &[ExampleInput]) -> Digest {
    digest_of(inputs)
}
