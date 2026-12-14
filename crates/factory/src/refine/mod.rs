// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Trajectory refinement: what a person decides about the messages of a
//! recorded trajectory, and what is derived from it. The recorded
//! trajectory is never changed.
//!
//! - [`MessageId`]: every message (ATIF step) of a recorded trajectory is
//!   named by its trace's digest and its step id, the same on every read.
//! - [`annotations`]: append-only `splinter.annotation/v1` events in the
//!   project's annotation file (`annotations/messages.jsonl`): a
//!   disposition (`supervise`, `context-only`, `omit`, or `restore` to the
//!   projection's own decision) of one or more messages with a reason and an
//!   author, a free-text note, a commit, a replay's result. A later
//!   disposition of a message supersedes an earlier one, which stays.
//! - [`derived`]: committing a trajectory's dispositions and edits makes a
//!   derived trajectory, an immutable object named by its content
//!   (`trajectories/HEX.json`) that names its source trace and the
//!   annotation revision it was made from.
//! - [`causal`]: where an omitted or replaced action changed the
//!   environment the kept actions ran in, and so needs a replay.
//! - [`evidence`]: the evidence class of a trajectory (original recorded
//!   execution, verified derived execution, unverified synthetic, invalid),
//!   which a dataset admits by.
//! - [`replay`]: what a replay run records, and the check a dataset makes
//!   of a replay before it trusts it.
//! - [`counterfactual`]: a derived trajectory transformed at a branch point
//!   (branch, a corrected action, a removed action or instruction, an
//!   injected fault, ...) and continued by a run, which alone verifies it;
//!   [`transformation`] names the transformations and the steps each takes.

pub mod annotations;
pub mod causal;
pub mod counterfactual;
pub mod derived;
pub mod evidence;
pub mod replay;
pub mod transformation;

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use splinter_core::digest::Digest;

pub use annotations::{
    Annotation, AnnotationEvent, AnnotationLog, Marking, ANNOTATIONS_FILE, ANNOTATION_SCHEMA,
};
pub use causal::{CausalFinding, CausalReport};
pub use counterfactual::Counterfactual;
pub use derived::{DerivedTrajectory, SourceTrial, DERIVED_DIR, DERIVED_SCHEMA};
pub use evidence::EvidenceClass;
pub use splinter_data::refine::{Disposition, Edit, NewCall, NewMessage, Origin, Refinement};
pub use transformation::{Arity, Transformation, TransformationKind};

/// A trial of a run, by the names the query verbs use.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrialName {
    /// The run directory.
    pub run: PathBuf,
    /// The attempt stage.
    pub stage: String,
    /// The slot (`pass/task/index`).
    pub slot: String,
}

/// A message of a recorded trajectory: its trace's digest and its ATIF step
/// id, written `DIGEST#STEP`. The trace is immutable, so the name holds on
/// every read of it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MessageId {
    /// The digest of the trace file.
    pub trace: Digest,
    /// The step's id in the trajectory.
    pub step: u64,
}

impl MessageId {
    /// The message of step `step` of the trace `trace`.
    #[must_use]
    pub fn new(trace: Digest, step: u64) -> Self {
        Self { trace, step }
    }
}

impl fmt::Display for MessageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.trace, self.step)
    }
}

impl FromStr for MessageId {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (trace, step) = text
            .rsplit_once('#')
            .ok_or_else(|| format!("{text:?} is not a message id (DIGEST#STEP)"))?;
        Ok(Self {
            trace: Digest::parse(trace).map_err(|e| format!("{text:?}: {e}"))?,
            step: step
                .parse()
                .map_err(|_| format!("{text:?}: the step {step:?} is not a number"))?,
        })
    }
}

impl Serialize for MessageId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for MessageId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_id_reads_back_as_written() {
        let trace = Digest::of(b"trace");
        let id = MessageId::new(trace.clone(), 4);
        assert_eq!(id.to_string(), format!("{trace}#4"));
        assert_eq!(id.to_string().parse::<MessageId>().unwrap(), id);
        assert!("nothing".parse::<MessageId>().is_err());
        assert!(format!("{trace}#x").parse::<MessageId>().is_err());
    }
}
