// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Grading and curating recorded trajectories: the formats a project keeps
//! and the rules that judge them. Reading a project's runs is
//! [`crate::curate`]'s; asking a model is the `curation.grade` and
//! `curation.propose` operations'.
//!
//! - [`item`]: a trajectory as a grader or a decision model is given it
//!   (`splinter.curation-item/v1`): the trial, its verifier verdict, the
//!   measures code takes of it and the recorded trajectory itself.
//! - [`grading`]: grading policies (`splinter.grading-policy/v1`) and the
//!   grades given under them (`splinter.grade/v1`): how good a trajectory's
//!   actions were, apart from whether the task was done.
//! - [`policy`]: curation policies (`splinter.curation-policy/v1`).
//! - [`examples`]: curation examples (`splinter.curation-example/v1`): a
//!   person's decisions about a trajectory, which a decision model is shown.
//! - [`proposal`]: what a decision model may answer, how the answer is
//!   checked against the trajectory and the policy, and the proposal kept
//!   (`splinter.curation-proposal/v1`), never applied until accepted.
//! - [`calibration`]: the decision model measured against a person on a
//!   labelled collection apart from its examples
//!   (`splinter.curation-calibration/v1`).
//! - [`queue`]: where each trajectory stands, and a person's verdict on a
//!   proposal (`splinter.curation-decision/v1`).
//!
//! Every record is appended to a file under `curation/` in the project and
//! never rewritten; a later record supersedes an earlier one only when read.

pub mod calibration;
pub mod examples;
pub mod grading;
pub mod item;
pub mod policy;
pub mod proposal;
pub mod queue;

use std::path::{Path, PathBuf};

/// The directory of a project its curation records are kept in.
pub const CURATION_DIR: &str = "curation";
/// The grades, relative to the project.
pub const GRADES_FILE: &str = "curation/grades.jsonl";
/// The curation examples, relative to the project.
pub const EXAMPLES_FILE: &str = "curation/examples.jsonl";
/// The decision model's proposals, relative to the project.
pub const PROPOSALS_FILE: &str = "curation/proposals.jsonl";
/// A person's verdicts on proposals, relative to the project.
pub const DECISIONS_FILE: &str = "curation/decisions.jsonl";
/// The calibrations, relative to the project.
pub const CALIBRATIONS_FILE: &str = "curation/calibrations.jsonl";
/// The decision models released as their policies' decision models,
/// relative to the project.
pub const DECISION_MODELS_FILE: &str = "curation/decision-models.jsonl";
/// The directory of a project its policies are kept in, one `NAME.yaml`
/// each.
pub const POLICIES_DIR: &str = "policies";

/// The file `relative` (one of the constants above) of `project`.
#[must_use]
pub fn file(project: &Path, relative: &str) -> PathBuf {
    project.join(relative)
}

/// Now, in Unix seconds.
pub(crate) fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
