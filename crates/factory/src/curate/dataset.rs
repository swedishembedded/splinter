// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A separate decision model trained on reviewed curation examples.
//!
//! [`decision_dataset`] projects a policy's examples (the latest of each
//! trace, a person's review or correction) into chat records a
//! `dataset.import` stage carries over and `model.train` trains through
//! brain: the policy's brief, the trajectory as a decision model reads it,
//! and the person's decision as the one supervised turn. Every trajectory
//! a calibration of the policy measured is left out, so the model is
//! evaluated on trajectories it never trained on.
//!
//! [`compare_decision_models`] holds a candidate's calibration, made on
//! trajectories outside its training set, against the policy's criteria
//! and beside the current model's: a candidate is released only when it
//! meets every criterion.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::digest::{digest_of, Digest};

use super::{curation_policy, in_project, item_of, CurateError};
use crate::curation::calibration::{self, CalibrationRecord};
use crate::curation::examples;
use crate::curation::{file, CALIBRATIONS_FILE, EXAMPLES_FILE};

/// The share of examples a decision dataset holds for validation unless
/// asked otherwise.
pub const DEFAULT_VALIDATION_SHARE: f64 = 0.1;

/// The file a decision dataset states what it was made from in.
pub const DATASET_MANIFEST: &str = "manifest.json";

/// A decision dataset to project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatasetRequest {
    /// The curation policy, by name or path.
    pub policy: String,
    /// The directory the records are written to, relative to the project;
    /// it must not exist.
    pub out: PathBuf,
    /// The share of examples held for validation, in `[0, 1)`.
    pub validation_share: f64,
    /// The seed of the split.
    pub seed: u64,
}

/// A decision dataset projected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionDataset {
    /// Where its records are (`train.jsonl`, `validation.jsonl`).
    pub dir: PathBuf,
    /// The policy.
    pub policy: crate::curation::grading::PolicyRef,
    /// Training records.
    pub train: usize,
    /// Validation records.
    pub validation: usize,
    /// The traces it holds.
    pub traces: Vec<Digest>,
    /// The traces left out because a calibration measured them.
    pub held_out: Vec<Digest>,
    /// The seed of the split.
    pub seed: u64,
}

/// Projects the examples of `request.policy` into a decision model's
/// training set at `request.out`.
///
/// # Errors
/// The policy or an example's trial cannot be read; the share is out of
/// range; the directory exists; no example is left to train on; the files
/// cannot be written.
pub fn decision_dataset(
    project: &Path,
    request: &DatasetRequest,
) -> Result<DecisionDataset, CurateError> {
    if !(0.0..1.0).contains(&request.validation_share) {
        return Err(CurateError::one("the validation share is in [0, 1)"));
    }
    let dir = project.join(&request.out);
    if dir.exists() {
        return Err(CurateError::one(format!(
            "{} exists: a dataset is written once",
            dir.display()
        )));
    }
    let (policy, _) = curation_policy(project, &request.policy)?;
    let measured: BTreeSet<Digest> = calibration::read(&file(project, CALIBRATIONS_FILE))?
        .into_iter()
        .filter(|c| c.policy.name == policy.name)
        .flat_map(|c| c.labelled)
        .collect();
    let all = examples::read(&file(project, EXAMPLES_FILE))?;
    let brief = policy.brief();
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    let (mut traces, mut held_out) = (Vec::new(), Vec::new());
    for example in examples::select(&all, usize::MAX) {
        if measured.contains(&example.trace) {
            held_out.push(example.trace.clone());
            continue;
        }
        let item = item_of(project, &in_project(project, &example.trial))?;
        let input = json!({ "trajectory": item.view() });
        let answer = serde_json::to_string(&example.decision)
            .map_err(|e| CurateError::one(e.to_string()))?;
        let record = json!({
            "messages": [
                {"role": "system", "content": brief, "train": false},
                {"role": "user", "content": input.to_string(), "train": false},
                {"role": "assistant", "content": answer, "train": true},
            ],
            "tools": [],
            "metadata": {"example": example.id, "trace": example.trace, "policy": policy.name},
        });
        let draw =
            digest_of(&(request.seed, &example.trace)).leading_u64() as f64 / u64::MAX as f64;
        if draw < request.validation_share {
            validation.push(record);
        } else {
            train.push(record);
        }
        traces.push(example.trace.clone());
    }
    if train.is_empty() {
        return Err(CurateError::one(format!(
            "policy {} has no example left to train on ({} held out by a calibration)",
            policy.name,
            held_out.len()
        )));
    }
    let made = DecisionDataset {
        dir: dir.clone(),
        policy: policy.reference(),
        train: train.len(),
        validation: validation.len(),
        traces,
        held_out,
        seed: request.seed,
    };
    write_lines(&dir.join("train.jsonl"), &train)?;
    write_lines(&dir.join("validation.jsonl"), &validation)?;
    let manifest =
        serde_json::to_string_pretty(&made).map_err(|e| CurateError::one(e.to_string()))?;
    std::fs::write(dir.join(DATASET_MANIFEST), manifest + "\n")
        .map_err(|e| CurateError::one(format!("{}: {e}", dir.display())))?;
    Ok(made)
}

fn write_lines(path: &Path, records: &[Value]) -> Result<(), CurateError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| CurateError::one(format!("{}: {e}", parent.display())))?;
    }
    let mut text = String::new();
    for record in records {
        text.push_str(&record.to_string());
        text.push('\n');
    }
    std::fs::write(path, text).map_err(|e| CurateError::one(format!("{}: {e}", path.display())))
}

/// A candidate decision model held against the policy and the current
/// model.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ModelComparison {
    /// The current model's latest calibration under the policy, when it has
    /// one.
    pub current: Option<CalibrationRecord>,
    /// The candidate's.
    pub candidate: CalibrationRecord,
    /// Whether the candidate may be released: it met every criterion.
    pub release: bool,
    /// Why not, when not.
    pub reasons: Vec<String>,
}

/// The latest calibrations under the curation policy `policy` of the
/// models bound as `current` (when there is a current one) and
/// `candidate`; the candidate's must rest on
/// no trajectory of its training set `dataset` (a directory
/// [`decision_dataset`] wrote).
///
/// # Errors
/// The policy, the dataset or the calibrations cannot be read; the
/// candidate has no calibration under the policy.
pub fn compare_decision_models(
    project: &Path,
    policy: &str,
    current: Option<&str>,
    candidate: &str,
    dataset: &Path,
) -> Result<ModelComparison, CurateError> {
    let (policy, _) = curation_policy(project, policy)?;
    let manifest_path = project.join(dataset).join(DATASET_MANIFEST);
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| CurateError::one(format!("{}: {e}", manifest_path.display())))?;
    let trained: DecisionDataset = serde_json::from_str(&text)
        .map_err(|e| CurateError::one(format!("{}: {e}", manifest_path.display())))?;
    let records = calibration::read(&file(project, CALIBRATIONS_FILE))?;
    let latest = |binding: &str| {
        records
            .iter()
            .rev()
            .find(|r| r.policy.digest == policy.digest() && r.binding == binding)
            .cloned()
    };
    let candidate_record = latest(candidate).ok_or_else(|| {
        CurateError::one(format!(
            "{candidate} has no calibration under policy {}: calibrate it first",
            policy.name
        ))
    })?;
    let trained_on: BTreeSet<&Digest> = trained.traces.iter().collect();
    let mut reasons = candidate_record.shortfalls.clone();
    let seen: Vec<&Digest> = candidate_record
        .labelled
        .iter()
        .filter(|t| trained_on.contains(t))
        .collect();
    if !seen.is_empty() {
        reasons.push(format!(
            "its calibration rests on {} trajectories it was trained on: it is measured on unseen ones only",
            seen.len()
        ));
    }
    Ok(ModelComparison {
        current: current.and_then(latest),
        release: reasons.is_empty(),
        candidate: candidate_record,
        reasons,
    })
}
