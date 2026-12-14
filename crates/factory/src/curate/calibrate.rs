// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Calibrating a curation policy's decision model: a batch of proposals
//! over a collection a person labelled, none of whose trajectories is an
//! example the model is shown (by trace identity), measured against the
//! person's decisions and recorded.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::batch::{example_inputs, run_batch, BatchKind, BatchRequest};
use super::review::person_decisions;
use super::{curation_policy, item_of, CurateError};
use crate::curation::calibration::{self, CalibrationRecord, Label, CALIBRATION_SCHEMA};
use crate::curation::examples;
use crate::curation::proposal;
use crate::curation::{file, CALIBRATIONS_FILE, PROPOSALS_FILE};
use crate::refine::annotations::AnnotationLog;
use crate::refine::TrialName;
use crate::resolve::Resolved;
use crate::trajectories::annotation_file;

/// A calibration to make.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrateRequest {
    /// The curation policy, by name or path.
    pub policy: String,
    /// The labelled collection: trials a person approved or rejected.
    pub labelled: Vec<TrialName>,
    /// The model reference the policy's role is bound to.
    pub model: String,
    /// How many trajectories are asked about at once.
    pub concurrency: usize,
    /// The batch's run directory, relative to the project.
    #[serde(default)]
    pub out: Option<PathBuf>,
}

/// The person's label of each trial of `labelled`: their latest approval
/// or rejection of its trace, and its messages' effective dispositions.
///
/// # Errors
/// A trial cannot be read, or nobody approved or rejected it.
pub fn labels(project: &Path, labelled: &[TrialName]) -> Result<Vec<Label>, CurateError> {
    let people = person_decisions(project);
    let log = AnnotationLog::read(&annotation_file(project))?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut unlabelled = Vec::new();
    for trial in labelled {
        let item = item_of(project, trial)?;
        if !seen.insert(item.trace.clone()) {
            continue;
        }
        match people.get(&item.trace) {
            Some((admission, _, _)) => out.push(Label {
                dispositions: log.effective(&item.trace),
                trace: item.trace,
                admission: *admission,
            }),
            None => unlabelled.push(format!(
                "{} {} has no person's decision",
                trial.stage, trial.slot
            )),
        }
    }
    if unlabelled.is_empty() {
        Ok(out)
    } else {
        Err(CurateError::Refused(unlabelled))
    }
}

/// Calibrates the decision model of `request.policy` on the labelled
/// collection: refused when a labelled trajectory is an example the model
/// is shown; the proposals asked by a batch ([`run_batch`], resolved and
/// carried out by `resolve` and `execute`); measured against the labels
/// and appended to the calibration file; the calibration.
///
/// # Errors
/// The policy or a trial cannot be read; a trial is unlabelled or an
/// example; the batch stops; a record cannot be written.
pub fn calibrate(
    project: &Path,
    request: &CalibrateRequest,
    resolve: impl Fn(&Path, &str) -> Result<Resolved, String>,
    execute: impl Fn(&Resolved, &Path) -> Result<(), String>,
) -> Result<CalibrationRecord, CurateError> {
    let (policy, _) = curation_policy(project, &request.policy)?;
    let labels = labels(project, &request.labelled)?;
    let shown = example_inputs(project, &request.policy)?;
    let shown_traces: BTreeSet<&Digest> = shown.iter().map(|e| &e.trace).collect();
    let overlap: Vec<String> = labels
        .iter()
        .filter(|l| shown_traces.contains(&l.trace))
        .map(|l| {
            format!(
                "trace {} is an example policy {} shows its model: a calibration is made on trajectories the policy was not built from",
                l.trace, policy.name
            )
        })
        .collect();
    if !overlap.is_empty() {
        return Err(CurateError::Refused(overlap));
    }
    let examples_digest = examples::digest(&shown);
    run_batch(
        project,
        &BatchRequest {
            kind: BatchKind::Propose,
            policy: request.policy.clone(),
            selection: request.labelled.clone(),
            model: request.model.clone(),
            concurrency: request.concurrency,
            out: request.out.clone(),
        },
        resolve,
        execute,
    )?;
    let digest = policy.digest();
    let labelled: BTreeSet<&Digest> = labels.iter().map(|l| &l.trace).collect();
    let mut decisions = BTreeMap::new();
    for p in proposal::read(&file(project, PROPOSALS_FILE))? {
        if p.policy.digest == digest
            && p.examples == examples_digest
            && p.binding == request.model
            && labelled.contains(&p.trace)
        {
            decisions.insert(p.trace.clone(), p.decision);
        }
    }
    let measured = calibration::measure(&labels, &decisions).map_err(CurateError::one)?;
    let record = CalibrationRecord {
        schema: CALIBRATION_SCHEMA.into(),
        shortfalls: calibration::shortfalls(&measured, &policy.calibration),
        policy: policy.reference(),
        examples: examples_digest,
        binding: request.model.clone(),
        labelled: labels.iter().map(|l| l.trace.clone()).collect(),
        measured,
        criteria: policy.calibration.clone(),
        at: crate::curation::now(),
    };
    calibration::append(&file(project, CALIBRATIONS_FILE), &record)?;
    Ok(record)
}

/// Every calibration of the curation policy named `policy` in `project`,
/// in the order made.
///
/// # Errors
/// The calibration file holds a line that is not a calibration.
pub fn calibrations(project: &Path, policy: &str) -> Result<Vec<CalibrationRecord>, CurateError> {
    Ok(calibration::read(&file(project, CALIBRATIONS_FILE))?
        .into_iter()
        .filter(|c| c.policy.name == policy)
        .collect())
}
