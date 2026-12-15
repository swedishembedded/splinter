// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent evaluations whose every trial can be
// found, filtered and opened down to the tool call, for its clients. If your
// team needs expertise in agent evaluation at scale, you can procure our
// services by sending an email to info@swedishembedded.com.

//! An evaluation's arm trials. An evaluation names each arm by the digest
//! of the rollout product that holds its trials (`trials_product` in its
//! result): the product it counted, whatever key it was committed under
//! (one baseline is shared by every evaluation of it under one plan, and a
//! rerun of failed slots is a product of its own). The trials are read from
//! the run's product store by that digest, a line at a time, under the same
//! filter as an attempt stage's; one is opened with its trace as an attempt
//! stage's is. An arm is not viewed in the run.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::clock::SystemClock;
use splinter_core::factory::product::EVAL_SCHEMA;
use splinter_store::factory::products::{ProductManifest, ProductStore};

use super::trials::{trial_in, trials_in, Source};
use super::{sealed, Page, Paged, QueryError, TrialDetail, TrialFilter, TrialRow};
use crate::run::eval::RESULT_FILE;

/// Which arm of an evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmSide {
    /// The model the candidate is measured against.
    Baseline,
    /// The candidate.
    Candidate,
}

impl ArmSide {
    fn key(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Candidate => "candidate",
        }
    }
}

/// One arm's trials.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmTrials {
    /// The evaluation stage.
    pub evaluation: String,
    /// The arm.
    pub arm: ArmSide,
    /// The model it served.
    pub model: Option<String>,
    /// The digest of the product holding its trials.
    pub product: String,
    /// Its trials that the filter matches, by page, in slot order.
    pub trials: Paged<TrialRow>,
}

fn result_of(run: &Path, evaluation: &str) -> Result<Value, QueryError> {
    let view = super::stage_dir(run, evaluation)?;
    std::fs::read(view.join(RESULT_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .filter(|result| result["schema"] == EVAL_SCHEMA)
        .ok_or_else(|| QueryError::NotFound(format!("{evaluation} is not a committed evaluation")))
}

/// The product holding the `arm` trials of the evaluation `evaluation` of
/// `run`, its digest, and the model the arm served.
fn arm_product(
    run: &Path,
    evaluation: &str,
    arm: ArmSide,
    store: &ProductStore,
) -> Result<(ProductManifest, String, Option<String>), QueryError> {
    sealed::refuse(run, evaluation)?;
    let result = result_of(run, evaluation)?;
    let side = &result[arm.key()];
    let digest = side["trials_product"].as_str().ok_or_else(|| {
        QueryError::NotFound(format!(
            "{evaluation} names no {} trials product",
            arm.key()
        ))
    })?;
    let manifest = store
        .list()
        .map_err(|e| QueryError::read(run, e))?
        .into_iter()
        .find(|m| m.digest().as_str() == digest)
        .ok_or_else(|| {
            QueryError::NotFound(format!(
                "the run's product store holds no product {digest} ({evaluation}'s {} arm)",
                arm.key()
            ))
        })?;
    Ok((
        manifest,
        digest.to_owned(),
        side["model"].as_str().map(str::to_owned),
    ))
}

fn source<'a>(
    store: &'a ProductStore,
    manifest: ProductManifest,
    evaluation: &str,
    arm: ArmSide,
) -> Source<'a> {
    Source::Product {
        store,
        manifest,
        shown: format!("{evaluation}/_arms/{}", arm.key()),
    }
}

/// The trials of the `arm` of the evaluation stage `evaluation` of `run`
/// that `filter` matches, by `page`, read from the product its result names.
///
/// # Errors
/// The stage is sealed, outside the run or not a committed evaluation; its
/// result names no product for the arm, or the run's store does not hold
/// it; a line is not a trial.
pub fn arm_trials(
    run: &Path,
    evaluation: &str,
    arm: ArmSide,
    page: Page,
    filter: &TrialFilter,
) -> Result<ArmTrials, QueryError> {
    let store = ProductStore::new(run, Box::new(SystemClock));
    let (manifest, product, model) = arm_product(run, evaluation, arm, &store)?;
    let trials = trials_in(&source(&store, manifest, evaluation, arm), page, filter)?;
    Ok(ArmTrials {
        evaluation: evaluation.to_owned(),
        arm,
        model,
        product,
        trials,
    })
}

/// One trial of the `arm` of the evaluation stage `evaluation` of `run`, as
/// [`super::trial`] reads one of an attempt stage, from the product the
/// evaluation's result names.
///
/// # Errors
/// As [`arm_trials`]; the slot or the attempt is not there.
pub fn arm_trial(
    run: &Path,
    evaluation: &str,
    arm: ArmSide,
    slot: &str,
    attempt: Option<u32>,
    steps: Page,
) -> Result<TrialDetail, QueryError> {
    let store = ProductStore::new(run, Box::new(SystemClock));
    let (manifest, _, _) = arm_product(run, evaluation, arm, &store)?;
    trial_in(
        &source(&store, manifest, evaluation, arm),
        slot,
        attempt,
        steps,
    )
}

/// The candidate arm of one evaluation, for what it cost: the candidate's
/// key, and its trials, or `None` for a protected or sealed evaluation,
/// whose trials are the examiner's.
pub(super) struct CandidateTrials {
    /// The candidate: its training stage's key.
    pub(super) candidate: String,
    /// Its trials, each with what is derived from it.
    pub(super) trials: Option<Vec<Result<TrialRow, QueryError>>>,
}

/// The candidate arm of the stage `evaluation` of `run`, or `None` when the
/// stage is no committed evaluation.
pub(super) fn candidate_trials(
    run: &Path,
    evaluation: &str,
) -> Result<Option<CandidateTrials>, QueryError> {
    let Ok(result) = result_of(run, evaluation) else {
        return Ok(None);
    };
    let Some(candidate) = result["name"].as_str().map(str::to_owned) else {
        return Ok(None);
    };
    if result["protected"] == true || sealed::refuse(run, evaluation).is_err() {
        return Ok(Some(CandidateTrials {
            candidate,
            trials: None,
        }));
    }
    let store = ProductStore::new(run, Box::new(SystemClock));
    let (manifest, _, _) = arm_product(run, evaluation, ArmSide::Candidate, &store)?;
    let source = source(&store, manifest, evaluation, ArmSide::Candidate);
    let trials = source
        .trials()?
        .map(|trial| trial.map(TrialRow::of))
        .collect();
    Ok(Some(CandidateTrials {
        candidate,
        trials: Some(trials),
    }))
}
