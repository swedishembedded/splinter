// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories proposed
// by a model and applied only once a person accepts them, for its clients.
// If your team needs expertise in turning agent failures and detours into
// verified training data, you can procure our services by sending an email
// to info@swedishembedded.com.

//! A model's counterfactual proposals as they stand, and a person's
//! acceptance of one, which alone makes a counterfactual of it.

use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::counterfactual::{derive, CounterfactualRequest};
use super::{read_log, Committed, RefineError, TrialName};
use crate::refine::annotations::Annotation;
use crate::refine::replay::run_dir;
use crate::refine::DerivedTrajectory;
use crate::transform_proposal::{self, TransformationProposal, PROPOSALS_FILE};

/// A proposal and what became of each transformation it proposes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProposalStatus {
    /// The proposal.
    pub proposal: TransformationProposal,
    /// For each proposed transformation, in order, the counterfactual made
    /// when a person accepted it.
    pub accepted: Vec<Option<Digest>>,
}

/// Every proposal of the project (of the trial `trial` alone when named),
/// in the order made, with what was accepted of it.
///
/// # Errors
/// The proposals or the annotation file cannot be read; a counterfactual
/// they name is missing or was changed.
pub fn proposals(
    project: &Path,
    trial: Option<&TrialName>,
) -> Result<Vec<ProposalStatus>, RefineError> {
    let all = transform_proposal::read(&project.join(PROPOSALS_FILE))
        .map_err(|e| RefineError::one(e.to_string()))?;
    let trace = match trial {
        Some(trial) => Some(super::recorded(trial)?.trace),
        None => None,
    };
    let log = read_log(project)?;
    let mut made = Vec::new();
    for event in &log.events {
        if let Annotation::Counterfactual { derived, .. } = &event.annotation {
            let loaded = DerivedTrajectory::load(project, derived).map_err(RefineError::one)?;
            if let Some(c) = loaded.counterfactual {
                if let Some(proposal) = c.proposal {
                    made.push((proposal, c.transformation, derived.clone()));
                }
            }
        }
    }
    Ok(all
        .into_iter()
        .filter(|p| trace.as_ref().is_none_or(|t| &p.trace == t))
        .map(|proposal| {
            let accepted = proposal
                .transformations
                .iter()
                .map(|proposed| {
                    let wanted = proposed.transformation().ok();
                    made.iter()
                        .find(|(id, t, _)| id == &proposal.id && Some(t) == wanted.as_ref())
                        .map(|(_, _, derived)| derived.clone())
                })
                .collect();
            ProposalStatus { proposal, accepted }
        })
        .collect())
}

/// A person's acceptance of a proposal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptRequest {
    /// The proposal.
    pub proposal: Digest,
    /// The transformation of it accepted, by its place; every one when
    /// `None`.
    pub index: Option<usize>,
    /// Who accepts.
    pub author: String,
}

/// Accepts the proposal `request` names, or one transformation of it: each
/// becomes a counterfactual of its trial that names the proposal, with the
/// proposal's reason ([`derive`]). Accepting one again makes no second one.
///
/// # Errors
/// No such proposal or transformation; the proposal has none (its answer
/// was refused); a counterfactual cannot be made.
pub fn accept(project: &Path, request: &AcceptRequest) -> Result<Vec<Committed>, RefineError> {
    let all = proposals(project, None)?;
    let status = all
        .iter()
        .find(|s| s.proposal.id == request.proposal)
        .ok_or_else(|| RefineError::one(format!("no proposal {}", request.proposal)))?;
    let proposal = &status.proposal;
    if proposal.transformations.is_empty() {
        return Err(RefineError::one(format!(
            "proposal {} proposes nothing: {}",
            proposal.id,
            proposal.problems.join("; ")
        )));
    }
    let chosen: Vec<usize> = match request.index {
        Some(index) if index < proposal.transformations.len() => vec![index],
        Some(index) => {
            return Err(RefineError::one(format!(
                "proposal {} proposes {} transformations; there is no {index}",
                proposal.id,
                proposal.transformations.len()
            )))
        }
        None => (0..proposal.transformations.len()).collect(),
    };
    let trial = TrialName {
        run: run_dir(project, &proposal.trial.run.to_string_lossy()),
        ..proposal.trial.clone()
    };
    let mut made = Vec::new();
    for index in chosen {
        if let Some(id) = &status.accepted[index] {
            made.push(Committed {
                path: DerivedTrajectory::path(project, id),
                derived: DerivedTrajectory::load(project, id).map_err(RefineError::one)?,
                id: id.clone(),
            });
            continue;
        }
        let proposed = &proposal.transformations[index];
        made.push(derive(
            project,
            &CounterfactualRequest {
                trial: trial.clone(),
                transformation: proposed.transformation().map_err(RefineError::one)?,
                reason: proposed.reason.clone(),
                author: request.author.clone(),
                proposal: Some(proposal.id.clone()),
            },
        )?);
    }
    Ok(made)
}
