// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A project's capabilities (`capabilities/NAME.yaml`,
//! `splinter.capability/v1`): what a model should learn, listed, read and
//! judged by the project's evaluations ([`splinter_factory::capability`]);
//! what `splinter capability list|show|status` and the workbench's
//! Capabilities view call. [`evaluate`] evaluates a candidate on a
//! capability's collections and promotes it by its requirements.

pub mod evaluate;

use std::path::Path;

use serde::Serialize;

pub use splinter_factory::capability::{
    final_collections, stage_reference, Acceptance, Capability, CapabilityError, CapabilityFile,
    EvaluationCollections, EvaluationKind, FinalCollection, NextStep, RequirementEvidence,
    RequirementState, Retention, CAPABILITIES_DIR, CAPABILITY_SCHEMA,
};
pub use splinter_factory::capability_status::{
    BaselineCheck, BaselineEvidence, CandidateEvidence, CapabilityStatus, Configuration,
    EvaluationEvidence, ReleaseEvidence, Status, TrainingEvidence,
};

use crate::project::{discover, Project};
use crate::{Config, Error};

/// One capability as a listing shows it: read, or why it could not be.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Listed {
    /// Its name.
    pub name: String,
    /// What it states, when it is valid.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capability: Option<Capability>,
    /// Why it is not valid, when it is not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Every capability of the project in `project`, by name, each read and
/// checked; one that is not valid is listed with why.
#[must_use]
pub fn list(project: &Path) -> Vec<Listed> {
    splinter_factory::capability::names(project)
        .into_iter()
        .map(
            |name| match splinter_factory::capability::load(project, &name) {
                Ok(capability) => Listed {
                    name,
                    capability: Some(capability),
                    error: None,
                },
                Err(e) => Listed {
                    name,
                    capability: None,
                    error: Some(e.to_string()),
                },
            },
        )
        .collect()
}

/// The capability `name` of the project in `project`, read and checked.
///
/// # Errors
/// No such capability, or it is not valid (every problem named).
pub fn show(project: &Path, name: &str) -> Result<Capability, Error> {
    splinter_factory::capability::load(project, name).map_err(|e| Error::Refused(e.to_string()))
}

/// Where the capability `name` of `project` stands, judged by the
/// evaluations of the project's runs (those under its run roots, or the
/// capability's own experiments), read as `config` reads runs; `seed` is the
/// seed of the evaluations' bootstrap intervals.
///
/// # Errors
/// No such capability, or it is not valid.
pub fn status(
    config: &Config,
    project: &Project,
    name: &str,
    seed: u64,
) -> Result<CapabilityStatus, Error> {
    let capability = show(&project.dir, name)?;
    Ok(splinter_factory::capability_status::status(
        &project.dir,
        &capability,
        &discover(project),
        &config.jobs.owner,
        seed,
    ))
}
