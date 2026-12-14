// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A capability: what a model should learn, stated in a project's
//! `capabilities/NAME.yaml` (`splinter.capability/v1`).
//!
//! ```yaml
//! schema: splinter.capability/v1
//! description: Edit configuration files with sed, keeping comments.
//! tasks: [collections/sed.yaml]            # the task collections it is learned from
//! objectives: [sft]                        # the training objectives that may teach it
//! evaluations: [collections/sed-held.yaml] # the collections it is measured on
//! acceptance: { min_pass_rate: 0.8, min_difference: 0.1 }
//! retention: { collections: [collections/basics.yaml], max_drop: 0.05 }
//! experiments: [runs/sed-sft]              # the runs that are its experiments (default: every run)
//! ```
//!
//! A capability refers to collections and runs by their paths in the
//! project; it copies none. [`load`] reads one and checks every reference;
//! [`list`] reads every capability of a project. Its status comes from the
//! project's evaluations ([`status`]), never from a training loss.

pub mod status;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::collection;

pub use status::{status, CapabilityStatus, Status};

/// The schema every capability file names.
pub const CAPABILITY_SCHEMA: &str = "splinter.capability/v1";

/// The directory of a project its capabilities are in.
pub const CAPABILITIES_DIR: &str = "capabilities";

/// The objectives a capability may name: those `dataset.project` projects
/// attempts for, and continued pretraining on documents.
fn known_objective(name: &str) -> bool {
    name == "cpt" || crate::ops::OBJECTIVES.contains(&name)
}

/// A capability file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityFile {
    /// Always [`CAPABILITY_SCHEMA`].
    pub schema: String,
    /// What a model should be able to do.
    pub description: String,
    /// The collection files of the tasks it is learned from.
    #[serde(default)]
    pub tasks: Vec<String>,
    /// The training objectives that may teach it.
    #[serde(default)]
    pub objectives: Vec<String>,
    /// The collection files it is measured on.
    #[serde(default)]
    pub evaluations: Vec<String>,
    /// What an evaluation must show for a candidate to be accepted.
    #[serde(default)]
    pub acceptance: Acceptance,
    /// What a candidate must keep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<Retention>,
    /// The run directories that are its experiments; every run of the
    /// project when none is named.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub experiments: Vec<String>,
}

/// What an evaluation on the capability's collections must show, beyond the
/// candidate's improvement over its baseline (the evaluation's paired
/// decision, `improved`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Acceptance {
    /// The least pass rate of the candidate, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pass_rate: Option<f64>,
    /// The least difference of the candidate's pass rate over its
    /// baseline's, -1 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_difference: Option<f64>,
}

/// What a candidate must keep: its pass rate on these collections may fall
/// below its baseline's by no more than `max_drop`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retention {
    /// The collection files of what it must keep.
    pub collections: Vec<String>,
    /// The most its pass rate may fall below the baseline's, 0 to 1.
    #[serde(default)]
    pub max_drop: f64,
}

/// A capability, read and checked.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Capability {
    /// Its name: its file's name without `.yaml`.
    pub name: String,
    /// Its file.
    pub path: PathBuf,
    /// What it states.
    #[serde(flatten)]
    pub file: CapabilityFile,
}

/// Why a capability is refused.
#[derive(Debug, thiserror::Error)]
pub enum CapabilityError {
    /// The file cannot be read.
    #[error("{path}: {message}")]
    Unreadable {
        /// The file.
        path: PathBuf,
        /// Why.
        message: String,
    },
    /// The file is no valid capability; every problem, joined.
    #[error("{path}: {problems}")]
    Invalid {
        /// The file.
        path: PathBuf,
        /// Every problem, joined.
        problems: String,
    },
    /// No capability has the name.
    #[error("the project has no capability {name:?}; it has: {known}")]
    Unknown {
        /// The name asked for.
        name: String,
        /// The capabilities there are.
        known: String,
    },
}

/// The capability `name` of `project` (`capabilities/NAME.yaml`), read and
/// checked.
///
/// # Errors
/// No such capability, or it is unreadable or invalid (every problem named).
pub fn load(project: &Path, name: &str) -> Result<Capability, CapabilityError> {
    let path = project.join(CAPABILITIES_DIR).join(format!("{name}.yaml"));
    if !path.is_file() || !plain_name(name) {
        return Err(CapabilityError::Unknown {
            name: name.to_owned(),
            known: names(project).join(", "),
        });
    }
    let text = std::fs::read_to_string(&path).map_err(|e| CapabilityError::Unreadable {
        path: path.clone(),
        message: e.to_string(),
    })?;
    let file = parse(project, &text).map_err(|problems| CapabilityError::Invalid {
        path: path.clone(),
        problems: problems.join("; "),
    })?;
    Ok(Capability {
        name: name.to_owned(),
        path,
        file,
    })
}

/// Every capability of `project`, by name; one that does not load is
/// returned as its error, so a listing shows it beside the rest.
#[must_use]
pub fn list(project: &Path) -> Vec<Result<Capability, CapabilityError>> {
    names(project)
        .iter()
        .map(|name| load(project, name))
        .collect()
}

/// The names of the capabilities of `project`, sorted.
#[must_use]
pub fn names(project: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(project.join(CAPABILITIES_DIR)) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_suffix(".yaml").map(str::to_owned)
        })
        .filter(|name| plain_name(name))
        .collect();
    names.sort();
    names
}

fn plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !name.starts_with('.')
}

/// The capability `text` states, checked against `project`: its schema, a
/// description, at least one collection to measure it on, every collection
/// and run it names there, its objectives known, its limits in range.
///
/// # Errors
/// Every problem.
pub fn parse(project: &Path, text: &str) -> Result<CapabilityFile, Vec<String>> {
    let file: CapabilityFile = serde_yaml::from_str(text).map_err(|e| vec![e.to_string()])?;
    let mut problems = Vec::new();
    if file.schema != CAPABILITY_SCHEMA {
        problems.push(format!(
            "schema is {:?}; expected {CAPABILITY_SCHEMA}",
            file.schema
        ));
    }
    if file.description.trim().is_empty() {
        problems.push("the description is empty".into());
    }
    if file.evaluations.is_empty() {
        problems.push("it names no evaluation collection, so nothing could ever measure it".into());
    }
    let retention = file.retention.iter().flat_map(|r| &r.collections);
    for (field, path) in file
        .tasks
        .iter()
        .map(|p| ("tasks", p))
        .chain(file.evaluations.iter().map(|p| ("evaluations", p)))
        .chain(retention.map(|p| ("retention", p)))
    {
        if let Err(e) = collection::read_file(project, path) {
            problems.push(format!("{field}: {e}"));
        }
    }
    for objective in &file.objectives {
        if !known_objective(objective) {
            problems.push(format!(
                "objective {objective:?} is not one Splinter trains"
            ));
        }
    }
    for run in &file.experiments {
        if !crate::run::is_run(&project.join(run)) {
            problems.push(format!("experiments: {run} is not a run directory"));
        }
    }
    let fraction = |name: &str, value: Option<f64>, low: f64| {
        value
            .filter(|v| !(low..=1.0).contains(v))
            .map(|v| format!("{name} {v} is not between {low} and 1"))
    };
    problems.extend(fraction(
        "min_pass_rate",
        file.acceptance.min_pass_rate,
        0.0,
    ));
    problems.extend(fraction(
        "min_difference",
        file.acceptance.min_difference,
        -1.0,
    ));
    if let Some(retention) = &file.retention {
        if retention.collections.is_empty() {
            problems.push("retention names no collection".into());
        }
        problems.extend(fraction("max_drop", Some(retention.max_drop), 0.0));
    }
    if problems.is_empty() {
        Ok(file)
    } else {
        Err(problems)
    }
}
