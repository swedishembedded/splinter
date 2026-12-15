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
//! datasets: [runs/sed-sft#sft]             # the datasets that teach it, each RUN#STAGE
//! releases: [runs/sed-sft#release]         # the releases it is compared across (default: every release of its runs)
//! collections:                             # further evaluation collections, by kind
//!   baseline: [collections/sed-base.yaml]  # what the base is measured on before training
//!   transfer: [collections/sed-other.yaml] # unseen tasks: other instructions, values, families
//!   negative-control: [collections/unrelated.yaml] # what training should not change
//!   efficiency: [collections/sed-cost.yaml] # what is measured for its cost (tokens, time)
//! final:                                   # the sealed final collection
//!   collection: collections/sed-final.yaml # `sealed: true`: only its examiner reads it
//!   plan: eval/sed-final.yaml              # the protected plan whose examiner holds it
//! ```
//!
//! `evaluations` are its held-out collections and `retention.collections`
//! its retention collections; with `collections` and `final` every kind of
//! evaluation collection is named ([`Capability::kinds`]). The final
//! collection is sealed: its file says `sealed: true`, so nothing in the
//! project reads its tasks ([`crate::collection::load`] refuses it), and it
//! is examined only through a protected evaluation plan, whose examiner
//! alone holds the tasks and signs the verdict.
//!
//! A capability refers to collections, runs, datasets and releases by their
//! paths in the project (a dataset or a release as the committed stage
//! `RUN#STAGE` that made it); it copies none. [`load`] reads one and checks every reference;
//! [`list`] reads every capability of a project. Its status comes from the
//! project's evaluations (`crate::capability_status`), never from a
//! training loss; [`acceptance`] judges a candidate against its
//! requirements, for that status and for the release gate.

pub mod acceptance;
pub mod evaluate;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::collection;
use crate::view::{is_run, DATASET_FILE, RELEASE_FILE};

pub use acceptance::{judge, NextStep, RequirementEvidence, RequirementState};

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
    /// The datasets that teach it, each the committed dataset stage
    /// `RUN#STAGE` that made it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub datasets: Vec<String>,
    /// The releases it is compared across, each the committed release
    /// stage `RUN#STAGE`; every release of its runs when none is named.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub releases: Vec<String>,
    /// Its further evaluation collections, by kind.
    #[serde(default, skip_serializing_if = "EvaluationCollections::is_empty")]
    pub collections: EvaluationCollections,
    /// Its sealed final collection and the protected plan that examines it.
    #[serde(default, rename = "final", skip_serializing_if = "Option::is_none")]
    pub final_collection: Option<FinalCollection>,
}

/// A capability's evaluation collections beside its held-out
/// (`evaluations`) and retention ones, each kept apart from what it is
/// trained on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct EvaluationCollections {
    /// What the base model is measured on before training, under the
    /// configuration a candidate is evaluated under.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline: Vec<String>,
    /// Unseen tasks of the same procedure: other instructions, other
    /// values, other families.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfer: Vec<String>,
    /// What training for it should leave unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub negative_control: Vec<String>,
    /// What a candidate is measured on for its cost.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub efficiency: Vec<String>,
}

impl EvaluationCollections {
    /// Whether it names none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.baseline.is_empty()
            && self.transfer.is_empty()
            && self.negative_control.is_empty()
            && self.efficiency.is_empty()
    }
}

/// The sealed final collection of a capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinalCollection {
    /// The collection file; it says `sealed: true`.
    pub collection: String,
    /// The protected evaluation plan whose examiner holds its tasks.
    pub plan: String,
}

/// A kind of evaluation collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvaluationKind {
    /// What the base is measured on before training.
    Baseline,
    /// Held out from training: its `evaluations`.
    HeldOut,
    /// Unseen tasks of the same procedure.
    Transfer,
    /// What it must keep: its `retention.collections`.
    Retention,
    /// What training should leave unchanged.
    NegativeControl,
    /// What it is measured on for its cost.
    Efficiency,
    /// The sealed final collection.
    Final,
}

impl EvaluationKind {
    /// Its name, as a capability spells it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::HeldOut => "held-out",
            Self::Transfer => "transfer",
            Self::Retention => "retention",
            Self::NegativeControl => "negative-control",
            Self::Efficiency => "efficiency",
            Self::Final => "final",
        }
    }
}

impl CapabilityFile {
    /// Every evaluation collection it names, with its kind, in kind order.
    #[must_use]
    pub fn kinds(&self) -> Vec<(EvaluationKind, &str)> {
        let kinds = &self.collections;
        let retention = self.retention.iter().flat_map(|r| &r.collections);
        let mut out: Vec<(EvaluationKind, &str)> = [
            (EvaluationKind::Baseline, &kinds.baseline),
            (EvaluationKind::HeldOut, &self.evaluations),
            (EvaluationKind::Transfer, &kinds.transfer),
            (EvaluationKind::NegativeControl, &kinds.negative_control),
            (EvaluationKind::Efficiency, &kinds.efficiency),
        ]
        .into_iter()
        .flat_map(|(kind, files)| files.iter().map(move |f| (kind, f.as_str())))
        .chain(retention.map(|f| (EvaluationKind::Retention, f.as_str())))
        .chain(
            self.final_collection
                .iter()
                .map(|f| (EvaluationKind::Final, f.collection.as_str())),
        )
        .collect();
        out.sort_by_key(|(kind, _)| *kind);
        out
    }
}

/// The run and the stage a dataset or release reference (`RUN#STAGE`)
/// names.
#[must_use]
pub fn stage_reference(reference: &str) -> Option<(&str, &str)> {
    reference
        .split_once('#')
        .filter(|(run, stage)| !run.is_empty() && !stage.is_empty())
}

/// Why the reference `reference` of `field` is not a committed stage of a
/// run of `project` whose product holds `file`; none when it is.
fn reference_problem(project: &Path, field: &str, reference: &str, file: &str) -> Option<String> {
    let what = if file == DATASET_FILE {
        "dataset"
    } else {
        "release"
    };
    match stage_reference(reference) {
        None => Some(format!(
            "{field}: {reference} is not RUN#STAGE, the committed {what} stage of a run"
        )),
        Some((run, _)) if !is_run(&project.join(run)) => Some(format!(
            "{field}: {reference} names {run}, which is not a run directory"
        )),
        Some((run, stage)) if !project.join(run).join(stage).join(file).is_file() => Some(format!(
            "{field}: {reference} is not a committed {what} stage of {run}"
        )),
        Some(_) => None,
    }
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

impl Acceptance {
    /// Whether it states a criterion.
    #[must_use]
    pub fn is_stated(&self) -> bool {
        self.min_pass_rate.is_some() || self.min_difference.is_some()
    }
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

/// What is wrong with the final collection `file` names: a collection
/// that is not sealed, one also named for training or open evaluation, a
/// plan that is not protected.
fn final_problems(project: &Path, file: &CapabilityFile) -> Vec<String> {
    let Some(last) = &file.final_collection else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match collection::read_file(project, &last.collection) {
        Err(e) => out.push(format!("final: {e}")),
        Ok(found) if !found.sealed => out.push(format!(
            "final: {} is not sealed; say `sealed: true` in it so that nothing but its examiner reads its tasks",
            last.collection
        )),
        Ok(_) => {}
    }
    let open = file.tasks.iter().map(String::as_str).chain(
        file.kinds()
            .into_iter()
            .filter(|(kind, _)| *kind != EvaluationKind::Final)
            .map(|(_, p)| p),
    );
    let open: Vec<&str> = open.collect();
    if open.iter().any(|p| same_path(p, &last.collection)) {
        out.push(format!(
            "final: {} is also named for training or open evaluation; the final collection is used for neither",
            last.collection
        ));
    }
    // An open collection that holds a sealed task would show it to
    // everything the seal keeps away.
    let sealed: BTreeSet<PathBuf> = collection::sealed_task_paths(project, &last.collection)
        .unwrap_or_default()
        .into_iter()
        .collect();
    for path in open {
        let held = collection::task_sources(project, path)
            .unwrap_or_default()
            .into_iter()
            .filter(|s| sealed.contains(&s.path))
            .map(|s| s.id)
            .collect::<Vec<_>>();
        if !held.is_empty() {
            out.push(format!(
                "final: {path} holds tasks of the sealed {} ({}); narrow its include",
                last.collection,
                held.join(", ")
            ));
        }
    }
    match std::fs::read_to_string(project.join(&last.plan)) {
        Err(e) => out.push(format!("final: {}: {e}", last.plan)),
        Ok(text) => match crate::eval_plan::EvalPlan::parse(&text) {
            Err(e) => out.push(format!("final: {}: {e}", last.plan)),
            Ok(plan) if !plan.protected() => out.push(format!(
                "final: {} is not a protected plan; the final collection is examined only by an examiner that holds it and signs its verdict",
                last.plan
            )),
            Ok(_) => {}
        },
    }
    out
}

/// Whether two repository-relative paths name the same file.
fn same_path(a: &str, b: &str) -> bool {
    Path::new(a).components().eq(Path::new(b).components())
}

/// The final collections the capabilities of `project` seal, each with the
/// capability that names it; a capability that does not read is passed
/// over, its own problems are `list`'s.
#[must_use]
pub fn final_collections(project: &Path) -> Vec<(String, FinalCollection)> {
    names(project)
        .into_iter()
        .filter_map(|name| {
            let path = project.join(CAPABILITIES_DIR).join(format!("{name}.yaml"));
            let text = std::fs::read_to_string(path).ok()?;
            let file: CapabilityFile = serde_yaml::from_str(&text).ok()?;
            Some((name, file.final_collection?))
        })
        .collect()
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
    let open = file
        .tasks
        .iter()
        .map(|p| ("tasks".to_owned(), p.as_str()))
        .chain(
            file.kinds()
                .into_iter()
                .filter(|(kind, _)| *kind != EvaluationKind::Final)
                .map(|(kind, p)| (kind.name().to_owned(), p)),
        );
    for (field, path) in open {
        match collection::read_file(project, path) {
            Err(e) => problems.push(format!("{field}: {e}")),
            Ok(found) if found.sealed => problems.push(format!(
                "{field}: {path} is sealed; only the final collection's examiner reads a sealed collection"
            )),
            Ok(_) => {}
        }
    }
    problems.extend(final_problems(project, &file));
    for objective in &file.objectives {
        if !known_objective(objective) {
            problems.push(format!(
                "objective {objective:?} is not one Splinter trains"
            ));
        }
    }
    for run in &file.experiments {
        if !is_run(&project.join(run)) {
            problems.push(format!("experiments: {run} is not a run directory"));
        }
    }
    for dataset in &file.datasets {
        problems.extend(reference_problem(
            project,
            "datasets",
            dataset,
            DATASET_FILE,
        ));
    }
    for release in &file.releases {
        problems.extend(reference_problem(
            project,
            "releases",
            release,
            RELEASE_FILE,
        ));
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
