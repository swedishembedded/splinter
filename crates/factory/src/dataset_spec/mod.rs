// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Datasets defined once and built across runs: a dataset specification
//! (`splinter.dataset-spec/v1`, YAML in the project's `datasets/`) names
//! the runs and trials it learns from, the annotations and review
//! decisions it honours, the evidence it admits, its objective, target,
//! longest record, validation split, sampling and seed.
//!
//! - [`DatasetSpec::problems`] checks a specification on its own,
//!   including whether its objective and projection go together
//!   ([`compatible`]).
//! - [`preview`] projects it through `dataset.project`'s own projection of
//!   its objective (the function a run's dataset stage calls: the SFT
//!   projection, or the objective's view for `preference`, `feedback` and
//!   `distill`, whose pairs and records may join attempts of several runs)
//!   and reports what a build would make: every admitted and excluded trial with its
//!   reason, the distribution over tasks and families, the supervised
//!   tokens, sample records and the mandatory checks; nothing is kept.
//! - [`build`] does the same and, when every check passes, commits an
//!   immutable, content-addressed snapshot under `datasets/snapshots/`
//!   recording every source, the projection, the annotation and review
//!   revisions, the seed and the split. The snapshot's identity is every
//!   input's digest: a changed input is a new snapshot, the same inputs
//!   are the snapshot already there, and a committed snapshot never
//!   changes. A failing check commits nothing and names every problem.
//! - [`snapshots`] and [`snapshot`] read them back; [`export`] writes one
//!   for brain and other readers, checked by brain.
//! - [`plan_snapshot_training`] trains a candidate on one without a recipe
//!   written by hand: its records imported, then the training form's
//!   `model.train` stage.

mod build;
mod checks;
mod curated;
mod export;
mod gather;
mod records;
mod store;
mod train;
mod views;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub use build::{build, preview, BuildContext, Built, DatasetPreview, SourceSummary, TokenTotals};
pub use checks::{CheckResult, CHECKS};
pub use curated::CurationSource;
pub use export::{export, SnapshotExport, EXPORT_FILE, PORTABLE_DIR};
pub use gather::PinnedFile;
pub use records::records;
pub use store::{snapshot, snapshots, Snapshot, SnapshotRecord, SnapshotSource, SNAPSHOT_FILE};
pub use train::{plan_snapshot_training, SnapshotTraining, IMPORT_STAGE, TRAINING_RUNS_DIR};

pub use crate::run::dataset::{compatible, projections_of};

use crate::ops::{Prefer, Supervise, ValidationSplit};
use crate::refine::EvidenceClass;

/// The schema tag of a dataset specification.
pub const SPEC_SCHEMA: &str = "splinter.dataset-spec/v1";
/// Where a project keeps its dataset specifications.
pub const SPECS_DIR: &str = "datasets";
/// Where a project keeps its dataset snapshots.
pub const SNAPSHOTS_DIR: &str = "datasets/snapshots";

/// Why a dataset specification cannot be previewed, built or exported.
#[derive(Debug, thiserror::Error)]
#[error("{}", .0.join("; "))]
pub struct SpecError(pub Vec<String>);

impl SpecError {
    pub(crate) fn one(why: impl Into<String>) -> Self {
        Self(vec![why.into()])
    }
}

/// A run a dataset learns from, and which of its trials.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecSource {
    /// The run directory, relative to the project or absolute.
    pub run: PathBuf,
    /// Its attempt stages whose trials are sources; every committed attempt
    /// stage of the run when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<String>,
    /// The trials (slots, `pass/task/index`) that are sources; every trial
    /// of the stages when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<String>,
}

/// A dataset specification: what a dataset is built from and how.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSpec {
    /// Always [`SPEC_SCHEMA`].
    pub schema: String,
    /// The dataset's name: a letter or digit, then letters, digits, `-`,
    /// `_` or `.`.
    pub name: String,
    /// The training objective; `sft` when unset.
    #[serde(default = "sft")]
    pub objective: String,
    /// The projection; the objective's own when unset (`native-sft` for
    /// `sft`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<String>,
    /// The model reference the records are for, whose tokenizer and chat
    /// template check them.
    pub target: String,
    /// The runs, stages and trials it learns from.
    pub sources: Vec<SpecSource>,
    /// Collection files of the project: only trials of their tasks are
    /// admitted (others are excluded as `not_in_tasks`). Every task when
    /// empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collections: Vec<String>,
    /// The project's annotation file whose committed derived trajectories
    /// are projected; read at its current revision, which the snapshot
    /// records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<String>,
    /// The project's review file whose rejections are excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviews: Option<String>,
    /// A curation policy of the project (`policies/NAME.yaml`, by name):
    /// only the trials its review queue accepted are admitted (approved by
    /// a person, or by a proposal a person accepted); every other trial is
    /// excluded as `not_accepted_by_curation`, with where it stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curation: Option<String>,
    /// The evidence classes a record may have; `original` and
    /// `verified-derived` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit: Option<Vec<EvidenceClass>>,
    /// Which actions are supervised.
    #[serde(default)]
    pub supervise: Supervise,
    /// Whether the records keep the target's reasoning.
    #[serde(default)]
    pub thinking: bool,
    /// The longest record, in the target's tokens; longer ones are excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<u64>,
    /// The validation split, grouped by task or task family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation: Option<ValidationSplit>,
    /// The most trials kept per task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_task: Option<usize>,
    /// Which trials `per_task` keeps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<Prefer>,
    /// Evaluation plans of the project that measure transfer: no task family
    /// they examine may be in the training records.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfer: Vec<String>,
    /// What the dataset's maker states about the terms of its material
    /// (training on it, commercial use, passing on what is built): the
    /// terms a candidate trained on the snapshot, and its release, carry.
    /// Unstated when not given, and such a release is not published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_policy: Option<splinter_core::terms::UsagePolicy>,
    /// The seed of the split and of every draw.
    pub seed: u64,
}

fn sft() -> String {
    "sft".into()
}

impl DatasetSpec {
    /// The specification in `text`.
    ///
    /// # Errors
    /// It is not YAML of this shape.
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        serde_yaml::from_str(text).map_err(|e| SpecError::one(format!("dataset spec: {e}")))
    }

    /// The specification in the file `path` (relative to `project` or
    /// absolute).
    ///
    /// # Errors
    /// It cannot be read or parsed.
    pub fn load(project: &Path, path: &Path) -> Result<Self, SpecError> {
        let file = project.join(path);
        let text = std::fs::read_to_string(&file)
            .map_err(|e| SpecError::one(format!("{}: {e}", file.display())))?;
        Self::parse(&text).map_err(|e| SpecError::one(format!("{}: {e}", file.display())))
    }

    /// The projection it is built by.
    ///
    /// # Errors
    /// Its objective and projection do not go together.
    pub fn projection(&self) -> Result<String, String> {
        compatible(&self.objective, self.projection.as_deref())
    }

    /// Everything wrong with it on its own; empty when it may be built.
    #[must_use]
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SPEC_SCHEMA {
            out.push(format!("schema is {}, not {SPEC_SCHEMA}", self.schema));
        }
        let named = self
            .name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric())
            && self
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        if !named {
            out.push(format!(
                "name {:?} is not a letter or digit followed by letters, digits, -, _ or .",
                self.name
            ));
        }
        match self.projection() {
            Err(why) => out.push(why),
            Ok(_) => out.extend(self.objective_problems()),
        }
        if self.target.parse::<crate::recipe::ModelRef>().is_err() {
            out.push(format!("target {} is not a model reference", self.target));
        }
        if self.sources.is_empty() {
            out.push("names no source run".into());
        }
        if self.validation.as_ref().is_some_and(|v| v.percent >= 100) {
            out.push("holds out every record for validation".into());
        }
        if let Some(v) = &self.validation {
            if v.group_by != "task" && v.group_by != "task_family" {
                out.push(format!(
                    "validation groups by {}, not task or task_family",
                    v.group_by
                ));
            }
        }
        if self.prefer.is_some() && self.per_task.is_none() {
            out.push("prefer chooses the trials a per_task limit keeps; name per_task".into());
        }
        if self.per_task == Some(0) {
            out.push("per_task: 0 keeps no trial; name at least 1".into());
        }
        if self.max_seq_len == Some(0) {
            out.push("max_seq_len: 0 keeps no record".into());
        }
        if let Some(admit) = &self.admit {
            if admit.is_empty() {
                out.push("admit names no evidence class: the dataset would admit nothing".into());
            }
            if admit.contains(&EvidenceClass::Invalid) {
                out.push("admit names invalid: a structurally unsound record never trains".into());
            }
        }
        if self.supervise == Supervise::Productive
            && self.projection().is_ok_and(|p| p != "native-sft")
        {
            out.push(
                "supervise: productive needs projection: native-sft: only the requests the model \
                 was sent show which results were errors"
                    .into(),
            );
        }
        out
    }

    /// Why its objective cannot be built across runs, or a setting does not
    /// apply to it; empty for `sft` and for an objective whose projection's
    /// inputs a specification's sources give.
    fn objective_problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        match self.objective.as_str() {
            "sft" => return out,
            o if ACROSS_RUNS.contains(&o) => {}
            "policy-gradient" => out.push(
                "a policy-gradient record weighs an attempt against the other attempts the same \
                 policy made at the task in one stage, its own samples; attempts gathered across \
                 runs are not one policy's samples, so build it with a recipe's dataset.project \
                 stage over that stage"
                    .into(),
            ),
            "retrieval" => out.push(
                "a retrieval record pairs a question with the source passage its evidence names, \
                 which only answer.collect experiences hold; a specification's sources are \
                 attempt stages, so build it with a recipe's dataset.project stage over answers"
                    .into(),
            ),
            other => out.push(format!("objective {other} cannot be built across runs")),
        }
        let objective = &self.objective;
        if self.annotations.is_some() {
            out.push(format!(
                "annotations: a {objective} record is made from the trajectory as it was \
                 recorded; message dispositions and refinements apply to an sft record"
            ));
        }
        if self.per_task.is_some() {
            out.push(format!(
                "per_task bounds the trials of an sft dataset; a {objective} dataset keeps every \
                 record its view makes"
            ));
        }
        if self.supervise != Supervise::All {
            out.push(format!(
                "supervise: chooses the actions of an sft record; a {objective} record's view \
                 decides what it trains on"
            ));
        }
        out
    }
}

/// The objectives other than `sft` a specification builds across runs:
/// those whose view reads the attempts of any stage as they were made.
pub const ACROSS_RUNS: &[&str] = &["preference", "feedback", "distill"];
