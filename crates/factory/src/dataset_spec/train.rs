// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning on curated, immutable datasets
// without a pipeline written by hand, for its clients. If your team needs
// expertise in training candidates on reviewed agent trajectories, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A candidate trained on a snapshot without a recipe written by hand: the
//! snapshot's own records (its readable directory under
//! `datasets/snapshots/`, verified when it is read) imported by a
//! `dataset.import` stage and trained by the `model.train` stage a training
//! form adds ([`TrainingForm::imported_recipe`]), under the terms its
//! specification states (`usage_policy`). The run is named by the snapshot
//! and the settings, so the same request names the same run.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::digest::{digest_of, Digest};

use super::{snapshot, SpecError};
use crate::train_form::TrainingForm;

/// The stage of the generated recipe that imports the snapshot's records.
pub const IMPORT_STAGE: &str = "dataset";

/// Where a snapshot's training runs go, below the project, by default.
pub const TRAINING_RUNS_DIR: &str = "runs";

/// A training of a snapshot, planned: nothing is written.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SnapshotTraining {
    /// The snapshot, by its content address.
    pub snapshot: Digest,
    /// The dataset's name.
    pub name: String,
    /// The snapshot's records' directory, relative to the project: what the
    /// recipe imports.
    pub records: PathBuf,
    /// Whether the records keep the target's reasoning.
    pub thinking: bool,
    /// The training run, relative to the project.
    pub run: PathBuf,
    /// The recipe the run carries out.
    pub recipe: String,
}

/// Plans training `form`'s base on the snapshot `id` of `project`, in the
/// run `out` (relative to the project; by default
/// `runs/NAME-trained-HEX`, named by the snapshot and the settings).
///
/// # Errors
/// No such snapshot, or it does not verify; it is not a supervised (`sft`)
/// dataset, which is what `dataset.import` reads; its directory is outside
/// the project; the base is not a model reference.
pub fn plan_snapshot_training(
    project: &Path,
    id: &str,
    form: &TrainingForm,
    out: Option<&Path>,
) -> Result<SnapshotTraining, SpecError> {
    let snapshot = snapshot(project, id)?;
    let record = &snapshot.record;
    if record.objective != "sft" {
        return Err(SpecError::one(format!(
            "{} is a {} dataset: a snapshot trains here as chat records (sft); a {} dataset \
             trains by a recipe's dataset.project and model.train stages",
            record.name, record.objective, record.objective
        )));
    }
    let records = snapshot
        .dir
        .strip_prefix(project)
        .map_err(|_| {
            SpecError::one(format!(
                "snapshot {} is kept outside the project ({})",
                snapshot.id,
                snapshot.dir.display()
            ))
        })?
        .to_path_buf();
    let recipe = form
        .imported_recipe(
            &format!("{}-training", record.name),
            IMPORT_STAGE,
            &records,
            record.spec.usage_policy,
        )
        .map_err(SpecError::one)?;
    let run = match out {
        Some(out) => out.to_path_buf(),
        None => {
            let named = digest_of(&(snapshot.id.to_string(), &recipe));
            PathBuf::from(TRAINING_RUNS_DIR).join(format!(
                "{}-trained-{}",
                record.name,
                &named.hex()[..12]
            ))
        }
    };
    Ok(SnapshotTraining {
        snapshot: snapshot.id.clone(),
        name: record.name.clone(),
        thinking: record.spec.thinking,
        records,
        run,
        recipe,
    })
}
