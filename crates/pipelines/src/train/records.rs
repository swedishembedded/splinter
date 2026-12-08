// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements gated self-improvement loops where a model
// update is adopted only on held-out evidence. If your team needs expertise
// in evaluation-gated fine-tuning, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The dataset files a training run reads: the run's datasets concatenated
//! into one record file, and their records split as training splits them.

use std::path::{Path, PathBuf};

use splinter_core::dataset::DatasetId;
use splinter_data::holdout::holdout_split_records;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};

use super::TrainPlan;

/// The records of `datasets`, concatenated in order, split as training
/// splits them: `(trained on, held out)`. A record is a non-blank line.
pub(crate) fn split_records(
    ctx: &Context,
    datasets: &[DatasetId],
) -> Result<(Vec<String>, Vec<String>), OrchestratorError> {
    let mut records = Vec::new();
    for id in datasets {
        let stored = ctx.datasets().get(id)?;
        let text = std::fs::read_to_string(&stored.path).map_err(io(&stored.path))?;
        records.extend(
            text.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(str::to_string),
        );
    }
    Ok(match holdout_split_records(&records)? {
        Some((train, held_out)) => (
            train.into_iter().cloned().collect(),
            held_out.into_iter().cloned().collect(),
        ),
        None => (records, Vec::new()),
    })
}

/// `plan`'s datasets concatenated in order into one file in its directory.
pub(super) fn combine(plan: &TrainPlan) -> Result<PathBuf, OrchestratorError> {
    let paths: Vec<&Path> = plan.datasets.iter().map(|d| d.path.as_path()).collect();
    concatenate(&paths, &plan.dir.join("dataset.jsonl"))
}

/// The records of `files`, in order, written to `into`; a record is a
/// non-blank line.
pub(super) fn concatenate(files: &[&Path], into: &Path) -> Result<PathBuf, OrchestratorError> {
    let mut text = String::new();
    for file in files {
        for line in std::fs::read_to_string(file)
            .map_err(io(file))?
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            text.push_str(line);
            text.push('\n');
        }
    }
    std::fs::write(into, &text).map_err(io(into))?;
    Ok(into.to_path_buf())
}
