// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in teaching models what your documents say and
// proving that they learned it, you can procure our services by sending an
// email to info@swedishembedded.com.

//! What a finished run says, read from the run's own files: the datasets
//! made and, for a trained run, each comparison's pass rates, decision and
//! statistics and whether the candidate was released.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context as _, Result};
use serde::Serialize;
use serde_json::Value;
use splinter_sdk::vocabulary::factory::product::EvalResult;

/// The datasets a run makes, by the stage that makes them.
const DATASETS: [&str; 4] = ["sft", "cpt", "preference", "policy"];

/// The comparisons of the assessment.
const COMPARISONS: [&str; 3] = ["target", "transfer", "retention"];

/// One comparison of the candidate with the unmodified student.
#[derive(Debug, Serialize)]
pub struct Comparison {
    /// The student's pass rate, absent when nothing was counted.
    pub baseline: Option<f64>,
    /// The candidate's.
    pub candidate: Option<f64>,
    /// What the paired sign test decided.
    pub decision: Value,
    /// The test's own numbers: pairs, wins, losses, unpaired slots.
    pub statistics: Value,
}

/// What a run made and measured.
#[derive(Debug, Default, Serialize)]
pub struct Summary {
    /// The records of each dataset's train file.
    pub datasets: BTreeMap<String, usize>,
    /// The portable exports made.
    pub exports: Vec<String>,
    /// Each comparison the run made (a run without training makes none).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub comparisons: BTreeMap<String, Comparison>,
    /// Whether the candidate was released; absent when the run decided none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub promoted: Option<bool>,
}

/// The summary of the run in `run`.
pub fn summarise(run: &Path) -> Result<Summary> {
    let mut summary = Summary::default();
    for name in DATASETS {
        let train = run.join(format!("datasets.{name}")).join("train.jsonl");
        if let Ok(text) = std::fs::read_to_string(&train) {
            summary.datasets.insert(
                name.to_owned(),
                text.lines().filter(|l| !l.trim().is_empty()).count(),
            );
        }
    }
    for entry in std::fs::read_dir(run).with_context(|| run.display().to_string())? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("datasets.")
            && name.ends_with("_export")
            && entry.path().join("export.json").is_file()
        {
            summary
                .exports
                .push(name.trim_start_matches("datasets.").to_owned());
        }
    }
    summary.exports.sort();
    for purpose in COMPARISONS {
        let path = run
            .join(format!("assessment.{purpose}"))
            .join("result.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let result: EvalResult = serde_json::from_str(&text)
            .with_context(|| format!("{}: not an evaluation result", path.display()))?;
        summary.comparisons.insert(
            purpose.to_owned(),
            Comparison {
                baseline: result.baseline.and_then(|arm| arm.pass_rate),
                candidate: result.candidate.and_then(|arm| arm.pass_rate),
                decision: serde_json::to_value(result.decision)?,
                statistics: result.statistics,
            },
        );
    }
    if let Ok(text) = std::fs::read_to_string(run.join("release").join("release.json")) {
        let release: Value = serde_json::from_str(&text).context("release.json")?;
        summary.promoted = release.get("promoted").and_then(Value::as_bool);
    }
    Ok(summary)
}
