// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets that leave the building
// in the formats other trainers and hubs read, with a card that says what is
// in them and under which terms, for its clients. If your team needs
// expertise in releasing fine-tuning datasets without leaking what a teacher
// alone was shown then you can procure our services by sending an email to
// info@swedishembedded.com.

//! `dataset.export`: a dataset product as portable files.
//!
//! The input is a dataset product (`dataset.project`, `dataset.text`,
//! `dataset.import`, `dataset.extend`); the product is a tree of files, never
//! a dataset, so no training stage can read it: brain's format stays the
//! authority a model is trained from.
//!
//! For each format asked for (`formats`; every one by default) the product
//! holds `FORMAT/train.jsonl` and `FORMAT/validation.jsonl`, one line a
//! record the format can hold ([`splinter_data::export`]); a record it cannot
//! hold is counted in `export.json` under the reason, in that format's
//! `left_out`. Beside them are `export.json` (the counts, the digest of the
//! dataset product the lines were made from, the digests of the sources
//! under the records, how strongly the records are verified, the terms the
//! data came under) and `README.md`, the dataset's card.
//!
//! Only the conversation (or, of a raw-text dataset, the text) is read from the
//! lines of the dataset: what only a teacher was shown is never in an export. The stage fails when no format
//! holds any record.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_core::factory::product::DatasetProduct;
use splinter_core::terms::{Permission, Terms};
use splinter_data::export::{export_dataset_line, ExportFormat};

use crate::execute::{Call, Execute, Outcome};
use crate::knowledge_ops::write;
use crate::registry::OperationSpec;
use splinter_core::factory::execution::Isolation;

/// `dataset.export`.
pub const EXPORT: &str = "dataset.export";

/// The manifest's schema.
pub const EXPORT_SCHEMA: &str = "splinter.export/1";

/// Not `manifest.json`: that is the product's own, the run's record of its files.
const MANIFEST_FILE: &str = "export.json";
const CARD_FILE: &str = "README.md";
const DATASET_FILE: &str = "dataset.json";
const SUPERVISION_FILE: &str = "supervision.jsonl";
const SPLITS: [&str; 2] = ["train", "validation"];

fn all_formats() -> Vec<String> {
    ExportFormat::ALL.map(|f| f.name().to_owned()).to_vec()
}

/// `dataset.export`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportParams {
    /// The formats to write: `messages-jsonl` (OpenAI chat messages),
    /// `alpaca` (instruction, input, output), `sharegpt` (conversations
    /// of from and value) and `text-jsonl` (lines of `text`, the one format
    /// a continued-pretraining dataset is held by). Every one when unset.
    #[serde(default = "all_formats")]
    pub formats: Vec<String>,
}

impl ExportParams {
    fn formats(&self) -> Result<Vec<ExportFormat>, String> {
        let mut out: Vec<ExportFormat> = Vec::new();
        for name in &self.formats {
            let format = ExportFormat::ALL
                .into_iter()
                .find(|f| f.name() == name)
                .ok_or_else(|| {
                    let known: Vec<&str> = ExportFormat::ALL.iter().map(|f| f.name()).collect();
                    format!(
                        "{name:?} is not an export format; the formats are {}",
                        known.join(", ")
                    )
                })?;
            if out.contains(&format) {
                return Err(format!("{name} is named twice"));
            }
            out.push(format);
        }
        if out.is_empty() {
            return Err("names no format".into());
        }
        Ok(out)
    }
}

fn params_of(value: &Value) -> Result<ExportParams, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// The `dataset.export` operation.
pub struct Export;

impl OperationSpec for Export {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: EXPORT.into(),
            revision: 2,
            summary: "a dataset as messages-jsonl, alpaca, sharegpt and text-jsonl files with a manifest and a card; never a training input"
                .into(),
            inputs: vec![Port {
                name: "dataset".into(),
                kind: ArtifactKind::Dataset,
                many: false,
                optional: false,
            }],
            outputs: vec![Port {
                name: "export".into(),
                kind: ArtifactKind::Files,
                many: false,
                optional: false,
            }],
            parameters: serde_json::to_value(schema_for!(ExportParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, params: &Value) -> Result<(), String> {
        params_of(params)?.formats().map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// What one format came to.
#[derive(Default, Serialize)]
struct FormatReport {
    /// Lines written, over both splits.
    records: u64,
    /// Lines written to each split.
    splits: BTreeMap<String, u64>,
    /// Records the format could not hold, by reason.
    left_out: BTreeMap<String, u64>,
    /// The digest of each file written.
    files: BTreeMap<String, Digest>,
}

/// What the export says of itself.
#[derive(Serialize)]
struct Manifest {
    schema: &'static str,
    /// The digest of the dataset product the lines were made from.
    dataset: Digest,
    objective: String,
    projection: String,
    admission: String,
    /// Records in the dataset, by split.
    dataset_records: BTreeMap<String, u64>,
    formats: BTreeMap<String, FormatReport>,
    /// The digests of the source content under the records.
    sources: Vec<Digest>,
    /// Records by how they were verified: `judged` (a calibrated judge's
    /// verdict), `formal` (a verifier's), `supplied` (no verdict was made
    /// here).
    strengths: BTreeMap<String, u64>,
    /// The terms the data came under, combined; none when no part of it
    /// stated any, which a reader takes as unknown.
    terms: Option<Terms>,
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// How strongly each record of a dataset is verified, from its
/// `supervision.jsonl` and how the dataset admitted it.
fn strengths(admission: &str, supervision: &str) -> Result<BTreeMap<String, u64>, String> {
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for line in supervision.lines().filter(|l| !l.trim().is_empty()) {
        let record: Value =
            serde_json::from_str(line).map_err(|e| format!("{SUPERVISION_FILE}: {e}"))?;
        let judged = record["trials"]
            .as_array()
            .is_some_and(|trials| trials.iter().any(|t| t.get("calibration").is_some()));
        let strength = if judged {
            "judged"
        } else if admission.starts_with("verified") {
            "formal"
        } else {
            "supplied"
        };
        *counts.entry(strength.to_owned()).or_default() += 1;
    }
    Ok(counts)
}

impl Execute for Export {
    fn implementation(&self) -> String {
        format!("{EXPORT} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let formats = params_of(call.params)?.formats()?;
        let view = call
            .inputs
            .get("dataset")
            .and_then(|v| v.first())
            .ok_or("dataset is not bound")?;
        let raw = read(&view.join(DATASET_FILE))?;
        let dataset = Digest::of(raw.as_bytes());
        let product: DatasetProduct =
            serde_json::from_str(&raw).map_err(|e| format!("{DATASET_FILE}: {e}"))?;

        let mut reports: BTreeMap<String, FormatReport> = formats
            .iter()
            .map(|f| (f.name().to_owned(), FormatReport::default()))
            .collect();
        let mut sources: BTreeSet<Digest> = product.sources.iter().cloned().collect();
        let mut dataset_records: BTreeMap<String, u64> = BTreeMap::new();
        for split in SPLITS {
            let file = if split == "train" {
                &product.train
            } else {
                &product.validation
            };
            let lines = read(&view.join(&file.path))?;
            let mut written: BTreeMap<ExportFormat, Vec<String>> =
                formats.iter().map(|f| (*f, Vec::new())).collect();
            for line in lines.lines().filter(|l| !l.trim().is_empty()) {
                *dataset_records.entry(split.to_owned()).or_default() += 1;
                let value: Value =
                    serde_json::from_str(line).map_err(|e| format!("{}: {e}", file.path))?;
                for source in value["metadata"]["sources"]
                    .as_array()
                    .into_iter()
                    .flatten()
                {
                    sources.insert(
                        serde_json::from_value(source.clone())
                            .map_err(|e| format!("{}: a source digest: {e}", file.path))?,
                    );
                }
                for format in &formats {
                    let report = reports.entry(format.name().to_owned()).or_default();
                    match export_dataset_line(line, *format) {
                        Ok(text) => written.entry(*format).or_default().push(text),
                        Err(reason) => {
                            *report.left_out.entry(reason.name()).or_default() += 1;
                        }
                    }
                }
            }
            for (format, lines) in written {
                let dir = call.out.join(format.name());
                std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                let name = format!("{split}.jsonl");
                let mut text = lines.join("\n");
                if !text.is_empty() {
                    text.push('\n');
                }
                std::fs::write(dir.join(&name), &text)
                    .map_err(|e| format!("{}: {e}", dir.join(&name).display()))?;
                let report = reports.entry(format.name().to_owned()).or_default();
                report.records += lines.len() as u64;
                report.splits.insert(split.to_owned(), lines.len() as u64);
                report.files.insert(
                    format!("{}/{name}", format.name()),
                    Digest::of(text.as_bytes()),
                );
            }
        }
        if reports.values().all(|r| r.records == 0) {
            let reasons: BTreeMap<&str, &BTreeMap<String, u64>> = reports
                .iter()
                .map(|(f, r)| (f.as_str(), &r.left_out))
                .collect();
            return Err(format!(
                "no format holds any record of the dataset; left out {reasons:?}"
            ));
        }
        let supervision = read(&view.join(&product.supervision.path))?;
        let manifest = Manifest {
            schema: EXPORT_SCHEMA,
            dataset,
            objective: product.objective.clone(),
            projection: product.projection.clone(),
            admission: product.admission.clone(),
            dataset_records,
            formats: reports,
            sources: sources.into_iter().collect(),
            strengths: strengths(&product.admission, &supervision)?,
            terms: product.terms.clone(),
        };
        write(&call.out.join(MANIFEST_FILE), &manifest)?;
        std::fs::write(call.out.join(CARD_FILE), card(&manifest, &product))
            .map_err(|e| format!("{CARD_FILE}: {e}"))?;
        Ok(Outcome::Produced)
    }
}

fn permission(p: Permission) -> &'static str {
    match p {
        Permission::Allowed => "allowed",
        Permission::Unknown => "unknown",
        Permission::Forbidden => "forbidden",
    }
}

/// The dataset's card: what it holds, under which terms, how it was made.
fn card(manifest: &Manifest, product: &DatasetProduct) -> String {
    let mut out = format!(
        "# {}\n\nA {} dataset ({} view, {} admission) exported from the dataset product `{}`.\n\n## What it holds\n\n| format | train | validation | left out |\n|---|---|---|---|\n",
        product.name, manifest.objective, manifest.projection, manifest.admission, manifest.dataset
    );
    for (name, report) in &manifest.formats {
        let left: Vec<String> = report
            .left_out
            .iter()
            .map(|(why, n)| format!("{n} {why}"))
            .collect();
        let _ = writeln!(
            out,
            "| {name} | {} | {} | {} |",
            report.splits.get("train").unwrap_or(&0),
            report.splits.get("validation").unwrap_or(&0),
            if left.is_empty() {
                "none".to_owned()
            } else {
                left.join(", ")
            }
        );
    }
    out.push_str(
        "\nA record a format cannot hold is left out and counted under its reason, never written changed: \
         `messages-jsonl` holds every conversation (tools, tool calls and tool results as OpenAI writes them; an \
         assistant turn the record does not train on has `weight: 0`), `alpaca` a request answered by one trained \
         turn, `sharegpt` a conversation without tools whose every assistant turn is trained on, `text-jsonl` \
         a raw text and nothing else (a text is no conversation, and a conversation no text). Only trained \
         assistant turns are outputs. Nothing a teacher alone was shown is in a line.\n\n## Terms\n\n",
    );
    match &manifest.terms {
        Some(terms) => {
            let _ = writeln!(
                out,
                "The data came under `{}`: training {}, commercial use {}, redistribution {}.",
                terms.name,
                permission(terms.training),
                permission(terms.commercial_use),
                permission(terms.redistribution)
            );
            for condition in &terms.conditions {
                let _ = writeln!(out, "\n- {condition}");
            }
        }
        None => out.push_str(
            "No part of the data stated its terms; treat training, commercial use and redistribution as unknown.\n",
        ),
    }
    out.push_str("\n## How it was produced\n\n");
    let _ = writeln!(
        out,
        "The records are the dataset's own, cut from {} source documents or answers; each is verified as follows.\n",
        manifest.sources.len()
    );
    out.push_str("| verification | records |\n|---|---|\n");
    for (strength, n) in &manifest.strengths {
        let _ = writeln!(out, "| {strength} | {n} |");
    }
    if let Some(block) = &product.block {
        let _ = writeln!(
            out,
            "\nRecords are at most {} tokens, counted by {}.",
            block.max_block, block.counted_by
        );
    }
    out.push_str(
        "\nThis export is for other trainers and readers. It is not a training input of Splinter, whose \
         trainer reads the dataset it was made from.\n",
    );
    out
}
