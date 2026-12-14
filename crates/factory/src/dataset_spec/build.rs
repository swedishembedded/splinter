// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A specification projected, previewed and built: the records are made by
//! `dataset.project`'s SFT projection into a staging directory of the
//! snapshot store, read back and checked; a preview reports them and keeps
//! nothing, a build commits them as a snapshot when every check passed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Serialize;
use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::product::{DatasetProduct, WaterfallStep};
use splinter_store::factory::products::Staging;

use super::checks::{self, CheckResult, Line};
use super::curated::CurationSource;
use super::gather::{gather, Gathered};
use super::store::{self, Snapshot, SnapshotRecord, SnapshotSource, SNAPSHOT_SCHEMA};
use super::{DatasetSpec, SpecError, SNAPSHOT_FILE};
use crate::resolve::Resolved;
use crate::run::dataset::{Accepted, Excluded, TRAIN_FILE, VALIDATION_FILE};
use crate::training::Trainer;
use crate::view::DATASET_FILE;

/// What a preview or a build reads and asks.
pub struct BuildContext<'a> {
    /// The project directory: where specifications, annotations, reviews
    /// and snapshots are.
    pub project: &'a Path,
    /// A run resolved again from the recipe and repository it started with.
    pub resolve: &'a dyn Fn(&Path) -> Result<Resolved, String>,
    /// What checks the records with the target's tokenizer and chat
    /// template and counts their tokens: a brain service.
    pub trainer: Option<&'a dyn Trainer>,
}

/// An attempt stage a dataset learns from, with how many of its trials
/// were read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceSummary {
    /// The run, as the specification names it.
    pub run: String,
    /// The attempt stage.
    pub stage: String,
    /// The name the records give it.
    pub pass: String,
    /// The digest of its product.
    pub product: Digest,
}

/// The records' tokens in the target's tokenizer, as brain counted them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TokenTotals {
    /// The records counted.
    pub records: usize,
    /// Every token.
    pub total: u64,
    /// The tokens read but not trained on; absent when not counted.
    pub context: Option<u64>,
    /// The supervised tokens; absent when not counted.
    pub supervised: Option<u64>,
}

/// What a build of a specification would make, and whether it may.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DatasetPreview {
    /// The dataset's name.
    pub name: String,
    /// The digest of its inputs: the identity a build commits under.
    pub identity: Digest,
    /// The snapshot already committed for these inputs, when there is one.
    pub built: Option<Digest>,
    /// The objective.
    pub objective: String,
    /// The projection.
    pub projection: String,
    /// The target model.
    pub target: String,
    /// The attempt stages learned from.
    pub sources: Vec<SourceSummary>,
    /// The curation policy admitted by, and what it accepted.
    pub curation: Option<CurationSource>,
    /// How many trials remained after each step.
    pub waterfall: Vec<WaterfallStep>,
    /// The exclusions by reason.
    pub exclusions: BTreeMap<String, u64>,
    /// Every admitted trial.
    pub accepted: Vec<Accepted>,
    /// Every excluded trial, with its reason.
    pub excluded: Vec<Excluded>,
    /// The training records.
    pub train_records: usize,
    /// The validation records.
    pub validation_records: usize,
    /// The records of each task.
    pub tasks: BTreeMap<String, u64>,
    /// The records of each task family (a task without one counts as its
    /// own).
    pub families: BTreeMap<String, u64>,
    /// The groups held out for validation.
    pub held_out: Vec<String>,
    /// The records' tokens; absent when none was counted.
    pub tokens: Option<TokenTotals>,
    /// The first records, as they are written.
    pub samples: Vec<Value>,
    /// The mandatory checks.
    pub checks: Vec<CheckResult>,
}

impl DatasetPreview {
    /// Every problem the checks found, each prefixed with its check.
    #[must_use]
    pub fn problems(&self) -> Vec<String> {
        self.checks
            .iter()
            .flat_map(|c| c.problems.iter().map(move |p| format!("{}: {p}", c.check)))
            .collect()
    }
}

/// A committed snapshot, and whether it was there already.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Built {
    /// The snapshot.
    pub snapshot: Snapshot,
    /// It was committed before, from the same inputs, and nothing was built.
    pub reused: bool,
}

fn read_lines(path: &Path) -> Result<Vec<String>, SpecError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| SpecError::one(format!("{}: {e}", path.display())))?;
    Ok(text.lines().map(str::to_owned).collect())
}

fn read_rows<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Vec<T>, SpecError> {
    read_lines(path)?
        .iter()
        .map(|l| {
            serde_json::from_str(l).map_err(|e| SpecError::one(format!("{}: {e}", path.display())))
        })
        .collect()
}

/// Each record line of both splits with the trial it names first (a pair's
/// first trial), from the supervision rows the projection wrote: one per
/// record, naming its split and line.
fn lines_of(
    supervision: &[Value],
    train: &[String],
    validation: &[String],
) -> Result<Vec<Line>, SpecError> {
    let mut lines = Vec::new();
    for row in supervision {
        let (split, records) = match row["split"].as_str() {
            Some("validation") => ("validation", validation),
            _ => ("train", train),
        };
        let index = row["line"]
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .ok_or_else(|| SpecError::one(format!("a supervision row names no line: {row}")))?;
        let text = records.get(index).ok_or_else(|| {
            SpecError::one(format!(
                "the projection wrote fewer {split} records than rows"
            ))
        })?;
        // An SFT row names its trial; a row of another view names the
        // trials its record is made of.
        let trial = row["trials"].get(0).unwrap_or(row);
        let field = |key: &str| trial[key].as_str().unwrap_or_default().to_owned();
        lines.push(Line {
            split,
            index,
            text: text.clone(),
            pass: field("pass"),
            task: field("task"),
        });
    }
    Ok(lines)
}

/// The specification projected into a staging directory, read back and
/// checked.
fn stage(
    ctx: &BuildContext<'_>,
    spec: &DatasetSpec,
    gathered: &Gathered,
    identity: &Digest,
    staging: &Staging,
    samples: usize,
) -> Result<DatasetPreview, SpecError> {
    let group = |task: &str| gathered.group_of(task);
    if gathered.dataset.objective == "sft" {
        let sources = gathered.sources(ctx.project, ctx.trainer, &group);
        crate::run::dataset::sft::project(&gathered.dataset, &sources, staging)
    } else {
        let sources = gathered.view_sources(ctx.project, ctx.trainer, &group)?;
        crate::run::dataset::views::project(&spec.name, &gathered.dataset, &sources, staging)
    }
    .map_err(|e| SpecError::one(e.to_string()))?;
    let dir = staging.path();
    let product: DatasetProduct = serde_json::from_slice(
        &std::fs::read(dir.join(DATASET_FILE))
            .map_err(|e| SpecError::one(format!("{DATASET_FILE}: {e}")))?,
    )
    .map_err(|e| SpecError::one(format!("{DATASET_FILE}: {e}")))?;
    let accepted: Vec<Accepted> = read_rows(&dir.join(&product.accepted.path))?;
    let excluded: Vec<Excluded> = read_rows(&dir.join(&product.excluded.path))?;
    let supervision: Vec<Value> = read_rows(&dir.join(&product.supervision.path))?;
    let train = read_lines(&dir.join(TRAIN_FILE))?;
    let validation = read_lines(&dir.join(VALIDATION_FILE))?;
    let lines = lines_of(&supervision, &train, &validation)?;
    let checked = checks::run(gathered, ctx.trainer, &lines);
    let mut tasks: BTreeMap<String, u64> = BTreeMap::new();
    let mut families: BTreeMap<String, u64> = BTreeMap::new();
    for line in &lines {
        *tasks.entry(line.task.clone()).or_default() += 1;
        *families
            .entry(gathered.family_of(&line.task).to_owned())
            .or_default() += 1;
    }
    let held_out: BTreeSet<String> = lines
        .iter()
        .filter(|l| l.split == "validation")
        .map(|l| gathered.group_of(&l.task))
        .collect();
    let counted: Vec<_> = checked.tokens.iter().flatten().collect();
    let tokens = (!counted.is_empty()).then(|| TokenTotals {
        records: counted.len(),
        total: counted.iter().map(|c| c.total).sum(),
        context: counted.iter().map(|c| c.context).sum(),
        supervised: counted.iter().map(|c| c.supervised).sum(),
    });
    Ok(DatasetPreview {
        name: spec.name.clone(),
        identity: identity.clone(),
        built: store::existing(ctx.project, identity)?.map(|s| s.id),
        objective: spec.objective.clone(),
        projection: gathered.dataset.projection.clone(),
        target: spec.target.clone(),
        sources: gathered
            .runs
            .iter()
            .flat_map(|r| {
                r.stages.iter().map(|s| SourceSummary {
                    run: r.label.clone(),
                    stage: s.stage.clone(),
                    pass: s.pass.clone(),
                    product: s.digest.clone(),
                })
            })
            .collect(),
        curation: gathered.curated.as_ref().map(|(_, s)| s.clone()),
        waterfall: product.waterfall,
        exclusions: product.exclusions,
        accepted,
        excluded,
        train_records: train.len(),
        validation_records: validation.len(),
        tasks,
        families,
        held_out: held_out.into_iter().collect(),
        tokens,
        samples: lines
            .iter()
            .take(samples)
            .filter_map(|l| serde_json::from_str(&l.text).ok())
            .collect(),
        checks: checked.results,
    })
}

/// What a build of `spec` in the project of `ctx` would make: its records
/// made, read back and checked, then removed; nothing is committed.
///
/// # Errors
/// The specification is refused, a source cannot be read, or the
/// projection fails (every problem, together).
pub fn preview(
    ctx: &BuildContext<'_>,
    spec: &DatasetSpec,
    samples: usize,
) -> Result<DatasetPreview, SpecError> {
    let gathered = gather(ctx.project, spec, ctx.resolve, ctx.trainer)?;
    let identity = gathered.identity(spec);
    let staging = store::begin(ctx.project)?;
    let previewed = stage(ctx, spec, &gathered, &identity, &staging, samples);
    let _ = std::fs::remove_dir_all(staging.path());
    previewed
}

/// Builds `spec` in the project of `ctx`: the snapshot already committed
/// for the same inputs, or a new one when every check passes.
///
/// # Errors
/// As [`preview`]; and a check failed, with every problem of every check
/// (nothing is committed).
pub fn build(ctx: &BuildContext<'_>, spec: &DatasetSpec) -> Result<Built, SpecError> {
    let gathered = gather(ctx.project, spec, ctx.resolve, ctx.trainer)?;
    let identity = gathered.identity(spec);
    if let Some(snapshot) = store::existing(ctx.project, &identity)? {
        return Ok(Built {
            snapshot,
            reused: true,
        });
    }
    let staging = store::begin(ctx.project)?;
    let committed = stage(ctx, spec, &gathered, &identity, &staging, 0).and_then(|preview| {
        splinter_store::faults::crash_point("dataset build: records and checks written");
        let problems = preview.problems();
        if !problems.is_empty() {
            return Err(SpecError(problems));
        }
        let record = SnapshotRecord {
            schema: SNAPSHOT_SCHEMA.into(),
            name: spec.name.clone(),
            identity: identity.clone(),
            spec: spec.clone(),
            objective: spec.objective.clone(),
            projection: preview.projection.clone(),
            target: spec.target.clone(),
            sources: gathered
                .runs
                .iter()
                .flat_map(|r| {
                    r.stages.iter().map(|s| SnapshotSource {
                        run: r.label.clone(),
                        stage: s.stage.clone(),
                        pass: s.pass.clone(),
                        product: s.digest.clone(),
                        slots: s.slots.iter().flatten().cloned().collect(),
                    })
                })
                .collect(),
            collections: gathered.collections.clone(),
            annotations: gathered
                .dataset
                .annotations
                .as_ref()
                .map(|(_, d)| d.clone()),
            reviews: gathered.dataset.reviews.as_ref().map(|(_, d)| d.clone()),
            curation: gathered.curated.as_ref().map(|(_, s)| s.clone()),
            transfer: gathered.transfer.iter().map(|(f, _)| f.clone()).collect(),
            trainer: gathered.trainer.clone(),
            seed: spec.seed,
            validation: spec.validation.clone(),
            held_out: preview.held_out,
            train_records: preview.train_records,
            validation_records: preview.validation_records,
            checks: preview.checks,
        };
        let path = staging.path().join(SNAPSHOT_FILE);
        let text = serde_json::to_vec_pretty(&record).map_err(|e| SpecError::one(e.to_string()))?;
        std::fs::write(&path, text)
            .map_err(|e| SpecError::one(format!("{}: {e}", path.display())))?;
        splinter_store::faults::crash_point("dataset build: snapshot record written");
        Ok(())
    });
    match committed {
        Ok(()) => Ok(Built {
            snapshot: store::commit(ctx.project, &identity, &spec.name, staging)?,
            reused: false,
        }),
        Err(e) => {
            let _ = std::fs::remove_dir_all(staging.path());
            Err(e)
        }
    }
}
