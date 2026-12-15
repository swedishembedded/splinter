// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the reuse of published, verified training
// records in reproducible learning runs, for its clients. If your team needs
// expertise in carrying curated datasets into training pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! `dataset.import`: training records made elsewhere, as a dataset product.
//!
//! The stage's input is a directory that holds `train.jsonl` and,
//! optionally, `validation.jsonl`: a recipe input naming one of the
//! repository, or the product of a stage above (an operator of the task
//! repository that writes records its own way). They are chat records in the
//! form `dataset.project` writes (`messages`, `tools`, `metadata`, every
//! message stating `train` and a supervised one carrying `train: true`). Nothing is projected and no
//! record is rewritten: the lines are carried over byte for byte, so a
//! published dataset trains exactly as published. A record that is not a
//! supervised chat is refused with its line and the stage fails, never
//! dropped; a record the target's trainer counts past `max_block` is
//! excluded and listed, as `dataset.project` does. The files are
//! the stage's responsibility to vouch for: a task of both files, or
//! reasoning in a dataset for no-think mode, is refused, but whether a trial
//! was verified, or a task is examination material, is not something the
//! records can say.
//!
//! The product is the dataset product of [`super::dataset`]
//! (`train.jsonl`, `validation.jsonl`, `accepted.jsonl`, `excluded.jsonl`,
//! `supervision.jsonl`, `dataset.json`, `report.md`), its projection
//! `imported`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{DatasetProduct, WaterfallStep, DATASET_SCHEMA};
use splinter_data::load::{read_records, ChatRecord, Record};
use splinter_store::factory::products::Staging;

use super::dataset::{
    write_records, write_rows, Accepted, Excluded, RecordFiles, TRAIN_FILE, VALIDATION_FILE,
};
use super::{io, stage_error, write_json, Factory, RunError};
use crate::describe::Describing;
use crate::graph::Source;
use crate::ops::ImportDatasetParams;
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::resolve::StageCheck;
use crate::view::DATASET_FILE;

/// The projection an imported dataset records.
pub const PROJECTION: &str = "imported";
/// The admission an imported dataset records: what its records were
/// admitted by is not known here.
pub const ADMISSION: &str = "supplied";

/// An `dataset.import` stage resolved.
struct Resolved {
    params: ImportDatasetParams,
    target: ModelRef,
    /// What the records are called: the repository directory of a recipe
    /// input, or the stage and port they are a product of.
    records: String,
    /// What `records` is bound to.
    source: Source,
}

fn resolved(factory: &Factory<'_>, stage: &PlannedStage) -> Result<Resolved, RunError> {
    let params: ImportDatasetParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let target = factory
        .resolved
        .model(&params.target)
        .cloned()
        .ok_or_else(|| {
            stage_error(
                &stage.key,
                format!("model role {} is not bound", params.target),
            )
        })?;
    let source = stage
        .inputs
        .get("records")
        .and_then(|sources| sources.first())
        .cloned()
        .ok_or_else(|| stage_error(&stage.key, "imports no records"))?;
    let records = match &source {
        Source::Input(name) => factory
            .resolved
            .compiled
            .inputs
            .get(name)
            .and_then(|input| input.path.clone())
            .ok_or_else(|| stage_error(&stage.key, "imports no records of the repository"))?,
        Source::Stage { stage, port } => format!("{stage}.{port}"),
        Source::Item => return Err(stage_error(&stage.key, "imports an item, not records")),
    };
    Ok(Resolved {
        params,
        target,
        records,
        source,
    })
}

/// Where the records are read from, and the digest that pins them: the
/// repository directory as the run locked it, or the product of the stage
/// that made them.
fn located(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    import: &Resolved,
) -> Result<(PathBuf, Digest), RunError> {
    match &import.source {
        Source::Stage { stage: made, .. } => {
            Ok((factory.view(made), factory.product(made)?.1.digest()))
        }
        _ => {
            let digest = factory
                .resolved
                .lock
                .files
                .get(&import.records)
                .cloned()
                .ok_or_else(|| {
                    stage_error(&stage.key, format!("{} was not resolved", import.records))
                })?;
            Ok((factory.resolved.repository.join(&import.records), digest))
        }
    }
}

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(check),
    describe: Some(describe),
    identity,
    produce,
    records_revisions: false,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let import = resolved(factory, stage)?;
    if import.params.max_block.is_some() && factory.services.trainer.is_none() {
        return Err(stage_error(
            &stage.key,
            "max_block needs the trainer to count the target's tokens",
        ));
    }
    let (_, digest) = located(factory, stage, &import)?;
    let trainer = factory
        .services
        .trainer
        .filter(|_| import.params.max_block.is_some())
        .map(|t| t.identity());
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &stage.key,
        json!({
            "records": [import.records, digest], "target": import.target,
            "max_block": import.params.max_block, "thinking": import.params.thinking,
        }),
        Vec::new(),
        trainer.as_deref().unwrap_or_default(),
        None,
    ))
}

/// One record line, checked.
struct Line {
    text: String,
    group: String,
    /// The messages the loss covers, by index.
    supervised: Vec<usize>,
}

/// The lines of `path`, each a supervised chat record, or why not.
fn read_lines(path: &Path, thinking: bool) -> Result<Vec<Line>, String> {
    let mut lines = Vec::new();
    for (number, record) in read_records::<ChatRecord>(path).map_err(|e| e.to_string())? {
        let at = |why: &str| format!("{} line {number}: {why}", path.display());
        if let Some(message) = record.unstated_train() {
            return Err(at(&format!(
                "message {message} states no `train` (the trainer needs it on every message)"
            )));
        }
        let supervised = record.supervised();
        if supervised.is_empty() {
            return Err(at("supervises no message (`train: true`)"));
        }
        if !thinking && record.has_reasoning() {
            return Err(at(
                "keeps a turn's reasoning in a dataset for no-think mode (`thinking: false`)",
            ));
        }
        lines.push(Line {
            text: record.line().to_owned(),
            group: record
                .group()
                .map_or_else(|| format!("line {number}"), str::to_owned),
            supervised,
        });
    }
    Ok(lines)
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let import = resolved(factory, stage)?;
    let (directory, digest) = located(factory, stage, &import)?;
    let read = |name: &str, required: bool| -> Result<Vec<Line>, RunError> {
        let path = directory.join(name);
        if !required && !path.exists() {
            return Ok(Vec::new());
        }
        read_lines(&path, import.params.thinking).map_err(|e| stage_error(&stage.key, e))
    };
    let mut splits = vec![
        ("train", read(TRAIN_FILE, true)?),
        ("validation", read(VALIDATION_FILE, false)?),
    ];
    let raw: u64 = splits.iter().map(|(_, lines)| lines.len() as u64).sum();
    if splits[0].1.is_empty() {
        return Err(stage_error(
            &stage.key,
            format!("{} holds no training record", import.records),
        ));
    }
    let shared: Vec<&String> = {
        let train: BTreeSet<&String> = splits[0].1.iter().map(|l| &l.group).collect();
        let held: BTreeSet<&String> = splits[1].1.iter().map(|l| &l.group).collect();
        train.intersection(&held).copied().collect()
    };
    if !shared.is_empty() {
        return Err(stage_error(
            &stage.key,
            format!("groups in both splits: {shared:?}"),
        ));
    }
    let mut excluded: Vec<Excluded> = Vec::new();
    if let (Some(limit), Some(trainer)) = (import.params.max_block, factory.services.trainer) {
        for (split, lines) in &mut splits {
            let texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
            let lengths = trainer
                .measure(&import.target, &texts)
                .map_err(|e| stage_error(&stage.key, e))?;
            let mut kept = Vec::new();
            for (line, tokens) in std::mem::take(lines).into_iter().zip(lengths) {
                if tokens > limit {
                    excluded.push(Excluded {
                        pass: (*split).to_owned(),
                        slot: String::new(),
                        task: line.group.clone(),
                        reason: "longer_than_max_block".into(),
                        detail: format!(
                            "{tokens} tokens of {} where max_block is {limit}",
                            import.target
                        ),
                    });
                } else {
                    kept.push(line);
                }
            }
            *lines = kept;
        }
    }
    let (mut accepted, mut supervision) = (Vec::new(), Vec::new());
    for (split, lines) in &splits {
        for (index, line) in lines.iter().enumerate() {
            accepted.push(Accepted {
                pass: import.records.clone(),
                slot: format!("{split}/{index}"),
                task: line.group.clone(),
                agent: "imported".into(),
                model: None,
                actions: line.supervised.len(),
                split: (*split).to_owned(),
                guided: false,
            });
            supervision.push(json!({
                "split": split, "line": index, "pass": import.records, "task": line.group,
                "supervised_messages": line.supervised,
            }));
        }
    }
    if splits[0].1.is_empty() {
        return Err(stage_error(
            &stage.key,
            format!("every training record is longer than max_block ({excluded:?})"),
        ));
    }
    for (split, name) in [("train", TRAIN_FILE), ("validation", VALIDATION_FILE)] {
        let lines = splits
            .iter()
            .find(|(s, _)| *s == split)
            .map_or(&[][..], |(_, lines)| lines);
        write_records(staging, name, lines.iter().map(|l| l.text.as_str()))?;
    }
    write_rows(staging, &accepted, &excluded, &supervision)?;
    let mut exclusions = std::collections::BTreeMap::new();
    for e in &excluded {
        *exclusions.entry(e.reason.clone()).or_insert(0u64) += 1;
    }
    let waterfall = vec![
        WaterfallStep {
            step: "supplied_records".into(),
            remaining: raw,
        },
        WaterfallStep {
            step: "accepted".into(),
            remaining: accepted.len() as u64,
        },
    ];
    let files = RecordFiles::pinned(staging)?;
    let product = DatasetProduct {
        schema: DATASET_SCHEMA.into(),
        name: stage.key.clone(),
        objective: "sft".into(),
        projection: PROJECTION.into(),
        admission: ADMISSION.into(),
        target: import.target.to_string(),
        sources: vec![digest],
        train: files.train,
        validation: files.validation,
        accepted: files.accepted,
        excluded: files.excluded,
        supervision: files.supervision,
        waterfall,
        exclusions,
        thinking: import.params.thinking,
        control: None,
        composition: None,
        sessions: std::collections::BTreeMap::new(),
        terms: import.params.usage_policy.map(|p| p.terms(p.as_str())),
        block: None,
        record_kind: None,
        annotations: None,
    };
    write_json(&staging.path().join(DATASET_FILE), &product)?;
    let held = splits[1].1.len();
    let report = format!(
        "# Dataset {}\n\nImported from {}: {} records supplied, {} train and {held} validation \
         accepted, {} excluded. Mode: {}.\n",
        stage.key,
        import.records,
        raw,
        splits[0].1.len(),
        excluded.len(),
        if import.params.thinking {
            "thinking"
        } else {
            "no-think"
        },
    );
    std::fs::write(staging.path().join("report.md"), report).map_err(io(staging.path()))
}

/// Resolving's checks of the stage: records bound, pinned, and a target
/// that is a base model, never a champion.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    if stage.inputs.get("records").is_none_or(Vec::is_empty) {
        c.problem(
            "imports no records: bind `records` to a recipe input or a stage's product (a directory of train.jsonl and validation.jsonl)",
        );
    }
    c.pin_inputs();
    if let Ok(params) = stage.params::<ImportDatasetParams>() {
        if compiled
            .models
            .get(&params.target)
            .is_some_and(ModelRef::is_champion)
        {
            c.problem("a champion is served, never a dataset's target: name the base model");
        }
    }
}

/// Whose records it imports, for which model.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<ImportDatasetParams>().map_or_else(
        |_| String::new(),
        |p| {
            let from = stage.source("records").map_or_else(
                || d.located(stage.input("records")),
                |made| format!("the stage {made}"),
            );
            format!(
                "import the training records of {from} for {}",
                d.model(&p.target)
            )
        },
    )
}
