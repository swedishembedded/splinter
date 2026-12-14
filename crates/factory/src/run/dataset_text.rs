// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining on an organisation's
// own documents, for its clients. If your team needs expertise in adapting
// models to a domain's writing, you can procure our services by sending an
// email to info@swedishembedded.com.

//! `dataset.text`: documents as a continued-pretraining dataset.
//!
//! The documents of the stage's input (a recipe input, bound to a repository
//! directory or to host paths, or another stage's product; read by the one
//! document reader, [`splinter_knowledge::corpus`], so a plain tree and a
//! prepared corpus are read alike) are captured into a source store of the
//! stage's own, and splinter-data's CPT view ([`splinter_data::Cpt`]) makes
//! a record of each one's text: a text two documents share is trained on
//! once (`duplicate`), a file that is not text or is empty is left out and
//! counted. A record is the document's text as brain's raw-text record,
//! `{"text": ...}`: the trainer encodes it as it encodes a document of
//! pretraining and supervises every token, with no chat template and no
//! turn around it, so the dataset trains by the same supervised regime as a
//! chat dataset and the product says its records are text. With
//! `max_block` a text longer than the block is several records, cut at
//! section, paragraph, sentence and, last, character boundaries so that
//! none is trained cut short and none is dropped ([`blocks`]).
//! Validation holds out whole groups, drawn by the stage's seed: the
//! duplicate family of a prepared corpus's documents, else the document.
//!
//! The product is the dataset product of [`super::dataset`], its objective
//! `cpt` and its projection the view's name.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::json;
use splinter_core::clock::SystemClock;
use splinter_core::digest::Digest;
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{BlockReport, DatasetProduct, WaterfallStep, DATASET_SCHEMA};
use splinter_core::source::{CapturedSource, Origin, PartContent};
use splinter_core::terms::{combine_policies, UsagePolicy};
use splinter_data::{Corpus, Cpt, Objective, View};
use splinter_knowledge::corpus::{read, TEXT_FIELD};
use splinter_store::factory::products::Staging;
use splinter_store::sources::SourceStore;
use splinter_store::workspace::Workspace;
use splinter_store::StateRoot;

use super::compute::product_of;
use super::dataset::{
    held_out, reason_name, write_records, write_rows, Accepted, Excluded, RecordFiles, TRAIN_FILE,
    VALIDATION_FILE,
};
use super::transmission::permit_trainer;
use super::{io, stage_error, write_json, Factory, RunError};
use crate::describe::Describing;
use crate::graph::Source;
use crate::ops::TextDatasetParams;
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;
use crate::resolve::StageCheck;
use crate::view::DATASET_FILE;

mod blocks;
use blocks::Counting;

/// A `dataset.text` stage resolved.
struct Resolved {
    params: TextDatasetParams,
    target: ModelRef,
    /// What the documents are bound to.
    documents: Source,
}

fn resolved(factory: &Factory<'_>, stage: &PlannedStage) -> Result<Resolved, RunError> {
    let params: TextDatasetParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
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
    let documents = stage
        .inputs
        .get("documents")
        .and_then(|sources| sources.first())
        .cloned()
        .ok_or_else(|| stage_error(&stage.key, "reads no documents"))?;
    Ok(Resolved {
        params,
        target,
        documents,
    })
}

/// How the stage counts a record's tokens: by the trainer when it has one.
fn counting<'a>(factory: &'a Factory<'_>, target: &'a ModelRef) -> Counting<'a> {
    Counting {
        trainer: factory.services.trainer,
        target,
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
    let text = resolved(factory, stage)?;
    let (_, digest) = product_of(factory, &text.documents)?;
    let mut parameters = json!({
        "documents": digest, "target": text.target,
        "validation": text.params.validation,
    });
    // A parameter at its default is left out, so a stage that does not name
    // it keeps the identity it had before the parameter existed.
    if let Some(limit) = text.params.max_block {
        parameters["max_block"] = json!(limit);
        parameters["counted_by"] = json!(counting(factory, &text.target).describe());
    }
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &stage.key,
        parameters,
        Vec::new(),
        "",
        Some(text.params.seed),
    ))
}

/// What `source` is called in a message.
fn label(source: &Source) -> String {
    match source {
        Source::Input(name) => format!("input {name}"),
        Source::Stage { stage, port } => format!("{stage}.{port}"),
        Source::Item => "the item".into(),
    }
}

/// A document the dataset reads: where it is, the group it is held out with
/// and the terms it came under.
struct Member {
    path: String,
    group: String,
    policy: Option<UsagePolicy>,
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let fail = |why: String| stage_error(&stage.key, why);
    let text = resolved(factory, stage)?;
    let (root, _) = product_of(factory, &text.documents)?;
    let found = read(&root, TEXT_FIELD).map_err(|e| fail(e.to_string()))?;
    let files = found.documents.len() + found.skipped.len();
    let named = label(&text.documents);
    let state = crate::execute::scratch_in(staging.path()).map_err(io(staging.path()))?;
    let store = SourceStore::new(&Workspace::at(&StateRoot::new(state.path().to_path_buf())));
    let mut corpus = Corpus::new();
    // Each part's content, by the document it is.
    let mut documents: BTreeMap<Digest, Member> = BTreeMap::new();
    for document in &found.documents {
        let path = &document.path;
        let name = path.rsplit('/').next().unwrap_or(path).to_owned();
        let captured = CapturedSource::new(
            Origin::Document { path: path.clone() },
            vec![PartContent {
                name,
                media_type: document.media_type.into(),
                bytes: document.text.clone().into_bytes(),
            }],
            &SystemClock,
        )
        .map_err(|e| fail(format!("{path}: {e}")))?;
        let id = store
            .put_source(&captured)
            .map_err(|e| fail(e.to_string()))?;
        // The editions of one text are held out together; a document with
        // no family is its own group.
        let group = document
            .prepared
            .as_ref()
            .map_or_else(|| path.clone(), |record| record.family.clone());
        let policy = document
            .prepared
            .as_ref()
            .map(|record| record.usage_policy)
            .or(document.metadata.usage_policy);
        for part in store
            .get_source(&id)
            .map_err(|e| fail(e.to_string()))?
            .parts
        {
            documents.entry(part.content).or_insert_with(|| Member {
                path: path.clone(),
                group: group.clone(),
                policy,
            });
        }
        corpus.add_source(id);
    }
    if let (Some(trainer), Some(_)) = (factory.services.trainer, text.params.max_block) {
        let restricted: Vec<String> = documents
            .values()
            .filter(|member| member.policy == Some(UsagePolicy::RestrictedDua))
            .map(|member| member.path.clone())
            .collect();
        permit_trainer(trainer, "records to count the tokens of", &restricted).map_err(&fail)?;
    }
    let view = Cpt::new(&store);
    let mut projection = view.project(&corpus).map_err(|e| fail(e.to_string()))?;
    let mut over_block: Vec<Excluded> = Vec::new();
    let mut block = None;
    if let Some(limit) = text.params.max_block {
        let counting = counting(factory, &text.target);
        let lengths = counting.lengths(&projection.records).map_err(&fail)?;
        if lengths.iter().any(|&n| n > limit) {
            let rate = counting
                .rate(&projection.records, &lengths, limit)
                .map_err(&fail)?;
            let measure = |t: &str| rate.tokens(t);
            let cut = blocks::block(&rate, limit, &measure);
            projection = Cpt::new(&store)
                .within(cut)
                .project(&corpus)
                .map_err(|e| fail(e.to_string()))?;
        }
        if counting.is_measured() {
            // The calibrated cut is checked against the target's own count.
            let lengths = counting.lengths(&projection.records).map_err(&fail)?;
            let mut kept = Vec::with_capacity(projection.records.len());
            for (record, tokens) in std::mem::take(&mut projection.records)
                .into_iter()
                .zip(lengths)
            {
                if tokens <= limit {
                    kept.push(record);
                    continue;
                }
                let member = record
                    .metadata
                    .sources
                    .first()
                    .and_then(|d| documents.get(d));
                over_block.push(Excluded {
                    pass: stage.key.clone(),
                    slot: String::new(),
                    task: member.map(|m| m.path.clone()).unwrap_or_default(),
                    reason: "longer_than_max_block".into(),
                    detail: format!(
                        "{tokens} tokens of {} where max_block is {limit}",
                        text.target
                    ),
                });
            }
            projection.records = kept;
        }
        block = Some(BlockReport {
            max_block: limit,
            counted_by: counting.describe(),
        });
    }
    if projection.records.is_empty() {
        return Err(fail(format!(
            "no text among {files} files of {named}; left out {:?}, {} over the block",
            projection.excluded,
            over_block.len()
        )));
    }
    let member_of = |record: &splinter_data::Record| -> Option<&Member> {
        record
            .metadata
            .sources
            .first()
            .and_then(|digest| documents.get(digest))
    };
    let group_of = |record: &splinter_data::Record| -> String {
        member_of(record)
            .map(|m| m.group.clone())
            .unwrap_or_default()
    };
    let groups: BTreeSet<String> = projection.records.iter().map(group_of).collect();
    let held = text
        .params
        .validation
        .as_ref()
        .map(|v| held_out(&groups, v.percent, text.params.seed))
        .unwrap_or_default();
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    let (mut accepted, mut supervision) = (Vec::new(), Vec::new());
    for record in &projection.records {
        let member = member_of(record);
        let document = member.map(|m| m.path.clone()).unwrap_or_default();
        let split = if held.contains(&group_of(record)) {
            "validation"
        } else {
            "train"
        };
        let line =
            splinter_data::dataset_line(Objective::Cpt, record).map_err(|e| fail(e.to_string()))?;
        let lines = if split == "train" {
            &mut train
        } else {
            &mut validation
        };
        supervision.push(json!({
            "split": split, "line": lines.len(), "document": document, "group": group_of(record),
        }));
        lines.push(line);
        accepted.push(Accepted {
            pass: stage.key.clone(),
            slot: String::new(),
            task: document,
            agent: String::new(),
            model: None,
            actions: 1,
            split: split.into(),
            guided: false,
        });
    }
    write_records(staging, TRAIN_FILE, &train)?;
    write_records(staging, VALIDATION_FILE, &validation)?;
    write_rows(staging, &accepted, &over_block, &supervision)?;
    let mut exclusions: BTreeMap<String, u64> = projection
        .excluded
        .iter()
        .map(|(reason, count)| {
            let name = reason_name(reason);
            (name, *count as u64)
        })
        .collect();
    if !found.skipped.is_empty() {
        *exclusions.entry("not_text".into()).or_default() += found.skipped.len() as u64;
    }
    if !over_block.is_empty() {
        exclusions.insert("longer_than_max_block".into(), over_block.len() as u64);
    }
    let waterfall = vec![
        WaterfallStep {
            step: "files".into(),
            remaining: files as u64,
        },
        WaterfallStep {
            step: "records".into(),
            remaining: (projection.records.len() + over_block.len()) as u64,
        },
        WaterfallStep {
            step: "within_block".into(),
            remaining: projection.records.len() as u64,
        },
    ];
    let terms = combine_policies(
        projection
            .records
            .iter()
            .map(|r| member_of(r).and_then(|m| m.policy)),
    );
    let record_files = RecordFiles::pinned(staging)?;
    let product = DatasetProduct {
        schema: DATASET_SCHEMA.into(),
        name: stage.key.clone(),
        objective: "cpt".into(),
        projection: view.name().to_owned(),
        admission: "supplied".into(),
        target: text.target.to_string(),
        sources: Vec::new(),
        train: record_files.train,
        validation: record_files.validation,
        accepted: record_files.accepted,
        excluded: record_files.excluded,
        supervision: record_files.supervision,
        waterfall,
        exclusions: exclusions.clone(),
        thinking: false,
        control: None,
        composition: None,
        sessions: BTreeMap::new(),
        terms,
        block,
        record_kind: Some("text".into()),
        annotations: None,
    };
    write_json(&staging.path().join(DATASET_FILE), &product)?;
    let mut report = format!(
        "# {}\n\n{} texts of {} files of {} ({} train, {} validation records).\n\n",
        stage.key,
        projection.records.len(),
        files,
        named,
        train.len(),
        validation.len()
    );
    if let Some(block) = &product.block {
        report.push_str(&format!(
            "Records are at most {} tokens of {}, counted by {}.\n\n",
            block.max_block, text.target, block.counted_by
        ));
    }
    report.push_str("| Left out | Count |\n|---|---|\n");
    for (reason, count) in &exclusions {
        report.push_str(&format!("| {reason} | {count} |\n"));
    }
    std::fs::write(staging.path().join("report.md"), report).map_err(io(staging.path()))
}

/// Resolving's checks of the stage: documents bound, pinned, and a
/// validation share that leaves documents to train on.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let stage = c.stage;
    if stage.inputs.get("documents").is_none_or(Vec::is_empty) {
        c.problem("reads no documents: bind `documents` to a recipe input or a stage's product");
    }
    c.pin_inputs();
    if let Ok(params) = stage.params::<TextDatasetParams>() {
        if params.validation.as_ref().is_some_and(|v| v.percent >= 100) {
            c.problem("holds out every document for validation");
        }
    }
}

/// Whose texts it makes into a dataset, for which model.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<TextDatasetParams>().map_or_else(
        |_| String::new(),
        |p| {
            let from = d.located(stage.input("documents"));
            format!(
                "the texts of {from} for continued pretraining of {}",
                d.model(&p.target)
            )
        },
    )
}
