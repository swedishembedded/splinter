// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements corpus preparation that makes an
// organisation's documents safe and fair to learn from, for its clients: each
// document scrubbed, counted once, grouped with its other editions and held to
// the terms it was given under. If your team needs expertise in preparing
// document collections for model training, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Corpus preparation: documents read once, then partitioned whole.
//!
//! * `source.prepare` reads its documents with the one reader
//!   ([`splinter_knowledge::corpus`]) and makes a prepared corpus
//!   ([`splinter_core::factory::corpus`]): a document whose terms forbid
//!   training is left out and listed with that reason, as is one that is
//!   not text or has fewer than `min_chars` characters; with `redact: true`
//!   secrets are removed from every text and counted; a text that is another's exact copy is
//!   collapsed into it (the copy's path is kept); texts that print one text
//!   more than once are one family. One item per document holds its text and
//!   its record. A document that states no usage policy takes the
//!   `usage_policy` parameter, else `unknown`, which trains and is carried.
//!   The product is a function of the documents alone: the same documents
//!   prepare to the same bytes.
//! * `source.split` takes the documents of one side of a partition of a
//!   prepared corpus. Each family goes to `train`, `validation` or
//!   `transfer` by its own draw ([`crate::holdout::held_out_by_id`], from
//!   `seed` and the family), so a family is never split, adding a document
//!   moves no family that it does not join, and the stages of the three
//!   sides, given one seed and shares, are disjoint and cover the corpus.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::corpus::{
    CorpusReport, DocumentRecord, RejectedDocument, RejectionReason, CORPUS_FILE, CORPUS_SCHEMA,
    DOCUMENT_FILE, DOCUMENT_SCHEMA,
};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{item_id, Item};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_core::terms::{Permission, UsagePolicy};
use splinter_knowledge::corpus::{families, read, scrub, Document, TEXT_FIELD};

use crate::execute::{write_json, Call, Execute, Outcome};
use crate::holdout::held_out_by_id;
use crate::knowledge_ops::index;
use crate::registry::{params, Contract, OperationSpec};

/// `source.prepare`.
pub const PREPARE: &str = "source.prepare";
/// `source.split`.
pub const SPLIT: &str = "source.split";

/// The longest stem, in bytes, of an item id taken from a document's path.
const MAX_STEM: usize = 120;

fn default_text_field() -> String {
    TEXT_FIELD.into()
}

fn one() -> usize {
    1
}

/// `source.prepare`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrepareParams {
    /// The field of a JSON or JSON Lines record that holds its text.
    #[serde(default = "default_text_field")]
    pub text_field: String,
    /// The usage policy of a document that states none (`unknown` when
    /// this is not given).
    #[serde(default)]
    pub usage_policy: Option<UsagePolicy>,
    /// The fewest characters (after scrubbing, blanks at both ends not
    /// counted) a document may have.
    #[serde(default = "one")]
    pub min_chars: usize,
    /// Remove the secrets recognised in the documents before they are
    /// stored ([`splinter_knowledge::redact`]). Off unless asked for: the
    /// filter recognises shapes, and ordinary words have one too.
    #[serde(default)]
    pub redact: bool,
}

/// A side of a partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// What is trained on.
    Train,
    /// What a training run's validation is drawn from.
    Validation,
    /// What tests that the learning transfers to documents it was not
    /// trained on.
    Transfer,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Transfer => "transfer",
        }
    }
}

/// `source.split`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SplitParams {
    /// The draw: the same seed and shares give every family the same side
    /// whatever else is in the corpus.
    pub seed: u64,
    /// The share of families, in percent, that are validation.
    #[serde(default)]
    pub validation_percent: u32,
    /// The share of families, in percent, that are transfer.
    #[serde(default)]
    pub transfer_percent: u32,
    /// The side this stage takes.
    pub side: Side,
}

impl SplitParams {
    fn side_of(&self, family: &str) -> Side {
        if held_out_by_id(self.seed, family, self.transfer_percent) {
            Side::Transfer
        } else if held_out_by_id(
            self.seed,
            family,
            self.transfer_percent + self.validation_percent,
        ) {
            Side::Validation
        } else {
            Side::Train
        }
    }
}

/// The `source.prepare` operation.
pub struct Prepare;

impl OperationSpec for Prepare {
    fn descriptor(&self) -> OperationDescriptor {
        let mut documents = Port::new("documents", ArtifactKind::Files);
        documents.many = true;
        Contract {
            name: PREPARE,
            revision: 2,
            summary:
                "documents scrubbed, counted once, grouped into families and labelled with their \
                terms",
            inputs: vec![documents],
            output: Port::new("corpus", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<PrepareParams>()
    }
    fn check(&self, value: &Value) -> Result<(), String> {
        params::<PrepareParams>(value).map(|_| ())
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// The `source.split` operation.
pub struct Split;

impl OperationSpec for Split {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: SPLIT,
            revision: 1,
            summary:
                "the documents of one side of a partition of a prepared corpus, whole families at \
                a time",
            inputs: vec![Port::new("corpus", ArtifactKind::Files)],
            output: Port::new("corpus", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<SplitParams>()
    }
    fn check(&self, value: &Value) -> Result<(), String> {
        let p: SplitParams = params(value)?;
        if p.validation_percent + p.transfer_percent >= 100 {
            return Err("holds out every family: validation_percent and transfer_percent leave nothing to train".into());
        }
        Ok(())
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// A document's item id: its path, then the start of its content digest,
/// so two paths that read alike are two items.
fn id_of(path: &str, content: &Digest) -> String {
    let stem: String = path
        .chars()
        .map(|c| if c == '/' || c.is_control() { '-' } else { c })
        .collect();
    format!(
        "{}--{}",
        bounded(stem.trim_start_matches('.'), MAX_STEM),
        &content.hex()[..8]
    )
}

/// `text` cut to at most `bytes` bytes, at a character boundary: an item id is
/// bounded in bytes, which a script of multi-byte letters spends faster than
/// characters.
fn bounded(text: &str, bytes: usize) -> &str {
    let mut end = bytes.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// A document of the input, admitted: scrubbed and under its terms.
struct Admitted {
    path: String,
    text: String,
    media_type: &'static str,
    metadata: splinter_knowledge::corpus::Metadata,
    policy: UsagePolicy,
    training: Permission,
    content: Digest,
    /// The family of near duplicates the text belongs to, among every text
    /// the corpus was read from.
    family: String,
    redactions: BTreeMap<String, u32>,
}

/// The family each distinct text belongs to, by the text's digest: the
/// families of [`families`] over the distinct texts in the order of their
/// digests, each named for the text of least digest in it, which no other
/// document changes.
fn family_names<'a>(texts: impl Iterator<Item = &'a str>) -> BTreeMap<Digest, String> {
    let distinct: BTreeMap<Digest, &str> = texts
        .map(|text| (Digest::of(text.as_bytes()), text))
        .collect();
    let group = families(&distinct.values().copied().collect::<Vec<_>>());
    let digests: Vec<&Digest> = distinct.keys().collect();
    distinct
        .keys()
        .zip(group)
        .map(|(digest, first)| {
            (
                digest.clone(),
                format!("family-{}", &digests[first].hex()[..12]),
            )
        })
        .collect()
}

/// Which of `documents` are admitted (scrubbed, with their terms) and which
/// are left out, and why. A text one of whose copies forbids training is
/// left out under every path it has, and so is every text of its family: the
/// prohibition binds the text, not the file it was found in, and not the
/// editions of it.
fn admit(
    documents: Vec<Document>,
    p: &PrepareParams,
    rejected: &mut Vec<RejectedDocument>,
) -> Vec<Admitted> {
    let mut scrubbed = Vec::new();
    for document in documents {
        let policy = document
            .metadata
            .usage_policy
            .or(p.usage_policy)
            .unwrap_or(UsagePolicy::Unknown);
        let training = document
            .metadata
            .training
            .unwrap_or_else(|| policy.terms("").training);
        let (text, redactions) = if p.redact {
            scrub(&document.text)
        } else {
            (document.text.clone(), BTreeMap::new())
        };
        scrubbed.push((document, policy, training, text, redactions));
    }
    // A prohibition binds the text and every text of its family (a near
    // duplicate trains on what the forbidden one says as surely as a copy
    // does), and so does an agreement that restricts the text's use.
    let family_of = family_names(scrubbed.iter().map(|(_, _, _, text, _)| text.as_str()));
    let family_where = |wanted: &dyn Fn(UsagePolicy, Permission) -> bool| -> BTreeSet<String> {
        scrubbed
            .iter()
            .filter(|(_, policy, training, _, _)| wanted(*policy, *training))
            .map(|(_, _, _, text, _)| family_of[&Digest::of(text.as_bytes())].clone())
            .collect()
    };
    let barred = family_where(&|_, training| training == Permission::Forbidden);
    let restricted = family_where(&|policy, _| policy == UsagePolicy::RestrictedDua);
    let mut admitted = Vec::new();
    for (document, policy, training, text, redactions) in scrubbed {
        let content = Digest::of(text.as_bytes());
        let family = family_of[&content].clone();
        let policy = if restricted.contains(&family) {
            UsagePolicy::RestrictedDua
        } else {
            policy
        };
        let reason = if training == Permission::Forbidden || barred.contains(&family) {
            Some(RejectionReason::ForbidsTraining)
        } else if text.trim().chars().count() < p.min_chars {
            Some(RejectionReason::TooShort)
        } else {
            None
        };
        match reason {
            Some(reason) => rejected.push(RejectedDocument {
                path: document.path,
                reason,
            }),
            None => admitted.push(Admitted {
                content,
                family,
                path: document.path,
                text,
                media_type: document.media_type,
                metadata: document.metadata,
                policy,
                training,
                redactions,
            }),
        }
    }
    admitted
}

/// The records of `admitted`, one per distinct text: the first path of a
/// text keeps it, the others are its `duplicates`; a family is named for
/// the text of least digest in it, which no other document changes.
fn records(admitted: Vec<Admitted>) -> Vec<(DocumentRecord, Admitted)> {
    let mut distinct: BTreeMap<Digest, (Admitted, Vec<String>)> = BTreeMap::new();
    for document in admitted {
        match distinct.get_mut(&document.content) {
            // Every copy of a text carries the terms its family was bound to.
            Some((_, copies)) => copies.push(document.path),
            None => {
                distinct.insert(document.content.clone(), (document, Vec::new()));
            }
        }
    }
    distinct
        .into_values()
        .map(|(document, duplicates)| {
            let m = &document.metadata;
            let record = DocumentRecord {
                schema: DOCUMENT_SCHEMA.into(),
                id: id_of(&document.path, &document.content),
                path: document.path.clone(),
                title: m.title.clone(),
                author: m.author.clone(),
                year: m.year,
                language: m.language.clone(),
                doc_type: m.doc_type.clone(),
                source_url: m.source_url.clone(),
                media_type: document.media_type.into(),
                content: document.content.clone(),
                chars: document.text.chars().count() as u64,
                usage_policy: document.policy,
                training: document.training,
                family: document.family.clone(),
                duplicates,
                redactions: document.redactions.clone(),
            };
            (record, document)
        })
        .collect()
}

/// The file an item keeps a document's text in.
fn text_file(media_type: &str) -> &'static str {
    if media_type == splinter_knowledge::sections::MARKDOWN {
        "text.md"
    } else {
        "text.txt"
    }
}

/// The corpus of `documents` (record and text each) written to `out`, with
/// its report and item index.
fn write_corpus(
    out: &Path,
    documents: &[(DocumentRecord, String)],
    side: Option<Side>,
    rejected: Vec<RejectedDocument>,
) -> Result<(), String> {
    let mut items = Vec::new();
    let mut families: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut redactions: BTreeMap<String, u32> = BTreeMap::new();
    for (record, text) in documents {
        if !item_id(&record.id) {
            return Err(format!("{}: cannot be named {:?}", record.path, record.id));
        }
        let dir = out.join(&record.id);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let file = dir.join(text_file(&record.media_type));
        std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
        write_json(&dir.join(DOCUMENT_FILE), record)?;
        items.push(Item {
            id: record.id.clone(),
            path: record.id.clone(),
        });
        families
            .entry(record.family.clone())
            .or_default()
            .push(record.id.clone());
        for (kind, count) in &record.redactions {
            *redactions.entry(kind.clone()).or_default() += count;
        }
    }
    let mut ids: Vec<String> = documents.iter().map(|(r, _)| r.id.clone()).collect();
    ids.sort();
    write_json(
        &out.join(CORPUS_FILE),
        &CorpusReport {
            schema: CORPUS_SCHEMA.into(),
            side: side.map(|s| s.name().to_owned()),
            documents: ids,
            families,
            rejected,
            redactions,
        },
    )?;
    index(out, items)
}

impl Execute for Prepare {
    fn implementation(&self) -> String {
        format!("{PREPARE} 2")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: PrepareParams = params(call.params)?;
        let (mut documents, mut rejected) = (Vec::new(), Vec::new());
        for root in call.inputs.get("documents").into_iter().flatten() {
            let found = read(root, &p.text_field).map_err(|e| e.to_string())?;
            documents.extend(found.documents);
            rejected.extend(found.skipped);
        }
        documents.sort_by(|a, b| a.path.cmp(&b.path));
        if let Some(pair) = documents.windows(2).find(|w| w[0].path == w[1].path) {
            return Err(format!("{} is in two inputs", pair[0].path));
        }
        let prepared = records(admit(documents, &p, &mut rejected));
        if prepared.is_empty() {
            return Ok(Outcome::Rejected(format!(
                "no document to prepare; left out: {}",
                rejected.len()
            )));
        }
        rejected.sort_by(|a, b| a.path.cmp(&b.path));
        let documents: Vec<(DocumentRecord, String)> = prepared
            .into_iter()
            .map(|(record, document)| (record, document.text))
            .collect();
        write_corpus(&call.out, &documents, None, rejected)?;
        Ok(Outcome::Produced)
    }
}

impl Execute for Split {
    fn implementation(&self) -> String {
        format!("{SPLIT} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: SplitParams = params(call.params)?;
        let root = call
            .inputs
            .get("corpus")
            .and_then(|v| v.first())
            .ok_or("corpus is not bound")?;
        let mut taken = Vec::new();
        for document in read(root, TEXT_FIELD).map_err(|e| e.to_string())?.documents {
            let record = document.prepared.ok_or_else(|| {
                format!(
                    "{} is not a prepared corpus (see {PREPARE})",
                    root.display()
                )
            })?;
            if p.side_of(&record.family) == p.side {
                taken.push((record, document.text));
            }
        }
        write_corpus(&call.out, &taken, Some(p.side), Vec::new())?;
        Ok(Outcome::Produced)
    }
}
