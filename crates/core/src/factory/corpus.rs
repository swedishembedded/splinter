// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements corpus preparation that makes an
// organisation's documents safe and fair to learn from, for its clients: each
// document scrubbed, counted once, grouped with its other editions and held to
// the terms it was given under. If your team needs expertise in preparing
// document collections for model training, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A prepared corpus (`splinter.corpus/1`): documents that were read once,
//! scrubbed of secrets, collapsed where one text is another's exact copy,
//! grouped into families of editions of one text, and labelled with the
//! terms they came under.
//!
//! A prepared corpus is a collection product: its root holds [`CORPUS_FILE`]
//! (the [`CorpusReport`]) and the item index, and each document is an item
//! holding its text and [`DOCUMENT_FILE`] (the [`DocumentRecord`]). Whatever
//! reads documents reads a plain tree or a prepared corpus alike through
//! one reader (`splinter_knowledge::corpus`).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::digest::Digest;
use crate::terms::{Permission, UsagePolicy};

/// The schema of a [`CorpusReport`].
pub const CORPUS_SCHEMA: &str = "splinter.corpus/1";

/// The schema of a [`DocumentRecord`].
pub const DOCUMENT_SCHEMA: &str = "splinter.document/1";

/// Where a prepared corpus keeps its report, at the product's root.
pub const CORPUS_FILE: &str = "corpus.json";

/// Where a prepared document keeps its record, in its item.
pub const DOCUMENT_FILE: &str = "document.json";

/// What a prepared document is, as its item records it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DocumentRecord {
    /// Always [`DOCUMENT_SCHEMA`].
    pub schema: String,
    /// The document's item id, stable for its path and content.
    pub id: String,
    /// Where it was read from, relative to the input; a record of a JSON
    /// Lines file is `file#N`, N counting records from 1.
    pub path: String,
    /// Its title, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Its author, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// The year it was written, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<u32>,
    /// Its language, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// What kind of text it is (a letter, a manual), when stated.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub doc_type: Option<String>,
    /// Where it can be found, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// `text/markdown` or `text/plain`.
    pub media_type: String,
    /// The digest of its stored text (after scrubbing): two documents with
    /// one digest are one document.
    pub content: Digest,
    /// Its length in characters.
    pub chars: u64,
    /// The usage policy it came under: the one stated for it, else the one
    /// the preparation was given for documents that state none.
    pub usage_policy: UsagePolicy,
    /// Whether training on it is permitted: what the usage policy gives,
    /// unless the document states otherwise.
    pub training: Permission,
    /// The family of editions of one text it belongs to (documents of one
    /// family are never split apart).
    pub family: String,
    /// The paths of the exact copies collapsed into it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub duplicates: Vec<String>,
    /// How many secrets of each kind were removed from its text.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub redactions: BTreeMap<String, u32>,
}

/// Why a document is not in the corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RejectionReason {
    /// Its terms forbid training on it.
    ForbidsTraining,
    /// It has fewer characters than the preparation asks for.
    TooShort,
    /// It is not UTF-8 text.
    NotText,
}

/// A document left out, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RejectedDocument {
    /// Where it was read from.
    pub path: String,
    /// Why it is not in the corpus.
    pub reason: RejectionReason,
}

/// What a prepared corpus holds, at its root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorpusReport {
    /// Always [`CORPUS_SCHEMA`].
    pub schema: String,
    /// The side of a partition this corpus is (`train`, `validation`,
    /// `transfer`); absent for a corpus that was not partitioned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<String>,
    /// The ids of its documents, in order.
    pub documents: Vec<String>,
    /// Each family's documents, by family.
    pub families: BTreeMap<String, Vec<String>>,
    /// The documents left out, in path order.
    #[serde(default)]
    pub rejected: Vec<RejectedDocument>,
    /// How many secrets of each kind were removed from all documents.
    #[serde(default)]
    pub redactions: BTreeMap<String, u32>,
}
