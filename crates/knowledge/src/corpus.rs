// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements corpus preparation that makes an
// organisation's documents safe and fair to learn from, for its clients: one
// reader that decides what a document is, whatever form the documents come
// in. If your team needs expertise in preparing document collections for
// model training, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The one document reader: what is a document, wherever documents come
//! from.
//!
//! A **plain tree** is a directory: every UTF-8 `.md`, `.markdown`, `.txt`
//! and extensionless text file is a document; a `.jsonl` or `.json` file is
//! one document per record, its text taken from the record's text field. A
//! `manifest.jsonl` gives per-path metadata (title, author, year, language,
//! type, source_url, usage_policy, and `training` to state whether training
//! is permitted); a manifest is never a document, and applies to the paths
//! below the directory it is in. A record may state the same keys itself
//! and then outranks its file's entry. Hidden entries are left out, and so
//! are the files a product directory keeps at its root (the item index and
//! the stage's own records).
//!
//! A **prepared corpus** (it has `corpus.json`, see
//! [`splinter_core::factory::corpus`]) is read by its items: each item's
//! stored text and [`DocumentRecord`].
//!
//! [`read`] reads either, and a single prepared document's item, and is the
//! only code that decides what a document is. [`families`] groups texts
//! that print one text more than once, and [`scrub`] removes the secrets a
//! text holds.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use splinter_core::digest::Digest;
use splinter_core::factory::corpus::{
    DocumentRecord, RejectedDocument, RejectionReason, CORPUS_FILE, DOCUMENT_FILE,
};
use splinter_core::factory::items::{ItemIndex, ITEMS_FILE};
use splinter_core::terms::{Permission, UsagePolicy};
use splinter_eval::overlap::overlap_groups;

use crate::redact::redact;
use crate::sections::MARKDOWN;

/// The text field of a JSON record, unless a stage names another.
pub const TEXT_FIELD: &str = "text";

/// The per-path metadata file of a plain tree.
pub const MANIFEST_FILE: &str = "manifest.jsonl";

/// What a plain text is when it is not Markdown.
pub const PLAIN: &str = "text/plain";

/// Where an item that was made from a document (a section, a task) keeps
/// the terms the document came under.
pub const TERMS_FILE: &str = "terms.json";

/// The files a product directory keeps at its root, which are never
/// documents.
const PRODUCT_FILES: [&str; 3] = [ITEMS_FILE, "manifest.json", "stage.json"];

/// Why a corpus cannot be read.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct CorpusError(String);

impl CorpusError {
    fn at(what: impl std::fmt::Display, why: impl std::fmt::Display) -> Self {
        Self(format!("{what}: {why}"))
    }
}

/// What is stated about a document, and where it is not stated, absent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    /// Its title.
    #[serde(default)]
    pub title: Option<String>,
    /// Its author.
    #[serde(default)]
    pub author: Option<String>,
    /// The year it was written.
    #[serde(default)]
    pub year: Option<u32>,
    /// Its language.
    #[serde(default)]
    pub language: Option<String>,
    /// What kind of text it is.
    #[serde(default, rename = "type")]
    pub doc_type: Option<String>,
    /// Where it can be found.
    #[serde(default)]
    pub source_url: Option<String>,
    /// The terms it came under.
    #[serde(default)]
    pub usage_policy: Option<UsagePolicy>,
    /// Whether training on it is permitted, when that is stated apart from
    /// its usage policy.
    #[serde(default)]
    pub training: Option<Permission>,
}

/// The keys of a record that state metadata.
const METADATA_KEYS: [&str; 8] = [
    "title",
    "author",
    "year",
    "language",
    "type",
    "source_url",
    "usage_policy",
    "training",
];

impl Metadata {
    /// `self` where it states something, else `base`.
    fn over(self, base: &Metadata) -> Metadata {
        Metadata {
            title: self.title.or_else(|| base.title.clone()),
            author: self.author.or_else(|| base.author.clone()),
            year: self.year.or(base.year),
            language: self.language.or_else(|| base.language.clone()),
            doc_type: self.doc_type.or_else(|| base.doc_type.clone()),
            source_url: self.source_url.or_else(|| base.source_url.clone()),
            usage_policy: self.usage_policy.or(base.usage_policy),
            training: self.training.or(base.training),
        }
    }

    /// What a record states of itself; its other keys are its own.
    fn of_record(record: &Map<String, Value>) -> Result<Metadata, String> {
        let stated: Map<String, Value> = record
            .iter()
            .filter(|(key, _)| METADATA_KEYS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        serde_json::from_value(Value::Object(stated)).map_err(|e| e.to_string())
    }
}

/// The terms an item made from a document carries on, in its
/// [`TERMS_FILE`], so a stage that sees only the item still knows them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemTerms {
    /// The usage policy of the document the item was made from.
    pub usage_policy: UsagePolicy,
}

/// The terms the item at `dir` carries, when it states any: `None` where it
/// has no [`TERMS_FILE`].
///
/// # Errors
/// The file is there and cannot be read or is not terms: what an item states
/// is then unknown, which is not the same as stating none.
pub fn item_terms(dir: &Path) -> Result<Option<UsagePolicy>, CorpusError> {
    let path = dir.join(TERMS_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    Ok(Some(read_json::<ItemTerms>(&path)?.usage_policy))
}

/// One document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Document {
    /// Where it was read from, relative to the root; a record of a JSON
    /// file is `file#N`, N from 1.
    pub path: String,
    /// Its text.
    pub text: String,
    /// `text/markdown` or `text/plain`.
    pub media_type: &'static str,
    /// What is stated about it.
    pub metadata: Metadata,
    /// Its record, when it was read from a prepared corpus.
    pub prepared: Option<DocumentRecord>,
}

impl Document {
    /// The digest of its text.
    #[must_use]
    pub fn content(&self) -> Digest {
        Digest::of(self.text.as_bytes())
    }
}

/// Everything read: the documents in path order, and what is not one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Read {
    /// The documents, in path order.
    pub documents: Vec<Document>,
    /// The files that are not text, in path order.
    pub skipped: Vec<RejectedDocument>,
}

fn media_of(path: &str) -> &'static str {
    let file = path.split('#').next().unwrap_or(path);
    if file.ends_with(".md") || file.ends_with(".markdown") {
        MARKDOWN
    } else {
        PLAIN
    }
}

/// The documents under `root`: a plain tree, a prepared corpus, or one
/// prepared document's item. A product view of a captured input (an item
/// index beside a `files` directory) is read as the tree in `files`.
/// `text_field` names the field of a JSON record that holds its text.
///
/// # Errors
/// An unreadable file, a malformed JSON record or manifest, a manifest that
/// names no document, or a prepared document whose text is not the one its
/// record digests.
pub fn read(root: &Path, text_field: &str) -> Result<Read, CorpusError> {
    if root.join(DOCUMENT_FILE).is_file() {
        return prepared_item(root, root).map(|document| Read {
            documents: vec![document],
            skipped: Vec::new(),
        });
    }
    let root = if root.join(ITEMS_FILE).is_file() && root.join("files").is_dir() {
        root.join("files")
    } else {
        root.to_path_buf()
    };
    if root.join(CORPUS_FILE).is_file() {
        return prepared(&root);
    }
    plain(&root, text_field)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, CorpusError> {
    let text = std::fs::read_to_string(path).map_err(|e| CorpusError::at(path.display(), e))?;
    serde_json::from_str(&text).map_err(|e| CorpusError::at(path.display(), e))
}

fn prepared(root: &Path) -> Result<Read, CorpusError> {
    let index: ItemIndex = read_json(&root.join(ITEMS_FILE))?;
    let mut documents = Vec::new();
    for item in &index.items {
        documents.push(prepared_item(root, &root.join(&item.path))?);
    }
    documents.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(Read {
        documents,
        skipped: Vec::new(),
    })
}

fn prepared_item(corpus: &Path, item: &Path) -> Result<Document, CorpusError> {
    let record: DocumentRecord = read_json(&item.join(DOCUMENT_FILE))?;
    let media_type = media_of(&record.path);
    let name = if media_type == MARKDOWN {
        "text.md"
    } else {
        "text.txt"
    };
    let file = item.join(name);
    let text = std::fs::read_to_string(&file).map_err(|e| CorpusError::at(file.display(), e))?;
    if Digest::of(text.as_bytes()) != record.content {
        return Err(CorpusError::at(
            file.display(),
            format!(
                "is not the text its record digests (corpus {})",
                corpus.display()
            ),
        ));
    }
    Ok(Document {
        path: record.path.clone(),
        text,
        media_type,
        metadata: Metadata {
            title: record.title.clone(),
            author: record.author.clone(),
            year: record.year,
            language: record.language.clone(),
            doc_type: record.doc_type.clone(),
            source_url: record.source_url.clone(),
            usage_policy: Some(record.usage_policy),
            training: Some(record.training),
        },
        prepared: Some(record),
    })
}

/// Every file under `dir`, by path relative to `root`, in order; hidden
/// entries and the product files at the root left out.
fn files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), CorpusError> {
    let mut entries = std::fs::read_dir(dir)
        .map_err(|e| CorpusError::at(dir.display(), e))?
        .map(|e| {
            e.map(|e| e.path())
                .map_err(|e| CorpusError::at(dir.display(), e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort();
    for path in entries {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name.starts_with('.') || (dir == root && PRODUCT_FILES.contains(&name)) {
            continue;
        }
        if path.is_dir() {
            files(root, &path, out)?;
        } else if let Ok(relative) = path.strip_prefix(root) {
            out.push(relative.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

/// The metadata every manifest of the tree states, by the path it is for,
/// relative to the root.
fn manifests(root: &Path, files: &[String]) -> Result<BTreeMap<String, Metadata>, CorpusError> {
    let mut stated = BTreeMap::new();
    for file in files {
        let Some(directory) = file.strip_suffix(MANIFEST_FILE) else {
            continue;
        };
        if !directory.is_empty() && !directory.ends_with('/') {
            continue; // a file that only ends like one
        }
        let path = root.join(file);
        let text =
            std::fs::read_to_string(&path).map_err(|e| CorpusError::at(path.display(), e))?;
        for (n, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let at = format!("{file} line {}", n + 1);
            let mut entry: Map<String, Value> =
                serde_json::from_str(line).map_err(|e| CorpusError::at(&at, e))?;
            let Some(Value::String(named)) = entry.remove("path") else {
                return Err(CorpusError::at(at, "has no path"));
            };
            let metadata = serde_json::from_value(Value::Object(entry))
                .map_err(|e| CorpusError::at(&at, e))?;
            if stated
                .insert(format!("{directory}{named}"), metadata)
                .is_some()
            {
                return Err(CorpusError::at(at, format!("states {named} twice")));
            }
        }
    }
    Ok(stated)
}

fn plain(root: &Path, text_field: &str) -> Result<Read, CorpusError> {
    let mut names = Vec::new();
    files(root, root, &mut names)?;
    let manifest = manifests(root, &names)?;
    let mut read = Read::default();
    let mut named: BTreeSet<&str> = BTreeSet::new();
    for file in &names {
        if file.rsplit('/').next() == Some(MANIFEST_FILE) {
            continue;
        }
        named.insert(file);
        let path = root.join(file);
        let bytes = std::fs::read(&path).map_err(|e| CorpusError::at(path.display(), e))?;
        let Ok(text) = String::from_utf8(bytes) else {
            read.skipped.push(RejectedDocument {
                path: file.clone(),
                reason: RejectionReason::NotText,
            });
            continue;
        };
        let base = manifest.get(file).cloned().unwrap_or_default();
        if file.ends_with(".jsonl") || file.ends_with(".json") {
            records(file, &text, text_field, &base, &manifest, &mut read)?;
        } else {
            read.documents.push(Document {
                path: file.clone(),
                text,
                media_type: media_of(file),
                metadata: base,
                prepared: None,
            });
        }
    }
    let known: BTreeSet<&str> = named
        .into_iter()
        .chain(read.documents.iter().map(|d| d.path.as_str()))
        .collect();
    if let Some(unknown) = manifest.keys().find(|k| !known.contains(k.as_str())) {
        return Err(CorpusError::at(
            MANIFEST_FILE,
            format!("states {unknown}, which is no document"),
        ));
    }
    read.documents.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(read)
}

/// The records of the JSON Lines or JSON file `file` as documents.
fn records(
    file: &str,
    text: &str,
    text_field: &str,
    file_metadata: &Metadata,
    manifest: &BTreeMap<String, Metadata>,
    read: &mut Read,
) -> Result<(), CorpusError> {
    let values: Vec<Value> = if file.ends_with(".jsonl") {
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .enumerate()
            .map(|(n, line)| {
                serde_json::from_str(line)
                    .map_err(|e| CorpusError::at(format!("{file} record {}", n + 1), e))
            })
            .collect::<Result<_, _>>()?
    } else {
        match serde_json::from_str(text).map_err(|e| CorpusError::at(file, e))? {
            Value::Array(values) => values,
            single => vec![single],
        }
    };
    for (n, value) in values.iter().enumerate() {
        let path = format!("{file}#{}", n + 1);
        let at = || format!("{file} record {}", n + 1);
        let Some(record) = value.as_object() else {
            return Err(CorpusError::at(at(), "is not a JSON object"));
        };
        let Some(text) = record.get(text_field).and_then(Value::as_str) else {
            read.skipped.push(RejectedDocument {
                path,
                reason: RejectionReason::NotText,
            });
            continue;
        };
        let own = Metadata::of_record(record).map_err(|e| CorpusError::at(at(), e))?;
        let record_metadata = manifest.get(&path).cloned().unwrap_or_default();
        read.documents.push(Document {
            path,
            text: text.to_owned(),
            media_type: PLAIN,
            metadata: own.over(&record_metadata).over(file_metadata),
            prepared: None,
        });
    }
    Ok(())
}

/// For each of `texts`, the index of the first text of its family: texts
/// that print one text more than once, in part or in whole, are one family
/// ([`splinter_eval::overlap::overlap_groups`]).
#[must_use]
pub fn families(texts: &[&str]) -> Vec<usize> {
    overlap_groups(texts)
}

/// `text` with every recognised secret removed, and how many of each kind
/// ([`crate::redact::redact`]).
#[must_use]
pub fn scrub(text: &str) -> (String, BTreeMap<String, u32>) {
    let redacted = redact(text);
    let found = redacted
        .found
        .into_iter()
        .map(|(kind, count)| (kind.to_owned(), count))
        .collect();
    (redacted.text, found)
}

#[cfg(test)]
mod reader_spec {
    use super::*;

    fn tree(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (path, text) in files {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    /// An item's terms that cannot be read are an error, never "states none":
    /// an unreadable file must not let a restricted document pass as free.
    #[test]
    fn terms_that_cannot_be_read_are_refused_and_absent_terms_are_none() {
        let dir = tree(&[
            ("bad/terms.json", "{not json"),
            ("good/terms.json", r#"{"usage_policy": "restricted_DUA"}"#),
        ]);
        assert!(item_terms(&dir.path().join("bad")).is_err());
        assert_eq!(
            item_terms(&dir.path().join("good")).unwrap(),
            Some(UsagePolicy::RestrictedDua)
        );
        assert_eq!(item_terms(&dir.path().join("none")).unwrap(), None);
    }

    fn paths(read: &Read) -> Vec<&str> {
        read.documents.iter().map(|d| d.path.as_str()).collect()
    }

    /// Text files and records are documents; metadata files, hidden files
    /// and files that are not text are not, and a manifest's statements and
    /// a record's own reach the document in that order of strength.
    #[test]
    fn a_tree_is_documents_records_and_their_metadata() {
        let dir = tree(&[
            ("a.md", "# A\n"),
            ("b.txt", "b"),
            ("c", "c"),
            (".hidden.md", "no"),
            ("items.json", "{}"),
            ("sub/manifest.jsonl", "{\"path\": \"d.jsonl\", \"author\": \"X\", \"year\": 1800}\n{\"path\": \"d.jsonl#2\", \"year\": 1900}\n"),
            ("sub/d.jsonl", "{\"body\": \"one\", \"year\": 1850}\n{\"body\": \"two\"}\n{\"nobody\": 3}\n"),
        ]);
        std::fs::write(dir.path().join("e.bin"), [0xff, 0xfe]).unwrap();
        let read = read(dir.path(), "body").unwrap();
        assert_eq!(
            paths(&read),
            ["a.md", "b.txt", "c", "sub/d.jsonl#1", "sub/d.jsonl#2"]
        );
        let years: Vec<_> = read.documents[3..]
            .iter()
            .map(|d| d.metadata.year)
            .collect();
        assert_eq!(years, [Some(1850), Some(1900)]);
        assert_eq!(read.documents[3].metadata.author.as_deref(), Some("X"));
        assert_eq!(read.documents[0].media_type, MARKDOWN);
        let skipped: Vec<_> = read.skipped.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(skipped, ["e.bin", "sub/d.jsonl#3"]);
    }

    /// A manifest that names nothing, or states what it cannot, is refused
    /// with where it says so.
    #[test]
    fn a_manifest_that_names_no_document_or_an_unknown_key_is_refused() {
        let dir = tree(&[("a.md", "a"), ("manifest.jsonl", "{\"path\": \"b.md\"}\n")]);
        let why = read(dir.path(), TEXT_FIELD).unwrap_err().to_string();
        assert!(why.contains("b.md") && why.contains("no document"), "{why}");
        let dir = tree(&[
            ("a.md", "a"),
            ("manifest.jsonl", "{\"path\": \"a.md\", \"licence\": 1}\n"),
        ]);
        let why = read(dir.path(), TEXT_FIELD).unwrap_err().to_string();
        assert!(
            why.contains("manifest.jsonl line 1") && why.contains("licence"),
            "{why}"
        );
    }

    /// The product of a captured input is its `files` directory.
    #[test]
    fn a_captured_input_is_read_as_the_tree_it_holds() {
        let dir = tree(&[
            ("items.json", "{}"),
            ("files/a.md", "a"),
            ("files/s/b.txt", "b"),
        ]);
        assert_eq!(
            paths(&read(dir.path(), TEXT_FIELD).unwrap()),
            ["a.md", "s/b.txt"]
        );
    }
}
