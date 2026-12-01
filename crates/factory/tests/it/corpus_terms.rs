// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements corpus preparation that honours the terms
// a document comes under, for its clients. If your team needs expertise in
// training on documents whose owners restrict it, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A prohibition on training binds the text, not the path it was found at, and
//! not the family of editions that print it.

use std::collections::BTreeSet;

use crate::corpus::{fixture, json, prepared, records, MANIFEST, PUMP};
use crate::repo::Repo;

/// A prohibition on training binds the text, not the path it was found at:
/// a copy that forbids it takes every other copy of the same text out too.
#[test]
fn a_copy_that_forbids_training_binds_every_copy_of_its_text() {
    let repo = Repo::new();
    fixture(&repo);
    repo.write("documents/secret/pump-copy.txt", PUMP);
    repo.write(
        "documents/manifest.jsonl",
        &format!(
            "{MANIFEST}{}\n",
            r#"{"path": "secret/pump-copy.txt", "usage_policy": "research_only", "training": "forbidden"}"#
        ),
    );
    let dir = prepared(&repo);
    let report = json(&dir.path().join("corpus/corpus.json"));
    let forbidden: BTreeSet<&str> = report["rejected"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["reason"] == "forbids_training")
        .map(|r| r["path"].as_str().unwrap())
        .collect();
    assert!(
        forbidden.contains("manuals/pump.txt") && forbidden.contains("secret/pump-copy.txt"),
        "{forbidden:?}"
    );
    assert!(records(dir.path(), "train")
        .keys()
        .chain(records(dir.path(), "validation").keys())
        .chain(records(dir.path(), "transfer").keys())
        .all(|path| !path.contains("pump")));
}

/// A prohibition on training binds the family too: an edition that forbids
/// it takes the other editions of its text out, which would otherwise train
/// on what the forbidden one only adds to.
#[test]
fn a_document_that_forbids_training_binds_its_whole_family() {
    let repo = Repo::new();
    fixture(&repo);
    repo.write(
        "documents/manifest.jsonl",
        &format!(
            "{MANIFEST}{}\n",
            r#"{"path": "letters/first-second-edition.md", "usage_policy": "research_only", "training": "forbidden"}"#
        ),
    );
    let dir = prepared(&repo);
    let report = json(&dir.path().join("corpus/corpus.json"));
    let forbidden: BTreeSet<&str> = report["rejected"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["reason"] == "forbids_training")
        .map(|r| r["path"].as_str().unwrap())
        .collect();
    for path in [
        "letters/first.md",
        "reprint/first.md",
        "letters/first-second-edition.md",
    ] {
        assert!(forbidden.contains(path), "{path}: {forbidden:?}");
    }
    assert!(!forbidden.contains("manuals/pump.txt"), "{forbidden:?}");
}

/// A data use agreement binds the family too: an edition under one makes the
/// other editions of its text restricted, as it makes every copy, so none of
/// them is sent to a model that is not local.
#[test]
fn a_document_under_a_data_use_agreement_binds_its_whole_family() {
    let repo = Repo::new();
    fixture(&repo);
    repo.write(
        "documents/manifest.jsonl",
        &format!(
            "{MANIFEST}{}\n",
            r#"{"path": "letters/first-second-edition.md", "usage_policy": "restricted_DUA"}"#
        ),
    );
    let dir = prepared(&repo);
    let policies: std::collections::BTreeMap<String, String> = ["train", "validation", "transfer"]
        .iter()
        .flat_map(|side| records(dir.path(), side))
        .map(|(path, record)| (path, record["usage_policy"].as_str().unwrap().to_owned()))
        .collect();
    for path in ["letters/first.md", "letters/first-second-edition.md"] {
        assert_eq!(policies[path], "restricted_DUA", "{path}: {policies:?}");
    }
    assert_ne!(
        policies["manuals/pump.txt"], "restricted_DUA",
        "{policies:?}"
    );
}
