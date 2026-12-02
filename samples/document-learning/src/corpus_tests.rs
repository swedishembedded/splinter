// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the corpus generator writes the same invented documents and facts
//! for the same seed, byte for byte, and every fact is stated by the passage
//! it quotes and decided by a short exact answer.

use std::collections::BTreeSet;
use std::path::Path;

use crate::corpus::{generate, write, Document, CORPUS_DIR, DEFAULT_DOCUMENTS, FACTS_FILE};
use crate::scripted::read_facts;

/// Every file under `dir` with its bytes, in path order.
fn tree(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let name = path
                    .strip_prefix(dir)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                files.push((name, std::fs::read(&path).unwrap()));
            }
        }
    }
    files.sort();
    files
}

fn written(documents: usize, seed: u64) -> tempfile::TempDir {
    let out = tempfile::tempdir().unwrap();
    write(&generate(documents, seed).unwrap(), out.path()).unwrap();
    out
}

fn words(document: &Document) -> usize {
    document.text.split_whitespace().count()
}

#[test]
fn the_same_seed_writes_byte_identical_files_and_another_seed_other_ones() {
    // seed: the claim under test is that a seed fixes the output.
    let (a, b, other) = (written(30, 5), written(30, 5), written(30, 6));
    assert_eq!(tree(a.path()), tree(b.path()));
    assert_ne!(tree(a.path()), tree(other.path()));
    assert_eq!(tree(a.path()).len(), 31, "thirty documents and facts.json");
}

#[test]
fn the_documents_directory_holds_only_documents_and_the_answer_key_lies_beside_it() {
    // seed: any seed would do; one is needed to draw the corpus at all.
    let out = written(20, 3);
    // What `--input documents=DIR` hands the workflow is read by the one
    // reader: every file there must be a document, and none the answer key.
    let read = splinter_sdk::knowledge::corpus::read(&out.path().join(CORPUS_DIR), "text").unwrap();
    assert_eq!(read.documents.len(), 20);
    assert!(read.skipped.is_empty(), "{:?}", read.skipped);
    assert!(read
        .documents
        .iter()
        .all(|document| !document.text.contains("\"reference\"")));
    assert!(out.path().join(FACTS_FILE).is_file());
}

#[test]
fn a_document_is_short_has_sections_and_four_to_eight_facts() {
    // seed: any seed would do; one is needed to draw the corpus at all.
    let documents = generate(DEFAULT_DOCUMENTS, 3).unwrap();
    assert_eq!(documents.len(), DEFAULT_DOCUMENTS);
    for document in &documents {
        assert!((80..=200).contains(&words(document)), "{}", document.text);
        assert!(
            document.text.matches("\n## ").count() >= 2,
            "{}",
            document.text
        );
        assert!((4..=8).contains(&document.facts.len()), "{}", document.text);
    }
}

#[test]
fn every_fact_is_quoted_from_its_document_and_its_answer_is_short_and_exact() {
    // seed: any seed would do; one is needed to draw the corpus at all.
    let out = written(DEFAULT_DOCUMENTS, 3);
    let facts = read_facts(&out.path().join(FACTS_FILE)).unwrap();
    let mut questions = BTreeSet::new();
    for fact in &facts {
        let text =
            std::fs::read_to_string(out.path().join(CORPUS_DIR).join(&fact.document)).unwrap();
        assert!(text.contains(&fact.quote), "{fact:?}");
        assert!(fact.quote.contains(&fact.reference), "{fact:?}");
        assert!(fact.reference.split_whitespace().count() <= 3, "{fact:?}");
        assert!(questions.insert(fact.question.clone()), "{fact:?}");
    }
    assert!(facts.len() >= DEFAULT_DOCUMENTS * 4);
}

#[test]
fn some_documents_share_an_invented_person_or_place() {
    // seed: any seed would do; one is needed to draw the corpus at all.
    let documents = generate(DEFAULT_DOCUMENTS, 3).unwrap();
    let mut documents_of = std::collections::BTreeMap::<String, usize>::new();
    for document in &documents {
        for fact in &document.facts {
            if fact.question.starts_with("Who ") || fact.question.contains("which town") {
                *documents_of.entry(fact.reference.clone()).or_default() += 1;
            }
        }
    }
    assert!(documents_of.values().any(|&n| n >= 2), "{documents_of:?}");
}

#[test]
fn a_corpus_is_not_written_over_another() {
    let out = written(3, 1);
    assert!(write(&generate(3, 1).unwrap(), out.path()).is_err());
}

/// The unit of an answer such as "4200 visitors": its words after the number.
fn unit(reference: &str) -> Option<&str> {
    let (number, unit) = reference.split_once(' ')?;
    number.parse::<u64>().ok()?;
    Some(unit)
}

#[test]
fn every_document_states_two_quantities_of_one_unit_that_combine_into_a_number_it_never_states() {
    // seed: any seed would do; one is needed to draw the corpus at all.
    for document in generate(DEFAULT_DOCUMENTS, 3).unwrap() {
        let quantities: Vec<(&str, u64)> = document
            .facts
            .iter()
            .filter_map(|fact| {
                let unit = unit(&fact.reference)?;
                Some((unit, fact.reference.split(' ').next()?.parse().ok()?))
            })
            .collect();
        let combined = quantities.iter().any(|(unit, a)| {
            quantities.iter().any(|(other, b)| {
                other == unit && a != b && !quantities.iter().any(|(_, stated)| *stated == a + b)
            })
        });
        assert!(combined, "{}", document.text);
    }
}
