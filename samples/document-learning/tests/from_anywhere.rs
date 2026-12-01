// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in teaching models what your documents say and
// proving that they learned it, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec: the sample binary finds its own corpus and facts, whatever the
//! directory it is started in, and writes only where it is told to.

#![allow(clippy::unwrap_used)]

use std::process::Command;

#[test]
fn the_smoke_run_finds_its_corpus_from_any_directory_and_writes_only_where_told() {
    let elsewhere = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let run = out.path().join("run");
    let output = Command::new(env!("CARGO_BIN_EXE_document-learning"))
        // seed: the partition of the corpus is the draw's; the scripted
        // services are written for the twelve documents, whatever it is.
        .args(["smoke", "--seed", "7", "--out"])
        .arg(&run)
        .current_dir(elsewhere.path())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(run.join("datasets.sft/train.jsonl").is_file());
    assert_eq!(
        std::fs::read_dir(elsewhere.path()).unwrap().count(),
        0,
        "the working directory was written to"
    );
}
