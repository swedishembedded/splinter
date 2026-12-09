// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining of open-weight chat
// models on an organisation's own documents, for its clients. If your team
// needs expertise in teaching a model a body of text without a chat template
// getting in the way, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a dataset of raw-text records (`{"text"}`, continued pretraining)
//! goes to brain as it is. The service reads it as its own kind (`text`: no
//! chat template to render, no turn to pack), counts each record in its
//! tokens, and trains it by the supervised job with the dataset unchanged; a
//! dataset never mixes texts with conversations; and a brain whose
//! `check_dataset` does not take that kind is named as one that does not
//! read raw text, by its capability listing, not by what its refusal says.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use splinter_core::digest::Digest;
use splinter_model::scripted::endpoint::ScriptedEndpoint;
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::{check_dataset, fine_tune_served, CheckSpec};

#[allow(dead_code)]
#[path = "support/served.rs"]
mod served;
use served::{data_of, endpoints, fine_tune_request, records, rig};

fn texts(path: &Path) {
    let lines: Vec<String> = ["cab cab", "fed fed fed", "ace"]
        .iter()
        .map(|t| serde_json::json!({"text": t, "metadata": {"view": "cpt"}}).to_string())
        .collect();
    std::fs::write(path, lines.join("\n")).unwrap();
}

#[test]
fn a_text_dataset_is_checked_as_text_and_trained_unchanged() {
    let rig = rig();
    let (train, held_out, attempt) = (
        rig.dir.path().join("train.jsonl"),
        rig.dir.path().join("held.jsonl"),
        rig.dir.path().join("attempt-1"),
    );
    texts(&train);
    texts(&held_out);
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);

    let report = check_dataset(&brain, &train, &CheckSpec::chat("Qwen/Toy", false, false)).unwrap();
    let checked = &service.jobs().checks()[0];
    assert_eq!(checked["kind"], "text", "the file's first record says it");
    assert!(
        checked.get("thinking").is_none() && checked.get("pack_answers").is_none(),
        "no chat template to render and no turn to pack: {checked}"
    );
    // Each text and its separator, every token supervised.
    assert_eq!(
        (report.records, report.valid_records, report.invalid_total),
        (3, 3, 0)
    );
    assert_eq!(report.tokens_at(1), Some("cab cab".len() + 1));
    assert_eq!(report.supervised_tokens.total, report.tokens.total);

    fine_tune_served(
        &brain,
        &fine_tune_request(&rig, &attempt, &train, &held_out),
    )
    .unwrap();
    let created = service.jobs().created();
    assert_eq!(created[0]["objective"], "sft");
    assert_eq!(
        data_of(&created[0])["train"]["digest"],
        Digest::of(&std::fs::read(&train).unwrap()).hex(),
        "the dataset is trained as it was written"
    );
    assert!(
        service.jobs().checks().iter().all(|c| c["kind"] == "text"),
        "every check of the run reads text: {:?}",
        service.jobs().checks()
    );
}

#[test]
fn a_dataset_of_texts_and_conversations_is_refused_by_line() {
    let rig = rig();
    let (path, chat) = (
        rig.dir.path().join("mixed.jsonl"),
        rig.dir.path().join("c.jsonl"),
    );
    texts(&path);
    records(&chat, false);
    let mut mixed = std::fs::read_to_string(&path).unwrap();
    mixed.push('\n');
    mixed.push_str(
        std::fs::read_to_string(&chat)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    );
    std::fs::write(&path, mixed).unwrap();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));

    let report = check_dataset(
        &endpoints(&service, &rig),
        &path,
        &CheckSpec::chat("Qwen/Toy", false, false),
    )
    .unwrap();
    assert_eq!((report.valid_records, report.invalid_total), (3, 1));
    let refused = report.refuse_invalid(&path).unwrap_err().to_string();
    assert!(refused.contains("line 4"), "{refused}");
}

#[test]
fn a_brain_that_takes_no_text_kind_is_named_as_one_that_reads_no_raw_text() {
    let rig = rig();
    let path = rig.dir.path().join("texts.jsonl");
    texts(&path);
    let script = JobScript {
        reads_text: false,
        ..JobScript::over(rig.store.clone())
    };
    let service = ScriptedEndpoint::start(vec![])
        .with_training(script)
        .with_capabilities(serde_json::json!([{
            "model": "brain/train", "action": "check_dataset",
            "params": [{"name": "kind", "values": ["chat", "preference", "feedback", "timeline"]}]
        }]));

    let error = check_dataset(
        &endpoints(&service, &rig),
        &path,
        &CheckSpec::chat("Qwen/Toy", false, false),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("does not read raw-text records"), "{error}");
    assert!(
        !error.contains("cpt="),
        "no recipe parameter named here: {error}"
    );
}
