// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training requests checked by the service
// that will run them, and training records shown as that service renders
// them, for its clients. If your team needs expertise in validating
// fine-tuning data and settings before a card is claimed, you can procure
// our services by sending an email to info@swedishembedded.com.

//! What brain checks of a run before it is queued and how it renders a
//! record, against a stand-in brain that speaks the contract: a fine-tune
//! asked with `validate_only` publishes its datasets, asks the same request a
//! run asks and trains nothing, answering brain's plan (footprint, cards,
//! each dataset's counts) or its refusal naming the line; `check_dataset`
//! with `render` returns each record's rendered text and per-token mask a
//! page at a time, an oversized record alone with what it would take.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use splinter_model::scripted::endpoint::ScriptedEndpoint;
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::{check_dataset, validate_fine_tune, CheckSpec};

// The served-training helpers this binary shares with `served_train`; it uses only some of them.
#[allow(dead_code)]
#[path = "support/served.rs"]
mod served;
use served::{data_of, endpoints, fine_tune_request, records, rig};

#[test]
fn a_fine_tune_is_checked_by_brain_as_the_run_would_be_without_queuing_it() {
    let rig = rig();
    let (train, held_out, attempt) = (
        rig.dir.path().join("t.jsonl"),
        rig.dir.path().join("h.jsonl"),
        rig.dir.path().join("a"),
    );
    records(&train, false);
    records(&held_out, false);
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    let mut request = fine_tune_request(&rig, &attempt, &train, &held_out);
    request.checkpoint_every = Some(10);
    request.resume_key = Some("lora-r4-abc");

    let checked = validate_fine_tune(&brain, &request).unwrap();

    assert_eq!(checked.objective, "sft");
    assert_eq!(checked.base, "Qwen/Toy");
    assert_eq!(checked.rank, Some(4));
    assert!(checked.device_bytes.is_some() && checked.footprint.is_some());
    let counted = &checked.datasets["train"];
    assert_eq!((counted.records, counted.examples), (3, 3), "{checked:?}");
    assert!(checked.datasets.contains_key("held_out"), "{checked:?}");
    assert_eq!(service.jobs().trained(), 0, "a check trains nothing");
    let asked = service.jobs().created();
    let asked = asked.last().unwrap();
    assert_eq!(asked["validate_only"], true, "{asked}");
    assert_eq!(
        asked["checkpoint_every"], 10,
        "the run's own settings: {asked}"
    );
    assert_eq!(
        asked["resume_key"], "lora-r4-abc",
        "the run's own request: {asked}"
    );
    // The datasets went to the artifact store first, named by digest, as a run's do.
    let data = data_of(asked);
    let digest = data["train"]["digest"].as_str().unwrap();
    assert!(rig.store.join(digest).is_file(), "{data}");
}

#[test]
fn a_record_brain_would_refuse_is_named_by_dataset_and_line_before_any_run() {
    let rig = rig();
    let (train, held_out, attempt) = (
        rig.dir.path().join("t.jsonl"),
        rig.dir.path().join("h.jsonl"),
        rig.dir.path().join("a"),
    );
    records(&train, false);
    records(&held_out, false);
    let mut script = JobScript::over(rig.store.clone());
    script.validate_refusal = Some("train: data.train: line 2: the chat template".into());
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let error = validate_fine_tune(
        &endpoints(&service, &rig),
        &fine_tune_request(&rig, &attempt, &train, &held_out),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("data.train: line 2") && error.contains("chat template"),
        "{error}"
    );
    assert_eq!(service.jobs().trained(), 0);
}

#[test]
fn a_rendered_check_returns_each_records_text_and_mask_a_page_at_a_time() {
    let rig = rig();
    let dataset = rig.dir.path().join("d.jsonl");
    records(&dataset, false);
    let mut script = JobScript::over(rig.store.clone());
    // A page carries at most this many bytes of renderings: two of these records.
    script.render_bytes_at_most = Some(150);
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let mut spec = CheckSpec::chat("Qwen/Toy", false, true);
    spec.render = true;

    let report = check_dataset(&endpoints(&service, &rig), &dataset, &spec).unwrap();

    assert!(
        service.jobs().checks().len() > 1,
        "the renderings came in pages"
    );
    assert_eq!(
        report.rendered.iter().map(|r| r.line).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    for (rendered, counted) in report.rendered.iter().zip(&report.per_record) {
        let example = &rendered.examples[0];
        let mask = example.loss_mask();
        let trained = mask.iter().filter(|t| **t).count();
        assert_eq!(
            (mask.len() - trained, trained),
            (counted.prompt, counted.trained),
            "the segments expand to the counts the page lists"
        );
        assert!(example
            .segments
            .iter()
            .any(|s| s.trained && s.text.contains("answer")));
        assert!(example.segments.iter().any(|s| !s.trained));
    }
}

#[test]
fn a_record_too_large_to_render_comes_alone_with_what_it_would_take() {
    let rig = rig();
    let dataset = rig.dir.path().join("d.jsonl");
    records(&dataset, false);
    let mut script = JobScript::over(rig.store.clone());
    script.render_bytes_at_most = Some(10);
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let mut spec = CheckSpec::chat("Qwen/Toy", false, true);
    spec.render = true;
    let report = check_dataset(&endpoints(&service, &rig), &dataset, &spec).unwrap();
    assert_eq!(report.rendered.len(), 3);
    assert!(report
        .rendered
        .iter()
        .all(|r| r.examples.is_empty() && r.omitted_bytes.is_some_and(|b| b > 10)));
}
