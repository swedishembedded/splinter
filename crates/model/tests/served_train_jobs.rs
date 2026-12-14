// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose training runs as a
// job on a shared model service, for its clients. If your team needs
// expertise in reliable training clients then you can procure our services
// by sending an email to info@swedishembedded.com.

//! A training client against a service that holds few jobs and one that never
//! places a run: every ended job is forgotten, and refusals are bounded. A
//! merge whose process died while brain merged is followed on from its job
//! record, never asked for again, and one whose job ended and was forgotten
//! before its caller recorded it is answered from the installed checkpoint,
//! verified by name and digest. A checkpoint exported as a GGUF is fetched
//! from the artifact store verified by digest, and an interrupted export is
//! followed on the same way.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use splinter_core::digest::Digest;
use splinter_model::scripted::endpoint::{ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::{JobScript, JOB_ID};
use splinter_model::served_train::{
    export_served, fine_tune_served, merge_served, ExportSource, GgufExport, Install,
    JOB_RECORD_FILE,
};
use splinter_model::PolicyError;

// The served-training helpers this binary shares with `served_train`; it uses only some of them.
#[allow(dead_code)]
#[path = "support/served.rs"]
mod served;
use served::{endpoints, fine_tune_request, records, rig};

#[test]
fn every_ended_job_is_forgotten_so_a_service_that_holds_few_keeps_placing_runs() {
    // brain holds at most a few jobs per caller, running or ended and not yet
    // forgotten, and refuses a creation past that (HTTP 429). A client that never
    // forgot its ended jobs was refused for good after eight trainings, each a
    // dataset check or three and a run.
    let rig = rig();
    let (train, held_out) = (
        rig.dir.path().join("t.jsonl"),
        rig.dir.path().join("h.jsonl"),
    );
    records(&train, false);
    records(&held_out, false);
    let mut script = JobScript::over(rig.store.clone());
    script.max_held = Some(2);
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    for run in 0..3 {
        let attempt = rig.dir.path().join(format!("a{run}"));
        let trained = fine_tune_served(
            &endpoints(&service, &rig),
            &fine_tune_request(&rig, &attempt, &train, &held_out),
        );
        assert!(trained.is_ok(), "run {run}: {trained:?}");
    }
    assert_eq!(service.jobs().held(), 0, "nothing is left held");
    assert_eq!(
        service.jobs().forgotten(),
        service.jobs().actions().len(),
        "every job created was forgotten once it ended"
    );
}

#[test]
fn a_service_that_never_places_the_run_ends_it_as_an_endpoint_failure() {
    // Refusals are retried after a wait, but not for ever: past a bounded
    // number of rounds the run fails as the endpoint's, naming the refusal.
    let rig = rig();
    let (train, held_out, attempt) = (
        rig.dir.path().join("t.jsonl"),
        rig.dir.path().join("h.jsonl"),
        rig.dir.path().join("a1"),
    );
    records(&train, false);
    records(&held_out, false);
    let mut script = JobScript::over(rig.store.clone());
    script.refuse_first = usize::MAX;
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let error = fine_tune_served(
        &endpoints(&service, &rig),
        &fine_tune_request(&rig, &attempt, &train, &held_out),
    )
    .unwrap_err();
    let PolicyError::Endpoint { reason, .. } = &error else {
        panic!("an endpoint failure, not a training one: {error}");
    };
    assert!(
        reason.contains("429") && reason.contains("every card is busy serving"),
        "{reason}"
    );
    assert!(service.jobs().created().is_empty());
}

#[test]
fn a_fine_tune_delivers_brains_account_of_its_job_beside_the_adapter() {
    let rig = rig();
    let (train, held_out) = (
        rig.dir.path().join("t.jsonl"),
        rig.dir.path().join("h.jsonl"),
    );
    records(&train, false);
    records(&held_out, false);
    let account = serde_json::json!({"devices": ["cuda:0"], "wall_secs": 30.0,
                                     "phases_secs": {"waiting_for_card": 5.0}});
    let mut script = JobScript::over(rig.store.clone());
    script.account = Some(account.clone());
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let attempt = rig.dir.path().join("accounted");
    fine_tune_served(
        &endpoints(&service, &rig),
        &fine_tune_request(&rig, &attempt, &train, &held_out),
    )
    .unwrap();
    let delivered: serde_json::Value = serde_json::from_slice(
        &std::fs::read(attempt.join(splinter_model::served_train::ACCOUNT_FILE)).unwrap(),
    )
    .unwrap();
    assert_eq!(delivered, account);

    // A service that keeps no account delivers none, and the training stands.
    let plain = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let bare = rig.dir.path().join("bare");
    fine_tune_served(
        &endpoints(&plain, &rig),
        &fine_tune_request(&rig, &bare, &train, &held_out),
    )
    .unwrap();
    assert!(!bare
        .join(splinter_model::served_train::ACCOUNT_FILE)
        .exists());
}

/// `POST /v1/jobs` of `body` to the scripted service at `url`, as a merge
/// whose process then died sent it.
fn create_job(url: &str, body: &serde_json::Value) {
    use std::io::{Read, Write};
    let address = url.trim_start_matches("http://").split('/').next().unwrap();
    let mut stream = std::net::TcpStream::connect(address).unwrap();
    let body = body.to_string();
    write!(
        stream,
        "POST /v1/jobs HTTP/1.1\r\nhost: {address}\r\nauthorization: Bearer {SCRIPTED_KEY}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 202"), "{answer}");
}

#[test]
fn a_merge_whose_process_died_while_brain_merged_is_followed_on_and_never_asked_for_again() {
    let rig = rig();
    let models = rig.dir.path().join("models");
    let apart = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&apart, &rig);
    let adapter = rig.dir.path().join("adapter.safetensors");
    std::fs::write(&adapter, b"lora").unwrap();
    // The dead merge had published the adapter, asked for its job and
    // recorded it in its working directory.
    brain.artifact_store().unwrap().publish(&adapter).unwrap();
    create_job(
        &brain.urls()[0],
        &serde_json::json!({"model": "brain/train", "action": "merge",
            "params": {"base": "Qwen/Toy", "adapter_digest": Digest::of(b"lora").hex(),
                       "install_as": "merged-2"}}),
    );
    let work = rig.dir.path().join("merge-2");
    std::fs::create_dir_all(&work).unwrap();
    let record = work.join(JOB_RECORD_FILE);
    std::fs::write(
        &record,
        serde_json::json!({"url": brain.urls()[0], "id": JOB_ID, "frames_before": 0}).to_string(),
    )
    .unwrap();

    let merged = merge_served(
        &brain,
        &rig.model_dir,
        &adapter,
        &Install {
            models_dir: &models,
            name: "merged-2",
        },
        &work,
        None,
    )
    .unwrap();

    assert_eq!(apart.jobs().actions(), vec!["merge"], "no second merge job");
    assert_eq!(merged.dir, models.join("local/merged-2"));
    assert!(merged.weights.is_file());
    assert!(!record.exists(), "the followed job's record is removed");
}

#[test]
fn a_merge_whose_job_ended_before_it_was_recorded_adopts_the_installed_checkpoint() {
    // The merge's job finished and brain forgot it, and the process died
    // before its caller wrote down what it made: carried on, the merge is
    // answered from the checkpoint installed under its name, its weights
    // checked against the digest brain reported, never merged again.
    let rig = rig();
    let models = rig.dir.path().join("models");
    let mut script = JobScript::over(rig.store.clone());
    script.models = Some(models.clone());
    let service = ScriptedEndpoint::start(vec![]).with_training(script);
    let brain = endpoints(&service, &rig);
    let adapter = rig.dir.path().join("adapter.safetensors");
    std::fs::write(&adapter, b"lora").unwrap();
    let work = rig.dir.path().join("merge-3");
    let install = Install {
        models_dir: &models,
        name: "merged-3",
    };
    let first = merge_served(&brain, &rig.model_dir, &adapter, &install, &work, None).unwrap();
    let again = merge_served(&brain, &rig.model_dir, &adapter, &install, &work, None).unwrap();
    assert_eq!(
        service.jobs().actions(),
        vec!["merge"],
        "no second merge job"
    );
    assert_eq!(
        (again.dir, again.weights_digest),
        (first.dir, first.weights_digest.clone())
    );

    // Installed weights that no longer hash to brain's digest are refused.
    std::fs::write(&first.weights, b"changed").unwrap();
    let error = merge_served(&brain, &rig.model_dir, &adapter, &install, &work, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains(&first.weights_digest), "{error}");
    assert_eq!(service.jobs().actions(), vec!["merge"]);
}

#[test]
fn a_checkpoint_exports_as_a_gguf_fetched_by_digest_and_an_interrupted_export_is_adopted() {
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    let work = rig.dir.path().join("export-1");
    let out = rig.dir.path().join("model-Q4_K.gguf");
    let mut request = GgufExport::of(ExportSource::Model("local/merged-1".into()));
    request.tier = Some("Q4_K".into());
    request.name = Some("toy-merged".into());

    let exported = export_served(&brain, &request, &work, &out, None).unwrap();

    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(Digest::of(&bytes), exported.artifact_digest);
    assert_eq!(exported.bytes, bytes.len() as u64);
    assert_eq!(
        (exported.tier.as_str(), exported.format.as_str()),
        ("Q4_K", "gguf")
    );
    let asked = service.jobs().created();
    assert_eq!(
        (
            asked[0]["base"].as_str(),
            asked[0]["tier"].as_str(),
            asked[0]["name"].as_str()
        ),
        (Some("local/merged-1"), Some("Q4_K"), Some("toy-merged"))
    );
    assert!(
        asked[0].get("checkpoint_digest").is_none(),
        "exactly one source"
    );
    assert_eq!(
        exported.source,
        ExportSource::Model("local/merged-1".into())
    );

    // Asked again in the same directory: answered from what brain made, the file verified.
    std::fs::remove_file(&out).unwrap();
    let again = export_served(&brain, &request, &work, &out, None).unwrap();
    assert_eq!(again.artifact_digest, exported.artifact_digest);
    assert_eq!(
        service.jobs().actions(),
        vec!["export"],
        "no second export job"
    );

    // An export whose process died while brain exported is followed on.
    let apart = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&apart, &rig);
    // brain exports a checkpoint its artifact store holds.
    let digest = brain
        .artifact_store()
        .unwrap()
        .publish_bytes(b"checkpoint manifest")
        .unwrap();
    create_job(
        &brain.urls()[0],
        &serde_json::json!({"model": "brain/train", "action": "export",
            "params": {"checkpoint_digest": digest.hex()}}),
    );
    let work = rig.dir.path().join("export-2");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(
        work.join(JOB_RECORD_FILE),
        serde_json::json!({"url": brain.urls()[0], "id": JOB_ID, "frames_before": 0}).to_string(),
    )
    .unwrap();
    let out = rig.dir.path().join("model-Q8_0.gguf");
    let followed = export_served(
        &brain,
        &GgufExport::of(ExportSource::Checkpoint(digest)),
        &work,
        &out,
        None,
    )
    .unwrap();
    assert_eq!(
        apart.jobs().actions(),
        vec!["export"],
        "no second export job"
    );
    assert!(out.is_file() && followed.tier == "Q8_0");
}
