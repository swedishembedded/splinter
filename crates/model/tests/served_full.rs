// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that train every weight of
// a model as a resumable job of a shared service and serve the result by
// name, for its clients. If your team needs expertise in full-parameter
// fine-tuning through a serving engine's API, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A full fine-tune as brain's `full_train` takes it, against a stand-in brain
//! that speaks the contract: checked with `validate_only` as the run would be
//! sent (resume key, interval and install name included), nothing trained or
//! installed, each dataset counted as brain's trainer reads it; run under a
//! resume key and asked again, answered from its record without training
//! twice; the installed checkpoint served by name; and a checkpoint published
//! as a manifest a later job names by digest.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use splinter_model::consolidate::FullTune;
use splinter_model::scripted::endpoint::ScriptedEndpoint;
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::{
    export_served, full_fine_tune_served, publish_checkpoint, validate_full_fine_tune,
    ExportSource, GgufExport, Install,
};
use splinter_model::LocalWeights;

// The served-training helpers this binary shares with `served_train`; it uses only some of them.
#[allow(dead_code)]
#[path = "support/served.rs"]
mod served;
use served::{data_of, endpoints, records, rig};

fn full<'a>(model_dir: &'a Path, train: &'a Path, attempt: &'a Path) -> FullTune<'a> {
    FullTune {
        model_dir,
        train,
        replay: &[],
        replay_share: None,
        weighted_replay: &[],
        grad_accum: 2,
        attempt_dir: attempt,
        steps: 3,
        learning_rate: Some(1e-5),
        weight_decay: 0.0,
        train_precision: None,
        // seed: the job's request carries it.
        seed: 9,
        thinking: false,
        cancel: None,
        on_step: None,
        max_block: None,
        resume_key: Some("full-abc"),
        checkpoint_every: Some(5),
    }
}

#[test]
fn a_full_fine_tune_is_checked_by_brain_as_its_run_would_be_sent_and_nothing_trains() {
    let rig = rig();
    let (train, attempt) = (rig.dir.path().join("t.jsonl"), rig.dir.path().join("a"));
    records(&train, false);
    let models = rig.dir.path().join("models");
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        models: Some(models.clone()),
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let install = Install {
        models_dir: &models,
        name: "full-abc",
    };

    let checked =
        validate_full_fine_tune(&brain, &full(&rig.model_dir, &train, &attempt), &install).unwrap();

    assert_eq!(
        (checked.objective.as_str(), checked.base.as_str()),
        ("full_sft", "Qwen/Toy")
    );
    assert_eq!(checked.sharding.as_deref(), Some("replicated"));
    assert!(checked.device_bytes.is_some() && checked.footprint.is_some());
    assert_eq!(checked.datasets["train"].records, 3, "{checked:?}");
    assert_eq!(service.jobs().trained(), 0, "a check trains nothing");
    assert!(!install.dir().exists(), "a check installs nothing");
    let asked = service.jobs().created().last().cloned().unwrap();
    assert_eq!(service.jobs().actions().last().unwrap(), "full_train");
    assert_eq!(
        (
            asked["validate_only"].as_bool(),
            asked["resume_key"].as_str(),
            asked["checkpoint_every"].as_u64(),
            asked["install_as"].as_str()
        ),
        (Some(true), Some("full-abc"), Some(5), Some("full-abc")),
        "the run's own request: {asked}"
    );
    assert!(rig
        .store
        .join(data_of(&asked)["train"]["digest"].as_str().unwrap())
        .is_file());
}

#[test]
fn a_full_fine_tune_under_a_resume_key_is_answered_from_its_record_and_served_by_name() {
    let rig = rig();
    let (train, attempt) = (rig.dir.path().join("t.jsonl"), rig.dir.path().join("a"));
    records(&train, false);
    let models = rig.dir.path().join("models");
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        models: Some(models.clone()),
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let install = Install {
        models_dir: &models,
        name: "full-abc",
    };
    let request = full(&rig.model_dir, &train, &attempt);

    let first = full_fine_tune_served(&brain, &request, &install).unwrap();
    let again = full_fine_tune_served(&brain, &request, &install).unwrap();

    assert_eq!(service.jobs().trained(), 1, "asked again, nothing trains");
    assert_eq!(first, again);
    assert_eq!(first.dir, install.dir());
    // brain serves what it installed by its model-store name.
    let served = brain
        .locate(&LocalWeights {
            base: install.dir(),
            adapter: None,
            context_tokens: None,
        })
        .unwrap();
    assert_eq!(served, ["local/full-abc"]);
}

#[test]
fn a_full_fine_tune_reports_whether_brain_serves_it_and_the_manifests_of_base_and_checkpoint() {
    let rig = rig();
    let (train, attempt) = (rig.dir.path().join("t.jsonl"), rig.dir.path().join("a"));
    records(&train, false);
    let models = rig.dir.path().join("models");
    let install = Install {
        models_dir: &models,
        name: "full-abc",
    };
    let request = full(&rig.model_dir, &train, &attempt);
    let run = |script: JobScript| {
        let service = ScriptedEndpoint::start(vec![]).with_training(script);
        let brain = endpoints(&service, &rig);
        let checkpoint = full_fine_tune_served(&brain, &request, &install).unwrap();
        let listed = brain
            .locate(&LocalWeights {
                base: install.dir(),
                adapter: None,
                context_tokens: None,
            })
            .is_ok();
        let _ = std::fs::remove_dir_all(&models);
        let _ = std::fs::remove_dir_all(&attempt);
        (checkpoint, listed)
    };
    let script = |serves_installed, reports_install| JobScript {
        models: Some(models.clone()),
        serves_installed,
        reports_install,
        ..JobScript::over(rig.store.clone())
    };

    let (served, listed) = run(script(true, true));
    assert_eq!(served.served, Some(true));
    assert!(listed, "brain lists what it says it serves");
    let (base, installed) = (
        served.base_manifest_digest.clone().unwrap(),
        served.installed_manifest_digest.clone().unwrap(),
    );
    assert_ne!(base, installed, "training changed the weights");

    let (refused, listed) = run(script(false, true));
    assert_eq!(refused.served, Some(false));
    assert!(!listed, "brain says it does not serve it, and does not");
    assert_eq!(refused.installed_manifest_digest, Some(installed));

    let (silent, _) = run(script(true, false));
    assert_eq!(
        (
            silent.served,
            silent.base_manifest_digest,
            silent.installed_manifest_digest
        ),
        (None, None, None),
        "a brain that reports none leaves them absent"
    );
}

#[test]
fn a_checkpoint_published_as_a_manifest_is_exported_by_its_digest() {
    let rig = rig();
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript::over(rig.store.clone()));
    let brain = endpoints(&service, &rig);
    let dir = rig.dir.path().join("checkpoint");
    std::fs::create_dir_all(dir.join("nested")).unwrap();
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    std::fs::write(dir.join("model.safetensors"), b"weights").unwrap();
    std::fs::write(dir.join("nested/extra.json"), b"[]").unwrap();

    let digest = publish_checkpoint(&brain, &dir).unwrap();
    assert_eq!(
        publish_checkpoint(&brain, &dir).unwrap(),
        digest,
        "by content"
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(rig.store.join(digest.hex())).unwrap()).unwrap();
    let names: Vec<&str> = manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["config.json", "model.safetensors", "nested/extra.json"]
    );

    let mut export = GgufExport::of(ExportSource::Checkpoint(digest.clone()));
    export.tier = Some("Q8_0".into());
    let out = rig.dir.path().join("model-Q8_0.gguf");
    let gguf = export_served(&brain, &export, &rig.dir.path().join("job"), &out, None).unwrap();
    assert!(out.is_file());
    assert_eq!(gguf.tier, "Q8_0");
    let asked = service.jobs().created().last().cloned().unwrap();
    assert_eq!(asked["checkpoint_digest"], digest.hex());
}
