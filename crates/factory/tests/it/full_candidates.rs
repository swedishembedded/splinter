// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns whose fine-tunes train
// every weight and still pass the one evaluation and release gate adapters
// pass, for its clients. If your team needs expertise in full-parameter
// training pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A full candidate (`method: full`) goes the way an adapter goes: its
//! training stage commits every file of the checkpoint the trainer installed
//! with its digest and the name the trainer serves it under; evaluation
//! serves it by that name, on no adapter; promotion keeps the checkpoint with
//! the champion, every file verified when the champion is named, and the
//! promoted release reads as a full model.

use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::product::{CandidateKind, ModelCandidate};
use splinter_factory::champion;
use splinter_factory::promoted::promoted;

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::promotion::{recipe, repo};

/// The promotion spec's recipe with its candidate trained with every weight.
fn full_recipe() -> String {
    recipe(&["target"], "{ promote: true, requires: [target] }")
        .replace("lora-r8", "full-8")
        .replace(
            "method: lora, params: { rank: 8 }",
            "method: full, params: { steps: 2 }",
        )
}

fn read(path: &std::path::Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_full_candidate_is_served_by_name_evaluated_and_promoted_with_its_checkpoint() {
    let repo = repo();
    let recipe = full_recipe();
    assert!(recipe.contains("method: full"), "{recipe}");
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    let trainer = FakeTrainer::default();
    let runs = tempfile::tempdir().unwrap();
    let dir = runs.path().join("run");
    run(&resolved(&repo, &recipe), &dir, &backend, &trainer).unwrap();

    let candidate: ModelCandidate =
        serde_json::from_value(read(&dir.join("full-8/candidate.json"))).unwrap();
    assert_eq!(candidate.kind, CandidateKind::Full);
    let installed = candidate.installed_as.clone().unwrap();
    assert!(
        installed.starts_with("local/candidate-full-8-"),
        "{installed}"
    );
    assert_eq!(candidate.served_as.as_deref(), Some(installed.as_str()));
    assert!(candidate.adapter_artifact().is_none());
    assert_eq!(
        candidate.base_manifest_digest,
        Some(Digest::of(b"the base's manifest"))
    );
    assert_eq!(
        candidate.installed_manifest_digest,
        Some(Digest::of(b"the installed manifest"))
    );
    let files: Vec<&str> = candidate
        .checkpoint_artifacts()
        .iter()
        .map(|a| a.path.as_str())
        .collect();
    assert_eq!(
        files,
        ["checkpoint/config.json", "checkpoint/model.safetensors"]
    );
    for file in &candidate.artifacts {
        assert!(
            dir.join("full-8").join(&file.path).is_file(),
            "{}",
            file.path
        );
    }
    // Evaluation served the installed model by its name, on no adapter.
    let models: Vec<String> = backend
        .executed()
        .into_iter()
        .filter_map(|s| s.model.map(|m| m.model))
        .collect();
    assert!(models.contains(&installed), "{models:?}");

    let release = read(&dir.join("release/release.json"));
    assert_eq!(release["promoted"], "full-8", "{release:#}");
    let kept = &release["champion"];
    assert_eq!(kept["base"], format!("brain:{installed}"), "{kept:#}");
    assert!(kept["adapter"].is_null(), "{kept:#}");
    assert_eq!(kept["checkpoint"]["files"].as_array().unwrap().len(), 2);

    // The champion is named as an adapter's is, its checkpoint verified.
    let registry = splinter_factory::builtins::registry();
    let reference = "champion:run".parse().unwrap();
    let named = champion::load(runs.path(), &reference, &registry).unwrap();
    assert!(named.adapter.is_none());
    let checkpoint = named.checkpoint.clone().unwrap();
    assert!(checkpoint.join("model.safetensors").is_file());
    let read_back = promoted(runs.path(), "run", &registry).unwrap();
    assert_eq!(read_back.checkpoint(), Some(checkpoint.as_path()));
    assert_eq!(read_back.candidate.kind, CandidateKind::Full);
    assert!(read_back.base_digest.is_none(), "unreported is absent");

    std::fs::write(checkpoint.join("model.safetensors"), b"changed").unwrap();
    let refused = champion::load(runs.path(), &reference, &registry).unwrap_err();
    assert!(refused.contains("does not match"), "{refused}");
}

#[test]
fn a_checkpoint_brain_does_not_serve_is_no_candidate_and_the_run_says_why() {
    let repo = repo();
    let recipe = full_recipe();
    let backend = FakeBackend::with(Outcome::Fail);
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    let refusal = "brain serves no model local/candidate-full-8: start it with --checkpoint";
    let trainer = FakeTrainer {
        refuses_installed: Some(refusal.into()),
        ..FakeTrainer::default()
    };
    let runs = tempfile::tempdir().unwrap();
    let dir = runs.path().join("run");

    let failed = run(&resolved(&repo, &recipe), &dir, &backend, &trainer).unwrap_err();

    let text = failed.to_string();
    assert!(
        text.contains("installed local/candidate-full-8") && text.contains("did not serve it"),
        "{text}"
    );
    assert!(text.contains(refusal), "brain's own words: {text}");
    assert!(!dir.join("full-8/candidate.json").exists(), "{text}");
}
