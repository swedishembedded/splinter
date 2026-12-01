// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in teaching models what your documents say and
// proving that they learned it, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec: the smoke run makes every dataset and export of the corpus and
//! claims nothing about learning; a learn run without what it needs runs
//! nothing and says so.

use std::path::PathBuf;

use crate::workflow::Outcome;
use crate::{learn, smoke, LearnArgs, SmokeArgs};

fn sample(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(file)
}

#[test]
fn the_smoke_run_makes_every_dataset_and_export_and_measures_nothing() {
    let out = tempfile::tempdir().unwrap();
    let run = out.path().join("run");
    let outcome = smoke(&SmokeArgs {
        corpus: Some(sample("corpus")),
        facts: Some(sample("facts.json")),
        out: Some(run),
        // seed: the partition of the corpus is the draw's; the scripted
        // services are written for the twelve documents, whatever it is.
        seed: Some(7),
    })
    .unwrap();
    let Outcome::Completed(summary) = outcome else {
        panic!("the smoke run did not complete: {outcome:?}");
    };
    for dataset in ["sft", "cpt", "preference", "policy"] {
        assert!(
            summary.datasets.get(dataset).copied().unwrap_or(0) > 0,
            "no {dataset} dataset: {summary:?}"
        );
    }
    assert!(!summary.exports.is_empty(), "{summary:?}");
    assert!(
        summary.comparisons.is_empty() && summary.promoted.is_none(),
        "a run that trains nothing claims no learning: {summary:?}"
    );
}

#[test]
fn a_learn_run_without_its_models_or_its_trainer_runs_nothing() {
    let out = tempfile::tempdir().unwrap();
    let run = out.path().join("run");
    let args = |models: bool, brain: bool| LearnArgs {
        corpus: None,
        student: models.then(|| "brain:org/student".to_owned()),
        teacher: models.then(|| "hosted:org/teacher".to_owned()),
        judge: models.then(|| "hosted:org/judge".to_owned()),
        out: run.clone(),
        seed: None,
        params: Vec::new(),
        brain_endpoint: if brain {
            vec!["http://127.0.0.1:1/v1".to_owned()]
        } else {
            Vec::new()
        },
        brain_key_file: None,
        brain_artifact_store: None,
        brain_adapter_dir: None,
        attempt_concurrency: None,
    };
    for (models, brain, named) in [
        (false, true, "--student"),
        (true, false, "--brain-endpoint"),
    ] {
        let outcome = learn(&args(models, brain)).unwrap();
        let Outcome::Missing(why) = outcome else {
            panic!("expected a missing prerequisite: {outcome:?}");
        };
        assert!(why.contains(named), "{why}");
    }
    assert!(!run.exists(), "nothing was run");
}
