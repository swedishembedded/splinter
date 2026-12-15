// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `model.fit` trains a model through its own served trainer: the stage's
//! params reach the model's action as a job, `{out}` names the product being
//! written, and the product records the job; a run without a training engine,
//! and a model the servers do not serve, fail by name.

use std::time::Duration;

use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use splinter_factory::training::BrainTrainer;
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::scripted::endpoint::{ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::ArtifactStore;

use crate::fakes::{FakeBackend, Outcome as Trial};
use crate::repo::{connections, Repo};

fn recipe(model: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: fit
inputs:
  lines: {{ kind: files, path: lines }}
stages:
  - id: rec
    uses: model.fit
    inputs: {{ data: [$inputs.lines] }}
    with: {{ model: {model}, action: train, with: {{ steps: 3 }},
            artifacts: {{ dataset_digest: \"{{data}}\" }} }}
outputs: {{ model: $stages.rec.model }}
"
    )
}

fn trainer(dir: &std::path::Path) -> (ScriptedEndpoint, BrainTrainer) {
    let store = dir.join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let mut script = JobScript::over(store.clone());
    script.other_trainers = vec![("brain/textrec".into(), "train".into())];
    let service = ScriptedEndpoint::start(vec![])
        .with_capabilities(serde_json::json!([
            {"model": "brain/textrec", "action": "train", "params": [{"name": "dataset_digest"}, {"name": "steps"}, {"name": "seed"}]}
        ]))
        .with_training(script);
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_refused_wait(Duration::from_millis(10));
    let trainer = BrainTrainer::new(endpoints, dir.join("models"));
    (service, trainer)
}

fn run(recipe: &str, dir: &std::path::Path, trainer: Option<&BrainTrainer>) -> Result<(), String> {
    let repo = Repo::new();
    repo.write("lines/lines.vshard", "VSHARD01 a packed dataset");
    let resolved = resolve(&repo.root, recipe, connections()).map_err(|e| e.to_string())?;
    let backend = FakeBackend::with(Trial::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: trainer.map(|t| t as &dyn splinter_factory::training::Trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(&resolved, dir, services, "test").map_err(|e| e.to_string())?;
    let ran = factory.run().map(|_| ()).map_err(|e| e.to_string());
    drop(factory);
    ran
}

#[test]
fn a_model_with_its_own_trainer_is_fit_as_a_stage_and_its_job_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let (service, trainer) = trainer(dir.path());
    let run_dir = dir.path().join("run");
    run(&recipe("brain/textrec"), &run_dir, Some(&trainer)).unwrap();
    let created = service.jobs().created();
    assert_eq!(created.len(), 1, "one job");
    let published = created[0]["dataset_digest"].as_str().unwrap_or_default();
    assert_eq!(
        published.len(),
        64,
        "the shard is named by its digest, never by a path: {created:?}"
    );
    assert_eq!(created[0]["steps"], 3);
    let job = walk(&run_dir)
        .into_iter()
        .find(|p| p.ends_with("job.json"))
        .expect("the product records its job");
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(job).unwrap()).unwrap();
    assert_eq!(
        (record["model"].as_str(), record["action"].as_str()),
        (Some("brain/textrec"), Some("train"))
    );
}

#[test]
fn without_a_training_engine_or_a_served_model_the_stage_fails_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let err = run(&recipe("brain/textrec"), &dir.path().join("a"), None).unwrap_err();
    assert!(err.contains("no training engine"), "{err}");
    let (_service, trainer) = trainer(dir.path());
    let err = run(
        &recipe("brain/yolov8"),
        &dir.path().join("b"),
        Some(&trainer),
    )
    .unwrap_err();
    assert!(err.contains("brain/yolov8"), "{err}");
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// `vision.pack` hands brain the dataset as one archive by digest: its members
/// are the dataset's own files at their relative paths, never the
/// controller's records, and the job is recorded in the product.
#[test]
fn a_dataset_is_packed_by_brain_from_an_archive_of_its_files() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let mut script = JobScript::over(store.clone());
    script.other_trainers = vec![("brain/train".into(), "vision_pack".into())];
    let service = ScriptedEndpoint::start(vec![])
        .with_capabilities(serde_json::json!([{"model": "brain/train", "action": "vision_pack", "params": [{"name": "archive_digest"}]}]))
        .with_training(script);
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_refused_wait(Duration::from_millis(10));
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let recipe = "schema: splinter.recipe/v2
name: pack
inputs:
  plates: { kind: files, path: plates }
stages:
  - id: shard
    uses: vision.pack
    inputs: { dataset: $inputs.plates }
outputs: { shard: $stages.shard.shard }
";
    let repo = Repo::new();
    repo.write("plates/dataset.json", "{}");
    repo.write("plates/samples.jsonl", "{}\n");
    repo.write("plates/images/a.jpg", "jpeg");
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Trial::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let run_dir = dir.path().join("run");
    let mut factory = Factory::open(&resolved, &run_dir, services, "test").unwrap();
    factory.run().unwrap();
    drop(factory);
    let created = service.jobs().created();
    assert_eq!(created.len(), 1, "{created:?}");
    let digest = created[0]["archive_digest"].as_str().unwrap().to_string();
    let archive = walk(&store)
        .into_iter()
        .find(|p| p.to_string_lossy().contains(&digest))
        .expect("the archive is in the store by its digest");
    let listed = std::process::Command::new("tar")
        .arg("-tf")
        .arg(&archive)
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8(listed.stdout)
            .unwrap()
            .lines()
            .collect::<Vec<_>>(),
        ["dataset.json", "images/a.jpg", "samples.jsonl"]
    );
    assert!(
        walk(&run_dir).iter().any(|p| p.ends_with("job.json")),
        "the product records its job"
    );
}

/// `vision.score` sends brain the truth shard and the evaluation's
/// predictions by digest, with the split and IoU the stage names.
#[test]
fn predictions_are_scored_by_brain_against_the_truth_shard() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let mut script = JobScript::over(store.clone());
    script.other_trainers = vec![("brain/train".into(), "vision_score".into())];
    let service = ScriptedEndpoint::start(vec![])
        .with_capabilities(serde_json::json!([{"model": "brain/train", "action": "vision_score",
            "params": [{"name": "dataset_digest"}, {"name": "predictions_digest"}, {"name": "split"}, {"name": "iou"}]}]))
        .with_training(script);
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_refused_wait(Duration::from_millis(10));
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let recipe = "schema: splinter.recipe/v2
name: score
inputs:
  truth: { kind: files, path: truth }
  read: { kind: evaluation, path: read }
stages:
  - id: scored
    uses: vision.score
    inputs: { truth: $inputs.truth, predictions: $inputs.read }
    with: { split: val, iou: 0.7 }
outputs: { score: $stages.scored.score }
";
    let repo = Repo::new();
    repo.write("truth/truth.vshard", "VSHARD01 a packed dataset");
    repo.write("read/predictions.jsonl", "{\"id\":\"a\",\"objects\":[]}\n");
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Trial::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(&resolved, &dir.path().join("run"), services, "test").unwrap();
    factory.run().unwrap();
    drop(factory);
    let created = service.jobs().created();
    assert_eq!(created.len(), 1, "{created:?}");
    let job = &created[0];
    assert_eq!(
        (job["split"].as_str(), job["iou"].as_f64()),
        (Some("val"), Some(0.7)),
        "{job}"
    );
    for digest in ["dataset_digest", "predictions_digest"] {
        assert_eq!(
            job[digest].as_str().map(str::len),
            Some(64),
            "{digest} by digest: {job}"
        );
    }
}

/// `vision.merge` hands brain every source shard by digest inside one
/// `sources` spec, each with the splits and repeat its `take` entry names.
#[test]
fn shards_are_merged_by_brain_each_by_digest_with_its_take() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let mut script = JobScript::over(store.clone());
    script.other_trainers = vec![("brain/train".into(), "vision_merge".into())];
    let service = ScriptedEndpoint::start(vec![])
        .with_capabilities(serde_json::json!([{"model": "brain/train", "action": "vision_merge", "params": [{"name": "sources"}, {"name": "name"}]}]))
        .with_training(script);
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_refused_wait(Duration::from_millis(10));
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let recipe = "schema: splinter.recipe/v2
name: merge
inputs:
  synth: { kind: files, path: synth }
  real: { kind: files, path: real }
stages:
  - id: mix
    uses: vision.merge
    inputs: { sources: [$inputs.synth, $inputs.real] }
    with: { name: mix, take: [{ splits: [train] }, { splits: [train, val], repeat: 20 }] }
outputs: { shard: $stages.mix.shard }
";
    let repo = Repo::new();
    repo.write("synth/synth.vshard", "VSHARD01 synthetic");
    repo.write("real/real.vshard", "VSHARD01 real");
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Trial::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(&resolved, &dir.path().join("run"), services, "test").unwrap();
    factory.run().unwrap();
    drop(factory);
    let created = service.jobs().created();
    assert_eq!(created.len(), 1, "{created:?}");
    let sources = created[0]["sources"].as_str().unwrap().to_string();
    let entries: Vec<&str> = sources.split(' ').collect();
    assert_eq!(entries.len(), 2, "{sources}");
    assert!(
        entries[0].ends_with(":train") && entries[1].ends_with(":train,val:x20"),
        "{sources}"
    );
    assert!(
        entries
            .iter()
            .all(|e| e.split(':').next().map(str::len) == Some(64)),
        "every source by digest: {sources}"
    );
    assert_eq!(created[0]["name"], "mix");
}

/// `model.select` keeps the candidate whose evaluation reports the best value
/// at the metric, with its files and a record of every value.
#[test]
fn the_best_evaluated_candidate_is_selected() {
    let recipe = "schema: splinter.recipe/v2
name: select
inputs:
  first: { kind: model, path: first }
  second: { kind: model, path: second }
  first_dev: { kind: evaluation, path: first_dev }
  second_dev: { kind: evaluation, path: second_dev }
stages:
  - id: best
    uses: model.select
    inputs: { candidates: [$inputs.first, $inputs.second], evaluations: [$inputs.first_dev, $inputs.second_dev] }
    with: { metric: /result/score/accuracy }
outputs: { model: $stages.best.model }
";
    let repo = Repo::new();
    repo.write("first/model.safetensors", "first weights");
    repo.write("second/model.safetensors", "second weights");
    repo.write(
        "first_dev/job.json",
        "{\"result\": {\"score\": {\"accuracy\": 0.82}}}",
    );
    repo.write(
        "second_dev/job.json",
        "{\"result\": {\"score\": {\"accuracy\": 0.74}}}",
    );
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Trial::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path().join("run");
    let mut factory = Factory::open(&resolved, &run_dir, services, "test").unwrap();
    factory.run().unwrap();
    drop(factory);
    let files = walk(&run_dir);
    let weights = files
        .iter()
        .find(|p| p.ends_with("model.safetensors") && p.to_string_lossy().contains("best"))
        .expect("the chosen weights are the product");
    assert_eq!(
        std::fs::read_to_string(weights).unwrap(),
        "first weights",
        "the later candidate measured worse"
    );
    let selection = files
        .iter()
        .find(|p| p.ends_with("selection.json"))
        .expect("the choice is recorded");
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(selection).unwrap()).unwrap();
    assert_eq!(
        (record["chosen"].as_u64(), record["values"][1].as_f64()),
        (Some(0), Some(0.74))
    );
}
