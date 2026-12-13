// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training runs whose loss curve survives a
// crash and a disconnected terminal, for its clients. If your team needs
// expertise in observable model training, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Training progress kept with the run: the brain trainer appends every frame
//! brain sends to the stage's working directory, a loss brain could not
//! represent staying `null`, and a restarted job appends rather than
//! truncates; a training stage commits the file with its product; and the
//! progress of a training stage reads as typed points whether it is
//! committed or still in its working directory.

use std::time::Duration;

use serde_json::{json, Value};
use splinter_factory::observe::progress::{progress_of, read_progress, ProgressSource};
use splinter_factory::recipe::ModelRef;
use splinter_factory::training::{BrainTrainer, TrainRequest, Trainer};
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::{ArtifactStore, PROGRESS_FILE};

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE};

/// One training job of a fresh scripted brain service into `out`, whose
/// second step's loss brain sends as `null`.
fn train_once(dir: &std::path::Path, out: &std::path::Path) {
    let store = dir.join("artifacts");
    let adapters = dir.join("adapters");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&adapters).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript {
            null_loss_at: Some(2),
            ..JobScript::over(store.clone())
        })
        .serving_adapters(adapters.clone());
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_adapter_directory(adapters)
        .with_refused_wait(Duration::from_millis(50));
    let trainer = BrainTrainer::new(endpoints, dir.join("models"));
    let base: ModelRef = "brain:Qwen/Toy".parse().unwrap();
    let (train, validation) = (dir.join("train.jsonl"), dir.join("validation.jsonl"));
    let line = json!({"messages": [
        {"role": "user", "content": "edit", "train": false},
        {"role": "assistant", "content": "done", "train": true}
    ], "tools": []});
    std::fs::write(&train, format!("{line}\n{line}\n")).unwrap();
    std::fs::write(&validation, "").unwrap();
    let params = json!({"rank": 4, "steps": 3});
    trainer
        .train(&TrainRequest {
            base: &base,
            method: "lora",
            params: &params,
            objective: "sft",
            train: &train,
            validation: &validation,
            replay: &[],
            replay_share: None,
            seed: std::process::id().into(),
            thinking: false,
            resume_key: "lora-r4-abc",
            out,
            start: None,
        })
        .unwrap();
}

#[test]
fn every_frame_brain_sends_is_kept_and_a_restarted_job_appends() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("work/lora-r4/lora-r4-abc");
    std::fs::create_dir_all(&out).unwrap();
    train_once(dir.path(), &out);
    let log = out.join(PROGRESS_FILE);
    let first: Vec<Value> = std::fs::read_to_string(&log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Two stage frames, then a frame per step, exactly as sent.
    assert_eq!(first.len(), 5, "{first:?}");
    assert_eq!(first[0]["type"], "stage");
    assert_eq!(first[3]["step"], 2);
    assert!(first[3]["loss"].is_null(), "a null loss stays null");

    // The controller restarted mid-training: brain is asked again (a fresh
    // service, so it trains again) and the file grows, never truncated.
    train_once(dir.path(), &out);
    let read = read_progress(&log).unwrap();
    assert_eq!(read.frames, 10);
    assert_eq!(read.unreadable, 0);
    let steps: Vec<(u32, u64, Option<f64>)> = read
        .points
        .iter()
        .map(|p| (p.segment, p.step, p.loss))
        .collect();
    assert_eq!(
        steps,
        [
            (0, 1, Some(1.0)),
            (0, 2, None),
            (0, 3, Some(1.0 / 3.0)),
            (1, 1, Some(1.0)),
            (1, 2, None),
            (1, 3, Some(1.0 / 3.0)),
        ]
    );
    let point = &read.points[0];
    assert_eq!((point.steps, point.seconds), (Some(3), Some(1.0)));
    assert_eq!(point.values.get("lr"), Some(&Some(0.0003)));
}

fn frames() -> Vec<Value> {
    vec![
        json!({"type": "stage", "stage": "loading"}),
        json!({"type": "step", "step": 1, "steps": 2, "loss": 2.5, "seconds": 4.0, "pg": {"kl": null, "clip_fraction": 0.25}}),
        json!({"type": "step", "step": 2, "steps": 2, "loss": null, "seconds": 8.0}),
    ]
}

#[test]
fn a_training_stage_commits_its_progress_and_one_that_died_is_read_from_its_work() {
    let repo = Repo::new();
    decisive(&repo);
    let resolved = resolved(&repo, RECIPE);
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);

    let dir = tempfile::tempdir().unwrap();
    let dying = FakeTrainer {
        progress: frames(),
        fails_with: Some("the card was lost".into()),
        ..FakeTrainer::default()
    };
    assert!(run(&resolved, dir.path(), &backend, &dying).is_err());
    let working = progress_of(dir.path(), "lora-r8").unwrap();
    assert_eq!(working.source, ProgressSource::Working);
    assert_eq!(working.points.len(), 2);
    assert!(working
        .file
        .as_deref()
        .unwrap()
        .starts_with("work/lora-r8/"));

    // Resumed: the job continues the same file, and the product commits it.
    let trainer = FakeTrainer {
        progress: frames(),
        ..FakeTrainer::default()
    };
    run(&resolved, dir.path(), &backend, &trainer).unwrap();
    let committed = progress_of(dir.path(), "lora-r8").unwrap();
    assert_eq!(committed.source, ProgressSource::Committed);
    assert_eq!(committed.file.as_deref(), Some("lora-r8/progress.jsonl"));
    let points: Vec<(u32, u64, Option<f64>)> = committed
        .points
        .iter()
        .map(|p| (p.segment, p.step, p.loss))
        .collect();
    assert_eq!(
        points,
        [
            (0, 1, Some(2.5)),
            (0, 2, None),
            (1, 1, Some(2.5)),
            (1, 2, None)
        ]
    );
    let first = &committed.points[0];
    assert_eq!(
        first.values.get("pg.kl"),
        Some(&None),
        "unmeasured is absent"
    );
    assert_eq!(first.values.get("pg.clip_fraction"), Some(&Some(0.25)));

    // A stage that is not a training stage holds no progress; a key outside
    // the run is refused.
    assert!(progress_of(dir.path(), "sft").unwrap().points.is_empty());
    assert!(progress_of(dir.path(), "../elsewhere").is_err());
}
