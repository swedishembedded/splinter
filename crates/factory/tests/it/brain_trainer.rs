// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The brain trainer, against a scripted brain service: a variant is one
//! training job whose datasets go by digest and whose adapter comes back to
//! the candidate's directory; asked again under the same resume key, brain
//! answers from its record and trains nothing; the candidate is counted
//! only once the endpoint lists it; parameters brain does not take are
//! refused before anything is sent; and a dataset's records are measured by
//! brain's own check, each record given its own length.

use std::time::Duration;

use serde_json::json;
use splinter_factory::recipe::ModelRef;
use splinter_factory::training::{BrainTrainer, TrainRequest, TrainedModel, Trainer, FULL};
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::ArtifactStore;

fn records(path: &std::path::Path) {
    records_of(path, 2);
}

/// `count` chat records in `path`.
fn records_of(path: &std::path::Path, count: usize) {
    let line = json!({"messages": [
        {"role": "system", "content": "You are Sven", "train": false},
        {"role": "user", "content": "edit", "train": false},
        {"role": "assistant", "content": "done", "train": true}
    ], "tools": []});
    std::fs::write(path, format!("{line}\n").repeat(count)).unwrap();
}

#[test]
fn a_variant_is_a_resumable_brain_job_whose_adapter_is_served_before_it_counts() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    let adapters = dir.path().join("adapters");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&adapters).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()))
        .serving_adapters(adapters.clone());
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap())
        .with_adapter_directory(adapters)
        .with_refused_wait(Duration::from_millis(50));
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let base: ModelRef = "brain:Qwen/Toy".parse().unwrap();
    let (train, validation) = (
        dir.path().join("train.jsonl"),
        dir.path().join("validation.jsonl"),
    );
    records(&train);
    std::fs::write(&validation, "").unwrap();
    let out = dir.path().join("lora-r4-abc");
    std::fs::create_dir_all(&out).unwrap();
    let params = json!({"rank": 4, "steps": 3});
    let request = TrainRequest {
        base: &base,
        method: "lora",
        params: &params,
        objective: "sft",
        train: &train,
        validation: &validation,
        replay: &[],
        replay_share: None,
        // seed: the test checks the seed it was given is the one brain is asked for.
        seed: 7,
        thinking: false,
        resume_key: "lora-r4-abc",
        out: &out,
        start: None,
    };
    let trained = trainer.train(&request).unwrap();
    let jobs = service.jobs().created();
    assert_eq!(jobs.len(), 1);
    assert_eq!(
        (
            jobs[0]["base"].as_str(),
            jobs[0]["rank"].as_u64(),
            jobs[0]["seed"].as_u64()
        ),
        (Some("Qwen/Toy"), Some(4), Some(7))
    );
    assert_eq!(
        trained.report["held_out"], "train",
        "an empty validation split scores on the training records"
    );
    let adapter = trained.adapter().unwrap().to_path_buf();
    assert!(adapter.starts_with(&out) && adapter.is_file());

    // The process that asked died; asked again under its key, nothing trains again.
    std::fs::remove_dir_all(&out).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    trainer.train(&request).unwrap();
    assert_eq!(service.jobs().trained(), 1);

    let served = trainer
        .serve(
            &base,
            Some(trainer.train(&request).unwrap().adapter().unwrap()),
        )
        .unwrap();
    assert!(
        !served.is_empty() && served != "Qwen/Toy",
        "the adapter, not the base: {served}"
    );

    // A supervised candidate that names a start continues that adapter: brain
    // is sent it, and no rank or alpha of its own (brain keeps the adapter's).
    let start = trainer
        .train(&request)
        .unwrap()
        .adapter()
        .unwrap()
        .to_path_buf();
    let out_continued = dir.path().join("lora-r4-continued");
    std::fs::create_dir_all(&out_continued).unwrap();
    trainer
        .train(&TrainRequest {
            out: &out_continued,
            resume_key: "lora-r4-continued",
            start: Some(&start),
            ..request.clone()
        })
        .unwrap();
    let created = service.jobs().created();
    let continued = created.last().unwrap();
    let data: serde_json::Value =
        serde_json::from_str(continued["data"].as_str().unwrap()).unwrap();
    let digest = ArtifactStore::open(&store)
        .unwrap()
        .publish(&start)
        .unwrap();
    assert_eq!(
        data["start_adapter"]["digest"].as_str(),
        Some(digest.hex()),
        "the start adapter is sent: {continued}"
    );
    assert!(continued.get("rank").is_none(), "{continued}");

    let bf16 = json!({"rank": 4, "steps": 3, "base_precision": "bf16"});
    let out_bf16 = dir.path().join("lora-r4-bf16");
    std::fs::create_dir_all(&out_bf16).unwrap();
    trainer
        .train(&TrainRequest {
            params: &bf16,
            out: &out_bf16,
            resume_key: "lora-r4-bf16",
            ..request.clone()
        })
        .unwrap();
    assert_eq!(
        service.jobs().created().last().unwrap()["base_format"],
        "bf16"
    );
    let monitored = json!({"rank": 4, "steps": 6, "eval_every": 2, "patience": 3});
    let out_monitored = dir.path().join("lora-r4-monitored");
    std::fs::create_dir_all(&out_monitored).unwrap();
    records_of(
        &validation,
        splinter_factory::training::MIN_VALIDATION_FOR_PATIENCE,
    );
    trainer
        .train(&TrainRequest {
            params: &monitored,
            out: &out_monitored,
            resume_key: "lora-r4-monitored",
            ..request.clone()
        })
        .unwrap();
    let created = service.jobs().created();
    let job = created.last().unwrap();
    assert_eq!(
        (job["eval_every"].as_u64(), job["patience"].as_u64()),
        (Some(2), Some(3)),
        "the validation records are monitored and the best step is kept"
    );
    let wrong = json!({"rank": 4, "steps": 3, "rnak": 8});
    let refused = trainer
        .train(&TrainRequest {
            params: &wrong,
            ..request.clone()
        })
        .unwrap_err();
    assert!(refused.to_string().contains("rnak"), "{refused}");
    assert_eq!(
        service.jobs().created().len(),
        jobs.len() + 6,
        "the refused request reached no job"
    );

    // A preference dataset is a preference job.
    let pairs = dir.path().join("pairs.jsonl");
    let pair = json!({
        "prompt": [{"role": "user", "content": "edit"}],
        "chosen": {"role": "assistant", "content": "done"},
        "rejected": {"role": "assistant", "content": "gave up"},
        "metadata": {"view": "preference", "objective": "preference"},
    });
    std::fs::write(&pairs, format!("{pair}\n{pair}\n")).unwrap();
    let no_pairs = dir.path().join("no-pairs.jsonl");
    std::fs::write(&no_pairs, "").unwrap();
    let out_pairs = dir.path().join("lora-r4-pairs");
    std::fs::create_dir_all(&out_pairs).unwrap();
    trainer
        .train(&TrainRequest {
            objective: "preference",
            train: &pairs,
            validation: &no_pairs,
            out: &out_pairs,
            resume_key: "lora-r4-pairs",
            ..request.clone()
        })
        .unwrap();
    assert_eq!(
        service.jobs().created().last().unwrap()["objective"],
        "preference"
    );
}

#[test]
fn a_variants_parameters_are_resolved_with_the_trainers_defaults_and_refused_early() {
    let endpoints =
        BrainEndpoints::new(vec!["http://127.0.0.1:9/v1".into()], SCRIPTED_KEY).unwrap();
    let trainer = BrainTrainer::new(endpoints, std::path::PathBuf::from("models"));
    let resolved = trainer
        .resolve("lora", &json!({"rank": 8, "steps": 10}))
        .unwrap();
    assert_eq!(resolved["alpha"], 16.0, "alpha defaults to twice the rank");
    assert_eq!(
        resolved["base_precision"], "fp32",
        "brain's default tier, named"
    );
    assert_eq!(resolved["grad_accum"], 1);
    assert!(
        trainer.resolve("lora", &json!({"rank": 8})).is_err(),
        "steps is required"
    );
    let pg = json!({"rank": 8, "steps": 10, "policy_gradient": {"clip_eps": 0.2, "kl_beta": 0.02}});
    assert!(trainer.resolve("lora", &pg).is_ok());
    let typo = json!({"rank": 8, "steps": 10, "policy_gradient": {"clip_epsilon": 0.2}});
    assert!(
        trainer.resolve("lora", &typo).is_err(),
        "a misspelt setting is refused"
    );
    assert!(
        trainer
            .resolve("dpo", &json!({"rank": 8, "steps": 1}))
            .is_err(),
        "an unsupported method"
    );
}

#[test]
fn every_record_of_a_batch_has_a_length_the_first_included() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()));
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap());
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let base: ModelRef = "brain:Qwen/Toy".parse().unwrap();
    let line = json!({"messages": [
        {"role": "user", "content": "edit", "train": false},
        {"role": "assistant", "content": "done", "train": true}
    ], "tools": []})
    .to_string();
    let lengths = trainer
        .measure(&base, &[line.clone(), line.clone(), line])
        .unwrap();
    assert_eq!(lengths.len(), 3);
    assert!(lengths.iter().all(|tokens| *tokens > 0), "{lengths:?}");
}

#[test]
fn each_record_is_measured_as_its_own_length_by_brains_check() {
    // The scripted check counts the characters of a record's messages as its
    // tokens, so each length says which record it is of; brain numbers the
    // lines from 1.
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()));
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap());
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let answers = [
        "short".to_owned(),
        "long ".repeat(40),
        "mid mid mid".to_owned(),
    ];
    let lines: Vec<String> = answers
        .iter()
        .map(|answer| {
            json!({"messages": [
                {"role": "user", "content": "edit", "train": false},
                {"role": "assistant", "content": answer, "train": true}
            ], "tools": []})
            .to_string()
        })
        .collect();
    let lengths = trainer
        .measure(&"brain:Qwen/Toy".parse().unwrap(), &lines)
        .unwrap();
    let own: Vec<u64> = answers
        .iter()
        .map(|a| ("edit".len() + a.len()) as u64)
        .collect();
    assert_eq!(lengths, own);
}

/// What an epoch budget is divided by: brain's fine-tune draws one record a
/// micro-batch, `grad_accum` micro-batches a step, on every data-parallel rank.
#[test]
fn a_step_consumes_grad_accum_records_on_every_rank() {
    use splinter_model::endpoint::TrainSpan;
    let trainer = |span: TrainSpan| {
        BrainTrainer::new(
            BrainEndpoints::new(vec!["http://127.0.0.1:1/v1".into()], SCRIPTED_KEY)
                .unwrap()
                .with_train_span(span),
            std::path::PathBuf::from("models"),
        )
    };
    let params = json!({"rank": 4, "grad_accum": 4});
    assert_eq!(
        trainer(TrainSpan::OneCard)
            .records_per_step("lora", &params)
            .unwrap(),
        4
    );
    assert_eq!(
        trainer(TrainSpan::Cards(2))
            .records_per_step("lora", &params)
            .unwrap(),
        8
    );
    assert_eq!(
        trainer(TrainSpan::OneCard)
            .records_per_step("lora", &json!({"rank": 4}))
            .unwrap(),
        1
    );
    // A budget in epochs is the case the factory asks about: the epochs are not a parameter brain takes.
    assert_eq!(
        trainer(TrainSpan::OneCard)
            .records_per_step("lora", &json!({"rank": 4, "grad_accum": 4, "epochs": 1.9}))
            .unwrap(),
        4
    );
    assert!(trainer(TrainSpan::OneCard)
        .records_per_step("lora", &json!({"rank": 4, "grad_accum": 0}))
        .is_err());
}

/// How a supervised stage trained over `validation_records` (none: an empty
/// file) was sent to brain, and what its report says of the monitoring.
fn monitored_by(validation_records: usize) -> (serde_json::Value, serde_json::Value) {
    monitored_over(Some(validation_records)).unwrap()
}

/// [`monitored_by`] where `None` leaves the validation file unwritten, so the
/// trainer cannot read it.
fn monitored_over(
    validation_records: Option<usize>,
) -> Result<(serde_json::Value, serde_json::Value), splinter_factory::training::TrainError> {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()));
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap());
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let base: ModelRef = "brain:Qwen/Toy".parse().unwrap();
    let (train, validation) = (
        dir.path().join("train.jsonl"),
        dir.path().join("validation.jsonl"),
    );
    records(&train);
    match validation_records {
        None => {}
        Some(0) => std::fs::write(&validation, "").unwrap(),
        Some(records) => records_of(&validation, records),
    }
    let out = dir.path().join("lora-r4-abc");
    std::fs::create_dir_all(&out).unwrap();
    let params = json!({"rank": 4, "steps": 4, "eval_every": 2, "patience": 2});
    let trained = trainer.train(&TrainRequest {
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
        out: &out,
        start: None,
    })?;
    let job = service.jobs().created().last().unwrap().clone();
    Ok((job, trained.report))
}

/// A validation file that cannot be read is an error naming it, not a run
/// that silently watches nothing: an empty file is the case of no records.
#[test]
fn a_validation_file_that_cannot_be_read_fails_the_run_naming_it() {
    let why = monitored_over(None).unwrap_err().to_string();
    assert!(why.contains("validation.jsonl"), "{why}");
}

/// Watching the validation records needs some: with none, brain refuses a job
/// that names a patience, so the job asks for neither and the report says that
/// the monitoring was skipped.
#[test]
fn a_run_without_validation_records_asks_for_no_patience_and_says_it_skipped_monitoring() {
    let (job, report) = monitored_by(0);
    assert_eq!(job["eval_every"].as_u64().unwrap_or(0), 0, "{job}");
    assert_eq!(job["patience"].as_u64().unwrap_or(0), 0, "{job}");
    let skipped = report["curve"]["monitoring_skipped"].as_str().unwrap();
    assert!(skipped.contains("no validation records"), "{skipped}");
}

/// A loss over a handful of records moves by more than the improvement a
/// patience waits for: below the validation size early stopping needs, the
/// run still evaluates and keeps the curve, and does not stop on it.
#[test]
fn a_handful_of_validation_records_is_watched_but_never_stops_the_run() {
    let (job, report) = monitored_by(3);
    assert_eq!(job["eval_every"], 2, "{job}");
    assert_eq!(job["patience"].as_u64().unwrap_or(0), 0, "{job}");
    let skipped = report["curve"]["monitoring_skipped"].as_str().unwrap();
    assert!(skipped.contains("early stopping"), "{skipped}");
    // Brain exports the best evaluation whenever the run evaluates, patience or not.
    assert!(
        skipped.contains("best evaluation") && !skipped.contains("last step"),
        "{skipped}"
    );

    let (job, report) = monitored_by(splinter_factory::training::MIN_VALIDATION_FOR_PATIENCE);
    assert_eq!(job["patience"], 2, "{job}");
    assert!(report["curve"]["monitoring_skipped"].is_null(), "{report}");
}

/// A variant is checked by brain before it is queued: the request its run
/// would send (every setting, the datasets published by digest, the
/// checkpoint interval) with `validate_only`, answered with brain's plan and
/// each dataset's counts, and nothing trained; a pair dataset is checked as
/// pairs, and a method no regime trains is refused before brain is asked.
#[test]
fn a_variant_is_checked_by_brain_as_its_run_would_be_sent_and_nothing_trains() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()));
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap());
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let base: ModelRef = "brain:Qwen/Toy".parse().unwrap();
    let (train, validation) = (
        dir.path().join("train.jsonl"),
        dir.path().join("validation.jsonl"),
    );
    records_of(&train, 3);
    std::fs::write(&validation, "").unwrap();
    let out = dir.path().join("check");
    let params = json!({"rank": 4, "steps": 3, "checkpoint_every": 5});
    let request = TrainRequest {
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
        resume_key: "check",
        out: &out,
        start: None,
    };
    let checked = trainer.validate(&request).unwrap();
    assert_eq!(checked.datasets["train"].records, 3, "{checked:?}");
    assert_eq!(checked.rank, Some(4));
    let asked = service.jobs().created().last().unwrap().clone();
    assert_eq!(
        (
            asked["validate_only"].as_bool(),
            asked["checkpoint_every"].as_u64()
        ),
        (Some(true), Some(5)),
        "{asked}"
    );
    assert_eq!(service.jobs().trained(), 0, "a check trains nothing");

    // A full fine-tune takes no adapter's settings, and trains chat records.
    let rank = trainer.validate(&TrainRequest {
        method: FULL,
        ..request.clone()
    });
    assert!(
        rank.unwrap_err().to_string().contains("rank"),
        "a rank is refused by name"
    );
    let full_params = json!({"steps": 3});
    let pairs = trainer
        .validate(&TrainRequest {
            method: FULL,
            params: &full_params,
            objective: "preference",
            ..request.clone()
        })
        .unwrap_err()
        .to_string();
    assert!(pairs.contains("chat records"), "{pairs}");
}

/// A full variant is checked by brain as its `full_train` run would be sent
/// (resume key, interval and the install name the key derives), trained
/// under that key into a checkpoint brain installs, and served by that name;
/// asked again under the key, brain answers from its record.
#[test]
fn a_full_variant_is_checked_trained_installed_and_served_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    let models = dir.path().join("models");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(models.join("Qwen/Toy")).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")]).with_training(JobScript {
        models: Some(models.clone()),
        ..JobScript::over(store.clone())
    });
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap());
    let trainer = BrainTrainer::new(endpoints, models.clone());
    let base: ModelRef = "brain:Qwen/Toy".parse().unwrap();
    let (train, validation) = (
        dir.path().join("train.jsonl"),
        dir.path().join("validation.jsonl"),
    );
    records_of(&train, 3);
    std::fs::write(&validation, "").unwrap();
    let out = dir.path().join("full-8-0123456789ab");
    std::fs::create_dir_all(&out).unwrap();
    let params = json!({"steps": 3, "learning_rate": 1e-5, "checkpoint_every": 2});
    let request = TrainRequest {
        base: &base,
        method: FULL,
        params: &params,
        objective: "sft",
        train: &train,
        validation: &validation,
        replay: &[],
        replay_share: None,
        seed: std::process::id().into(),
        thinking: false,
        resume_key: "full-8-0123456789ab",
        out: &out,
        start: None,
    };

    let checked = trainer.validate(&request).unwrap();
    assert_eq!(checked.objective, "full_sft");
    assert_eq!(checked.datasets["train"].records, 3, "{checked:?}");
    let asked = service.jobs().created().last().unwrap().clone();
    assert_eq!(
        (
            asked["validate_only"].as_bool(),
            asked["resume_key"].as_str(),
            asked["install_as"].as_str(),
            asked["checkpoint_every"].as_u64(),
        ),
        (
            Some(true),
            Some("full-8-0123456789ab"),
            Some("full-8-0123456789ab"),
            Some(2)
        ),
        "{asked}"
    );
    assert_eq!(service.jobs().trained(), 0, "a check trains nothing");

    let trained = trainer.train(&request).unwrap();
    let TrainedModel::Checkpoint {
        dir: installed,
        installed_as,
        served,
        base_manifest_digest,
        installed_manifest_digest,
    } = &trained.model
    else {
        panic!("a full variant is a checkpoint: {:?}", trained.model);
    };
    assert_eq!(installed_as, "local/full-8-0123456789ab");
    assert_eq!(
        *served,
        Some(true),
        "brain serves what it installed at once"
    );
    assert!(base_manifest_digest.is_some() && installed_manifest_digest.is_some());
    assert_ne!(base_manifest_digest, installed_manifest_digest);
    assert_eq!(installed, &models.join("local/full-8-0123456789ab"));
    assert!(trained.files.iter().all(|f| f.starts_with(installed)));
    assert_eq!(trained.report["regime"], "full");
    let served = trainer
        .serve(&format!("brain:{installed_as}").parse().unwrap(), None)
        .unwrap();
    assert_eq!(served, *installed_as);

    let again = trainer.train(&request).unwrap();
    assert_eq!(again.model, trained.model);
    assert_eq!(service.jobs().trained(), 1, "answered from brain's record");
}

/// A record is rendered by brain for its target: each run of one loss-mask
/// value with its text and tokens, which expand to the counts brain gives.
#[test]
fn a_record_is_rendered_by_brain_with_its_per_token_mask() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("artifacts");
    std::fs::create_dir_all(&store).unwrap();
    let service = ScriptedEndpoint::start(vec![Card::base("Qwen/Toy")])
        .with_training(JobScript::over(store.clone()));
    let endpoints = BrainEndpoints::new(vec![service.url()], SCRIPTED_KEY)
        .unwrap()
        .with_artifact_store(ArtifactStore::open(&store).unwrap());
    let trainer = BrainTrainer::new(endpoints, dir.path().join("models"));
    let line = json!({"messages": [
        {"role": "user", "content": "edit", "train": false},
        {"role": "assistant", "content": "done", "train": true}
    ], "tools": []})
    .to_string();
    let rendered = trainer
        .render_lines(&"brain:Qwen/Toy".parse().unwrap(), &[line], false)
        .unwrap();
    let record = rendered[0].as_ref().unwrap();
    assert_eq!(
        (record.tokens.context, record.tokens.supervised),
        (Some(4), Some(4))
    );
    let mask = record.examples[0].loss_mask();
    assert_eq!(mask, [vec![false; 4], vec![true; 4]].concat());
    assert_eq!(service.jobs().checks().last().unwrap()["render"], true);
}
