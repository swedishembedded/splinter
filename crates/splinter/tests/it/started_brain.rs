// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training and release tooling held to the
// real service it drives, checked on a toy model on the CPU, for its
// clients. If your team needs expertise in fine-tuning and shipping models
// through a serving engine's API, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec, on a started brain serving a toy base on the CPU (ignored: run them
//! with the brain binary first on `PATH`, its qwen3 sample beside it, as the
//! methods smokes are run):
//!
//! ```bash
//! PATH=$BRAIN_DIR:$PATH cargo test --release --locked -p splinter --test it -- --ignored started_brain
//! ```
//!
//! * The workbench's training form over a run's dataset, set to a full
//!   fine-tune of the toy base, shows brain's answer to the run checked as
//!   it would be sent (`full_train` with `validate_only`); started, the fork
//!   trains every weight on brain, which installs the checkpoint and serves
//!   it by name at once on the server it runs on, and the candidate is a
//!   full model that records the manifest digests of its base and of the
//!   installed checkpoint.
//! * `splinter release export --gguf Q8_0` writes a run's adapter release as
//!   one GGUF through the command line: merged by brain, exported by brain,
//!   fetched and checked by digest, `exported.json` beside it; a full
//!   candidate's release is exported from its checkpoint with no merge.
//! * `splinter curation train-decision-model` trains a policy's decision
//!   model as a detached job on brain, and `release-decision-model` serves
//!   the trained adapter as the policy's decision role, calibrates it on
//!   trajectories it was not trained on and compares it with the criteria:
//!   it is released only when it meets every one, and a refusal says which
//!   it fell short of.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde_json::{json, Value};
use splinter_app::demo;
use splinter_core::digest::Digest;
use splinter_model::consolidate::FullTune;
use splinter_model::fixture::{toy_chat_checkpoint, QWEN3_SAMPLE};
use splinter_model::served_train::{fine_tune_served, full_fine_tune_served, Install};
use splinter_model::train::{BasePrecision, FineTune};
use splinter_model::{LocalWeights, ManagedBrain, ServiceSettings};

use crate::pty::Session;

/// The toy base's name in brain's model store.
const BASE: &str = "toy/chat";
/// The directory, below the test's, brain keeps its state in.
const BRAIN_STATE: &str = "brain-service";

/// A brain server on the CPU over a model store holding the toy base, and a
/// project directory beside it.
struct StartedBrain {
    dir: tempfile::TempDir,
    models: PathBuf,
    base: PathBuf,
    brain: ManagedBrain,
}

/// A brain server on the CPU over `models`, its state in `state`, serving
/// `checkpoint` (and adapters on it).
fn serve(binary: &Path, models: &Path, state: &Path, checkpoint: &Path) -> ManagedBrain {
    ManagedBrain::start(
        &ServiceSettings {
            binary: binary.to_path_buf(),
            models: models.to_path_buf(),
            state: state.to_path_buf(),
            device: Some("cpu".into()),
            backend: Some("cpu".into()),
            max_batch: Some(4),
            serve_adapters: true,
            adapter_base: Some(checkpoint.to_path_buf()),
        },
        &splinter_sdk::agent::CancelToken::default(),
    )
    .unwrap()
}

impl StartedBrain {
    fn start() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().join("models");
        let base = models.join(BASE);
        let binary = splinter_sdk::Config::from_env()
            .brain_binary
            .expect("the started-brain specs need a `brain` binary on PATH");
        // brain's qwen3 sample writes the toy; a brain build places it beside `brain`.
        toy_chat_checkpoint(&binary.with_file_name(QWEN3_SAMPLE), &base, 5).unwrap();
        let brain = serve(&binary, &models, &dir.path().join(BRAIN_STATE), &base);
        std::fs::create_dir_all(dir.path().join("project")).unwrap();
        Self {
            dir,
            models,
            base,
            brain,
        }
    }

    /// The project's connections: the brain connection, at this brain's
    /// endpoint (a model asked for through it is asked of this server, with
    /// the key the command line names).
    fn connect(&self) {
        std::fs::write(
            self.project().join("connections.yaml"),
            format!(
                "connections:\n  brain: {{ protocol: openai, url: \"{}\" }}\n",
                self.brain.endpoints().urls()[0]
            ),
        )
        .unwrap();
    }

    fn project(&self) -> PathBuf {
        self.dir.path().join("project")
    }

    /// The global flags that reach this brain: its endpoint, key, artifact
    /// store, adapter directory and model store.
    fn flags(&self) -> Vec<String> {
        let endpoints = self.brain.endpoints();
        let key = self.dir.path().join("brain.key");
        std::fs::write(&key, endpoints.key()).unwrap();
        vec![
            format!("--brain-endpoint={}", endpoints.urls()[0]),
            format!("--brain-key-file={}", key.display()),
            format!(
                "--brain-artifact-store={}",
                endpoints.artifact_store().unwrap().root().display()
            ),
            format!(
                "--brain-adapter-dir={}",
                self.dir
                    .path()
                    .join(BRAIN_STATE)
                    .join(splinter_model::service::ADAPTERS_DIR)
                    .display()
            ),
            format!("--models-dir={}", self.models.display()),
        ]
    }

    /// `splinter FLAGS... ARGS` in the project, its home and state there.
    fn splinter(&self, args: &[&str]) -> (bool, String) {
        let project = self.project();
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .current_dir(&project)
            .env("HOME", project.join(".home"))
            .arg("--state")
            .arg(project.join(".state"))
            .args(self.flags())
            .args(args)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        (output.status.success(), text)
    }

    /// `splinter --json FLAGS... ARGS`: whether it exited 0, and its output as
    /// JSON (the text it printed, when it is not).
    fn json(&self, args: &[&str]) -> (bool, Value) {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let (ok, text) = self.splinter(&all);
        let value = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "text": text }));
        (ok, value)
    }

    /// Chat records the toy base reads, as `dataset.import` takes them.
    fn records(&self, path: &Path) {
        let lines: Vec<String> = ["abc", "bcd", "cde", "def", "efg", "fgh"]
            .iter()
            .map(|word| {
                json!({
                    "messages": [
                        {"role": "user", "content": format!("spell {word}"), "train": false},
                        {"role": "assistant", "content": word.to_uppercase(), "train": true},
                    ],
                    "tools": [], "metadata": {},
                })
                .to_string()
            })
            .collect();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, lines.join("\n") + "\n").unwrap();
    }
}

/// A recipe whose one stage imports the records in `data/sft` as a dataset
/// of the toy base, and the connections that reach the started brain.
fn imported_run(brain: &StartedBrain) {
    let project = brain.project();
    brain.records(&project.join("data/sft/train.jsonl"));
    std::fs::write(project.join("data/sft/validation.jsonl"), "").unwrap();
    brain.connect();
    std::fs::create_dir_all(project.join("recipes")).unwrap();
    std::fs::write(
        project.join("recipes/imported.yaml"),
        format!(
            "schema: splinter.recipe/v2\nname: imported\n\
             inputs:\n  records: {{ kind: files, path: data/sft }}\n\
             models:\n  student: \"brain:{BASE}\"\n\
             stages:\n  - id: sft\n    uses: dataset.import\n    inputs: {{ records: $inputs.records }}\n    \
             with: {{ target: student }}\n"
        ),
    )
    .unwrap();
    let (ok, text) = brain.splinter(&["run", "recipes/imported.yaml", "--out", "runs/imported"]);
    assert!(ok, "the run that imports the records: {text}");
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

/// Presses `keys` and gives the workbench a moment to take them.
fn type_keys(s: &mut Session, keys: &[u8]) {
    s.press(keys);
    std::thread::sleep(Duration::from_millis(150));
}

/// Replaces the selected field's value (`old` characters long) with `value`.
fn set_field(s: &mut Session, old: usize, value: &str) {
    type_keys(s, b"\r");
    for _ in 0..old {
        type_keys(s, b"\x7f");
    }
    type_keys(s, format!("{value}\r").as_bytes());
}

#[test]
#[ignore = "starts brain on a toy base on the CPU: run with --ignored, brain on PATH"]
fn the_training_form_checks_a_full_fine_tune_with_a_started_brain_and_the_run_trains_it() {
    let brain = StartedBrain::start();
    let endpoint = brain.brain.endpoints().urls()[0].clone();
    imported_run(&brain);
    let project = brain.project();
    let mut args = brain.flags();
    args.push("tui".into());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut s = Session::launch_in(&project, &args);
    s.wait_for("runs/imported", Duration::from_secs(60));
    type_keys(&mut s, b"\r");
    type_keys(&mut s, b"9");
    s.wait_for("Datasets", Duration::from_secs(30));
    s.wait_for("sft", Duration::from_secs(30));
    type_keys(&mut s, b"m");
    s.wait_for("Train a candidate on it", Duration::from_secs(10));
    type_keys(&mut s, b"\r");
    s.wait_for("Train on sft of runs/imported", Duration::from_secs(10));
    // The base (empty), the method (lora), then down to the steps.
    set_field(&mut s, 0, &format!("brain:{BASE}"));
    type_keys(&mut s, b"j");
    set_field(&mut s, 4, "full");
    type_keys(&mut s, b"jjjj");
    set_field(&mut s, 0, "2");
    // brain's own answer to the run as it would be sent.
    s.wait_for("full_train", Duration::from_secs(120));
    s.wait_for("full_sft of toy/chat", Duration::from_secs(120));
    s.wait_for("brain's footprint: full fine-tune", Duration::from_secs(10));
    s.wait_for("brain read train: 6 records", Duration::from_secs(10));

    // Started: the fork trains every weight on brain, which installs the
    // checkpoint and serves it by name at once, on the server it is running
    // on; the load check passes and the candidate is committed.
    type_keys(&mut s, b"\t\t\r");
    let fork = project.join("runs/imported-trained");
    let candidate = fork.join("trained/candidate.json");
    let until = std::time::Instant::now() + Duration::from_secs(600);
    let ended = loop {
        if let Some(log) = controller_log(&project) {
            break log;
        }
        assert!(
            std::time::Instant::now() < until,
            "the fork's controller never ended:\n{}",
            s.text()
        );
        std::thread::sleep(Duration::from_secs(1));
    };
    type_keys(&mut s, b"q");
    let _ = s.exit(Duration::from_secs(20));
    let installed: Vec<PathBuf> = std::fs::read_dir(brain.models.join("local"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    let [installed] = installed.as_slice() else {
        panic!("brain installed {installed:?}; the controller said:\n{ended}");
    };
    let name = format!("local/{}", installed.file_name().unwrap().to_string_lossy());
    assert!(
        candidate.is_file(),
        "no candidate; the controller said:\n{ended}"
    );
    assert_eq!(
        brain.brain.endpoints().urls()[0],
        endpoint,
        "the server was not restarted"
    );
    let served = brain
        .brain
        .endpoints()
        .locate(&LocalWeights {
            base: installed.clone(),
            adapter: None,
            context_tokens: None,
        })
        .unwrap();
    assert_eq!(served, [name.as_str()], "brain lists the installed model");
    let candidate = read_json(&candidate);
    assert_eq!(candidate["kind"], "full", "{candidate:#}");
    assert_eq!(candidate["method"], "full");
    assert_eq!(candidate["installed_as"], name.as_str(), "{candidate:#}");
    assert!(name.starts_with("local/trained-"), "{name}");
    assert_eq!(candidate["served_as"], name.as_str());
    let digest = |field: &str| candidate[field].as_str().map(str::to_owned);
    assert!(digest("base_manifest_digest").is_some(), "{candidate:#}");
    assert!(
        digest("installed_manifest_digest").is_some(),
        "{candidate:#}"
    );
    assert_ne!(
        digest("base_manifest_digest"),
        digest("installed_manifest_digest"),
        "training changed the weights"
    );
    let files: Vec<&str> = candidate["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["path"].as_str().unwrap())
        .collect();
    assert!(
        files.iter().all(|f| f.starts_with("checkpoint/")),
        "{files:?}"
    );
    assert!(
        files.iter().any(|f| f.ends_with(".safetensors")),
        "{files:?}"
    );
}

/// What the detached controller of the project's one job said, once it
/// ended.
fn controller_log(project: &Path) -> Option<String> {
    let jobs = std::fs::read_dir(project.join(".state/jobs")).ok()?;
    for job in jobs.flatten() {
        let attempt = job.path().join("attempt-1");
        if attempt.join("rank-0.exit").is_file() {
            return Some(std::fs::read_to_string(attempt.join("rank-0.err")).unwrap_or_default());
        }
    }
    None
}

/// A run in `dir` whose promotion stage `release` promoted `candidate`, as
/// the factory writes them: an adapter of the toy base (with the base's
/// digest), or a full candidate's checkpoint kept with the champion.
fn promoted_run(dir: &Path, candidate: &str, champion: Value, kind: &str, report: Value) {
    let record = json!({
        "schema": "splinter.release/1", "promote": true, "promoted": candidate,
        "candidates": [{
            "candidate": candidate, "purpose": "target", "decision": "improved",
            "difference": 0.5, "eligible": true, "gates": { "target": "improved" },
            "gate_reasons": { "target": "measured on the toy" },
        }],
        "lineage": [], "champion": champion,
        "trained_from": { "training": candidate, "dataset": "sft", "dataset_product": "sha256:00" },
    });
    std::fs::write(dir.join("release/release.json"), record.to_string()).unwrap();
    use splinter_sdk::store::factory::products::{ProductManifest, MANIFEST_SCHEMA, VIEW_MANIFEST};
    let manifest = ProductManifest {
        schema: MANIFEST_SCHEMA.into(),
        stage: Digest::of(b"release"),
        name: "release".into(),
        files: Vec::new(),
        created_at: "2026-12-15T12:00:00.000Z".into(),
    };
    std::fs::write(
        dir.join("release").join(VIEW_MANIFEST),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join(candidate)).unwrap();
    let described = json!({
        "schema": "splinter.candidate/1", "name": candidate, "kind": kind,
        "base": format!("brain:{BASE}"), "artifacts": [], "dataset": Digest::of(b"sft"),
        "method": if kind == "full" { "full" } else { "lora" }, "params": { "steps": 2 },
        "trainer": "brain served-train", "seed": 1, "report": report,
        "served_as": candidate, "load_checked": true,
    });
    std::fs::write(
        dir.join(candidate).join("candidate.json"),
        described.to_string(),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("sft")).unwrap();
    let file = json!({ "path": "train.jsonl", "digest": Digest::of(b"") });
    let terms = splinter_core::terms::UsagePolicy::Redistributable.terms("apache-2.0");
    let dataset = json!({
        "schema": "splinter.dataset/1", "name": "sft", "objective": "sft",
        "projection": "imported", "admission": "supplied", "target": format!("brain:{BASE}"),
        "sources": [], "train": file, "validation": file, "accepted": file, "excluded": file,
        "supervision": file, "waterfall": [], "exclusions": {}, "terms": terms,
    });
    std::fs::write(dir.join("sft/dataset.json"), dataset.to_string()).unwrap();
}

#[test]
#[ignore = "starts brain on a toy base on the CPU: run with --ignored, brain on PATH"]
fn a_release_is_exported_as_a_gguf_through_the_command_line_on_a_started_brain() {
    let brain = StartedBrain::start();
    let project = brain.project();
    let train = brain.dir.path().join("train.jsonl");
    brain.records(&train);
    let endpoints = brain.brain.endpoints();

    // An adapter trained by brain on the toy base, released by a run.
    let attempt = brain.dir.path().join("attempt-lora");
    std::fs::create_dir_all(&attempt).unwrap();
    let trained = fine_tune_served(
        endpoints,
        &FineTune {
            model_dir: &brain.base,
            train: &train,
            held_out: &train,
            held_out_text: None,
            monitor: None,
            eval_every: 0,
            patience: 0,
            attempt_dir: &attempt,
            steps: 2,
            rank: 4,
            alpha: 8.0,
            replay: &[],
            replay_share: None,
            weighted_replay: &[],
            grad_accum: 1,
            continue_from: None,
            cancel: None,
            base: BasePrecision::Fp32,
            learning_rate: Some(1e-3),
            weight_decay: 0.0,
            // seed: the adapter's values do not matter, only that brain merges and exports it.
            seed: 1,
            max_block: None,
            thinking: false,
            pack_answers: false,
            on_step: None,
            keep_evaluations: None,
            resume_key: None,
            checkpoint_every: None,
        },
    )
    .unwrap();
    let run = project.join("runs/lora");
    std::fs::create_dir_all(run.join("release/champion")).unwrap();
    std::fs::copy(
        &trained.adapter,
        run.join("release/champion/adapter.safetensors"),
    )
    .unwrap();
    let adapter_digest = Digest::sha256_of(
        &std::fs::read(run.join("release/champion/adapter.safetensors")).unwrap(),
    );
    let base_digest =
        Digest::sha256_of(&std::fs::read(brain.base.join("model.brain.safetensors")).unwrap());
    promoted_run(
        &run,
        "lora",
        json!({
            "base": format!("brain:{BASE}"), "adapter": "champion/adapter.safetensors",
            "adapter_digest": adapter_digest, "candidate": "lora",
        }),
        "adapter",
        json!({ "base_digest": base_digest }),
    );

    let out = project.join("exports/lora-q8");
    let (ok, text) = brain.splinter(&[
        "release",
        "export",
        "runs/lora",
        "--out",
        "exports/lora-q8",
        "--gguf",
        "Q8_0",
    ]);
    assert!(ok, "{text}");
    let record = read_json(&out.join("exported.json"));
    // As the command was given it: relative to the project.
    let file = project.join(record["file"].as_str().unwrap());
    let bytes = std::fs::read(&file).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(
        Digest::of(&bytes).to_string(),
        record["artifact_digest"].as_str().unwrap()
    );
    assert_eq!(record["tier"], "Q8_0");
    assert!(record["merged"].is_string(), "merged by brain: {record:#}");
    assert!(out.join("merge/merged.json").is_file());
    assert_eq!(record["base_model"], BASE);

    // Every weight trained by brain, kept with the champion, exported from
    // its checkpoint with no merge.
    let models = brain.models.clone();
    let checkpoint = full_fine_tune_served(
        endpoints,
        &FullTune {
            model_dir: &brain.base,
            train: &train,
            replay: &[],
            replay_share: None,
            weighted_replay: &[],
            grad_accum: 1,
            attempt_dir: &brain.dir.path().join("attempt-full"),
            steps: 2,
            learning_rate: Some(1e-4),
            weight_decay: 0.0,
            train_precision: None,
            // seed: the weights' values do not matter, only that brain exports them.
            seed: 1,
            thinking: false,
            cancel: None,
            on_step: None,
            max_block: None,
            resume_key: Some("started-brain-full"),
            checkpoint_every: None,
        },
        &Install {
            models_dir: &models,
            name: "started-brain-full",
        },
    )
    .unwrap();
    let full = project.join("runs/full");
    let kept = full.join("release/champion/checkpoint");
    std::fs::create_dir_all(&kept).unwrap();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&checkpoint.dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            std::fs::copy(&path, kept.join(&name)).unwrap();
            files.push(json!({ "path": name, "digest": Digest::sha256_of(&std::fs::read(&path).unwrap()) }));
        }
    }
    promoted_run(
        &full,
        "full",
        json!({
            "base": "brain:local/started-brain-full", "adapter": null, "adapter_digest": null,
            "candidate": "full", "checkpoint": { "dir": "champion/checkpoint", "files": files },
        }),
        "full",
        json!({ "regime": "full" }),
    );
    let (ok, text) = brain.splinter(&[
        "release",
        "export",
        "runs/full",
        "--out",
        "exports/full-q8",
        "--gguf",
        "Q8_0",
    ]);
    assert!(ok, "{text}");
    let record = read_json(&project.join("exports/full-q8/exported.json"));
    let bytes = std::fs::read(project.join(record["file"].as_str().unwrap())).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(
        Digest::of(&bytes).to_string(),
        record["artifact_digest"].as_str().unwrap()
    );
    assert!(record["merged"].is_null(), "no merge: {record:#}");
    assert!(record["checkpoint_digest"].is_string(), "{record:#}");
    assert!(!project.join("exports/full-q8/merge").exists());
}

/// The curation policy the decision model is made for: calibrated on as few
/// labelled trajectories as the demo's runs hold.
const CURATION: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
model: curator
calibration: { min_labelled: 3, max_false_acceptance: 0.2, max_false_rejection: 0.3, min_admission_agreement: 0.7 }
";

/// The slots (`pass/task/index`) of the demo run's trials, one per task.
fn demo_slots(brain: &StartedBrain) -> Vec<String> {
    let (ok, trials) = brain.json(&["query", "trials", demo::RUN, "--stage", "local"]);
    assert!(ok, "{trials}");
    let mut slots: Vec<String> = trials["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            let key = &item["trial"]["slot"];
            format!(
                "{}/{}/{}",
                key["pass"].as_str().unwrap(),
                key["task"].as_str().unwrap(),
                key["slot"]
            )
        })
        .collect();
    slots.dedup();
    slots
}

#[test]
#[ignore = "starts brain on a toy base on the CPU: run with --ignored, brain on PATH"]
fn a_decision_model_is_trained_detached_on_a_started_brain_and_released_or_refused_on_its_criteria()
{
    let brain = StartedBrain::start();
    let project = brain.project();
    demo::build(&project).unwrap();
    brain.connect();
    std::fs::create_dir_all(project.join("policies")).unwrap();
    std::fs::write(project.join("policies/vim-sft.yaml"), CURATION).unwrap();
    let slots = demo_slots(&brain);
    assert!(slots.len() >= 5, "the demo run's trials: {slots:?}");

    // A person's decisions: the first two trajectories are kept as the
    // examples the model learns from, the next three label the collection it
    // is measured on.
    for (n, slot) in slots.iter().take(5).enumerate() {
        let verdict = if n % 2 == 0 { "approve" } else { "exclude" };
        let (ok, text) = brain.json(&[
            "derive",
            verdict,
            demo::RUN,
            "--stage",
            "local",
            "--slot",
            slot,
            "--reason",
            "by eye",
            "--reviewer",
            "ann",
        ]);
        assert!(ok, "{verdict} {slot}: {text}");
    }
    for slot in &slots[..2] {
        let trial = [demo::RUN, "--stage", "local", "--slot", slot.as_str()];
        let (ok, text) = brain.json(
            &[
                &["curation", "example"][..],
                &trial,
                &["--objective", "sft", "--author", "ann"],
            ]
            .concat(),
        );
        assert!(ok, "example {slot}: {text}");
    }

    // seed: the training and split seeds are given so none is drawn and printed.
    let (ok, started) = brain.json(&[
        "curation",
        "train-decision-model",
        "--policy",
        "vim-sft",
        "--base",
        &format!("brain:{BASE}"),
        "--rank",
        "4",
        "--steps",
        "2",
        "--seed",
        "1",
        "--split-seed",
        "5",
        "--validation-share",
        "0",
    ]);
    assert!(ok, "{started}");
    let dir = started["plan"]["dir"].as_str().unwrap().to_owned();
    let run = project.join(started["plan"]["run"].as_str().unwrap());

    // The job is detached: wait for its controller to end, as an operator
    // would, then read what it committed.
    let until = std::time::Instant::now() + Duration::from_secs(900);
    let ended = loop {
        if let Some(log) = controller_log(&project) {
            break log;
        }
        assert!(
            std::time::Instant::now() < until,
            "the training job never ended: {started}"
        );
        std::thread::sleep(Duration::from_secs(1));
    };
    assert!(
        run.join("train/candidate.json").is_file() || run.join("trained/candidate.json").is_file(),
        "the training run committed no candidate; the controller said:\n{ended}"
    );

    let mut release = vec![
        "curation",
        "release-decision-model",
        "--policy",
        "vim-sft",
        "--model",
        &dir,
        "--run",
        demo::RUN,
        "--stage",
        "local",
        "--author",
        "ann",
    ];
    for slot in &slots[2..5] {
        release.extend(["--slot", slot.as_str()]);
    }
    let (released, outcome) = brain.json(&release);
    eprintln!("release-decision-model: {released}\n{outcome:#}");
    assert!(
        outcome["reference"]
            .as_str()
            .unwrap()
            .starts_with("champion:"),
        "{outcome:#}"
    );
    assert_eq!(
        outcome["calibration"]["measured"]["labelled"], 3,
        "{outcome:#}"
    );
    assert_eq!(
        outcome["calibration"]["binding"], outcome["reference"],
        "calibrated as the model it releases: {outcome:#}"
    );
    // The trained adapter was offered to brain, which serves it as a model of
    // its own.
    let offered: Vec<_> = std::fs::read_dir(
        brain
            .dir
            .path()
            .join(BRAIN_STATE)
            .join(splinter_model::service::ADAPTERS_DIR),
    )
    .unwrap()
    .collect();
    assert_eq!(offered.len(), 1, "{offered:?}");
    let (ok, listed) = brain.json(&["curation", "decision-models", "--policy", "vim-sft"]);
    assert!(ok, "{listed}");
    if released {
        assert!(
            outcome["comparison"]["release"].as_bool().unwrap(),
            "{outcome:#}"
        );
        assert_eq!(listed.as_array().unwrap().len(), 1, "{listed}");
        assert_eq!(listed[0]["model"], outcome["reference"], "{listed}");
    } else {
        let reasons = outcome["comparison"]["reasons"].as_array().unwrap();
        assert!(!reasons.is_empty(), "a refusal says why: {outcome:#}");
        assert!(outcome["released"].is_null(), "{outcome:#}");
        assert_eq!(listed, json!([]), "nothing is released");
    }
}
