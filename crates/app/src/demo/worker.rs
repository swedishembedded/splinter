// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements stand-in workers and trainers that let a
// learning pipeline run end to end without a GPU, for its clients. If your
// team needs expertise in testable machine-learning infrastructure, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The demo project's worker and trainer: the factory's two seams answered
//! by a script instead of a sandbox and a GPU.
//!
//! The worker writes each attempt as the execution worker does (a Harbor
//! trial directory and an attempt report); a trial carries a recorded sven
//! trial's request log and trajectory, so the conversation the workbench
//! shows is a real agent's, under a session id of its own. Which attempts pass is decided by the task, the
//! slot, the attempt and whether a trained candidate acts. The trainer
//! "trains" by writing its parameters into an adapter file.

use std::path::Path;

use serde_json::{json, Value};
use splinter_sdk::factory::backend::{read_reports, BackendError, Batch, ExecutionBackend};
use splinter_sdk::factory::observe::progress::PROGRESS_FILE;
use splinter_sdk::factory::recipe::ModelRef;
use splinter_sdk::factory::training::{TrainError, TrainRequest, Trained, TrainedModel, Trainer};
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::vocabulary::factory::attempt::{AttemptReport, ATTEMPT_SCHEMA};
use splinter_sdk::vocabulary::factory::execution::{ExecutionSpec, SandboxRecord};
use splinter_sdk::vocabulary::factory::product::TrialUsage;
use splinter_sdk::vocabulary::factory::trial::{ModelRequest, TrialEvidence};

/// A recorded sven trial of seven actions that solves its task.
const SOLVED_TRAJECTORY: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../factory/tests/it/fixtures/sven-trial/agent/trajectory.json"
));
const SOLVED_REQUESTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../factory/tests/it/fixtures/sven-trial/agent/requests.jsonl"
));
/// A recorded sven trial of three actions with reasoning.
const SHORT_TRAJECTORY: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../factory/tests/it/fixtures/sven-5.9-reasoning/agent/trajectory.json"
));
const SHORT_REQUESTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../factory/tests/it/fixtures/sven-5.9-reasoning/agent/requests.jsonl"
));

/// How one attempt ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Pass,
    Fail,
    ModelError,
}

/// The scripted execution worker.
pub struct DemoWorker {
    /// The pass whose batch fails as a lost worker does, if any.
    pub lose_pass: Option<String>,
}

impl DemoWorker {
    /// How the attempt `spec` ends. A candidate solves what the student
    /// fails at; the student solves some slots; the first attempt of one
    /// slot meets a model error and its retry is graded.
    fn outcome(spec: &ExecutionSpec) -> Outcome {
        let model = spec.model.as_ref().map(|m| m.model.as_str()).unwrap_or("");
        let candidate = model.contains("candidate");
        let task = spec.task.id.as_str();
        let slot = spec.slot.slot;
        if task.ends_with("002-second") && slot == 2 && spec.attempt == 0 {
            return Outcome::ModelError;
        }
        let student_solves = match task {
            t if t.ends_with("001-first") => slot != 2,
            t if t.ends_with("003-third") => slot != 0,
            t if t.starts_with("eval/") => slot == 0,
            _ => false,
        };
        if candidate || student_solves || (spec.slot.pass == "remote" && slot == 0) {
            Outcome::Pass
        } else {
            Outcome::Fail
        }
    }
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), BackendError> {
    let fail = |e: std::io::Error| BackendError::Worker(format!("{}: {e}", path.display()));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(fail)?;
    }
    std::fs::write(path, bytes).map_err(fail)
}

/// A UTC timestamp `seconds` after the demo's first attempt started.
fn stamp(seconds: u64) -> String {
    format!(
        "2026-11-22T10:{:02}:{:02}Z",
        (seconds / 60) % 60,
        seconds % 60
    )
}

/// Writes one attempt's trial directory and report.
fn attempt(
    out: &Path,
    spec: &ExecutionSpec,
    outcome: Outcome,
    ordinal: u64,
) -> Result<(), BackendError> {
    let name = format!(
        "{}__{}-{}",
        spec.task.id.replace('/', "__"),
        spec.slot.slot,
        spec.attempt
    );
    let native = format!("harbor/job/{name}");
    let dir = out.join(&native);
    let started = ordinal * 7;
    let finished = started + 20 + (ordinal * 13) % 50;
    let mut result = json!({
        "trial_name": name, "task_name": spec.task.name,
        "agent_execution": {"started_at": stamp(started), "finished_at": stamp(finished)},
        "verifier": {"started_at": stamp(finished)},
        "verifier_result": {"rewards": {"reward": if outcome == Outcome::Pass { 1.0 } else { 0.0 }}},
        "exception_info": Value::Null,
    });
    if outcome == Outcome::ModelError {
        result["verifier_result"] = Value::Null;
        result["exception_info"] =
            json!({"exception_type": "ApiInternalServerError", "exception_message": "500"});
    }
    write(&dir.join("result.json"), result.to_string().as_bytes())?;
    let (trajectory, requests) = match outcome {
        Outcome::Pass => (SOLVED_TRAJECTORY, SOLVED_REQUESTS),
        Outcome::Fail | Outcome::ModelError => (SHORT_TRAJECTORY, SHORT_REQUESTS),
    };
    write(&dir.join("agent/requests.jsonl"), requests.as_bytes())?;
    // Each attempt is its own session: its trace is told apart from every
    // other attempt's that recorded the same conversation.
    let mut session: Value = serde_json::from_str(trajectory)
        .map_err(|e| BackendError::Worker(format!("the recorded trajectory: {e}")))?;
    session["session_id"] = json!(format!("{}-{name}", spec.slot.pass));
    let trajectory =
        serde_json::to_vec_pretty(&session).map_err(|e| BackendError::Worker(e.to_string()))?;
    write(&dir.join("agent/trajectory.json"), &trajectory)?;
    // Every other attempt reports what its requests consumed; the rest
    // leave it unmeasured, as a worker that cannot read usage does.
    let usage = if ordinal.is_multiple_of(2) {
        TrialUsage {
            prompt_tokens: Some(900 + ordinal * 37),
            completion_tokens: Some(120 + ordinal * 5),
            ..TrialUsage::default()
        }
    } else {
        TrialUsage::default()
    };
    let report = AttemptReport {
        schema: ATTEMPT_SCHEMA.into(),
        slot: spec.slot.clone(),
        attempt: spec.attempt,
        evidence: TrialEvidence {
            result,
            requests: vec![ModelRequest {
                status: Some(200),
                completion_tokens: usage.completion_tokens,
                ..ModelRequest::default()
            }],
            ..TrialEvidence::default()
        },
        native_dir: native.clone(),
        trace: Some(format!("{native}/agent/trajectory.json")),
        native_files: vec![format!("{native}/result.json")],
        agent_version: Some("5.9.2".into()),
        started_at: Some(stamp(started)),
        finished_at: Some(stamp(finished)),
        usage,
        live: None,
        sandbox: Some(SandboxRecord {
            provider: "proot".into(),
            guarantees: vec!["network-policy".into()],
        }),
    };
    let path = out
        .join("attempts")
        .join(&spec.slot.pass)
        .join(spec.task.id.replace('/', "__"))
        .join(format!("{}-{}.json", spec.slot.slot, spec.attempt));
    let text = serde_json::to_string(&report).map_err(|e| BackendError::Worker(e.to_string()))?;
    write(&path, text.as_bytes())
}

impl ExecutionBackend for DemoWorker {
    fn identity(&self) -> String {
        "splinter-demo-worker 1".into()
    }

    fn execute(&self, batch: Batch<'_>) -> Result<Vec<AttemptReport>, BackendError> {
        for (ordinal, spec) in batch.specs.iter().enumerate() {
            spec.validate()
                .map_err(|e| BackendError::Worker(e.to_string()))?;
            if self.lose_pass.as_deref() == Some(spec.slot.pass.as_str()) {
                return Err(BackendError::Worker(
                    "the worker's connection was lost after the batch was accepted".into(),
                ));
            }
            attempt(batch.out, spec, Self::outcome(spec), ordinal as u64)?;
        }
        read_reports(batch.out)
    }

    fn reconcile(&self, out: &Path) -> Result<Vec<AttemptReport>, BackendError> {
        read_reports(out)
    }

    /// A scripted session: the person guiding the agent solves the task.
    fn play(
        &self,
        spec: &ExecutionSpec,
        batch: Batch<'_>,
        _continue_from: Option<&Path>,
    ) -> Result<AttemptReport, BackendError> {
        spec.validate()
            .map_err(|e| BackendError::Worker(e.to_string()))?;
        attempt(batch.out, spec, Outcome::Pass, 0)?;
        read_reports(batch.out)?
            .into_iter()
            .next()
            .ok_or_else(|| BackendError::Worker("the played session left no report".into()))
    }
}

/// The steps the demo trainer reports.
pub const DEMO_STEPS: u64 = 40;
/// The step whose loss spikes.
pub const SPIKE_STEP: u64 = 23;
/// The step whose loss brain could not represent (sent as `null`).
pub const GAP_STEP: u64 = 31;
/// The step whose checkpoint the demo selects.
pub const SELECTED_STEP: u64 = 30;

/// The frames brain would send: a falling loss with one spike and one
/// unrepresentable value, a learning rate, a gradient norm and the seconds
/// since the job started.
fn progress_frames() -> String {
    let mut out = String::from("{\"type\":\"stage\",\"stage\":\"training\"}\n");
    for step in 1..=DEMO_STEPS {
        let s = step as f64;
        let loss = match step {
            GAP_STEP => Value::Null,
            SPIKE_STEP => json!(3.0),
            _ => json!(2.0 / (1.0 + s / 8.0)),
        };
        let frame = json!({
            "type": "step", "step": step, "steps": DEMO_STEPS, "loss": loss,
            "seconds": s * 1.5, "lr": 0.0002 * (1.0 - s / (DEMO_STEPS as f64 + 1.0)),
            "grad": {"norm": 1.0 + (s / 4.0).sin().abs()}
        });
        out.push_str(&format!("{frame}\n"));
    }
    out
}

/// The monitoring curve brain would report: a checkpoint every ten steps,
/// the one at the selected step the best.
fn curve() -> Value {
    let points: Vec<Value> = (1..=DEMO_STEPS / 10)
        .map(|i| {
            let step = i * 10;
            let monitor = if step == SELECTED_STEP {
                0.9
            } else {
                1.0 + 0.01 * step as f64
            };
            json!({"step": step, "train_loss": 2.0 / (1.0 + step as f64 / 8.0), "monitor_loss": monitor})
        })
        .collect();
    json!({
        "points": points, "selected_step": SELECTED_STEP,
        "steps_completed": DEMO_STEPS, "stopped_early": false
    })
}

/// The scripted trainer: an adapter is its parameters, written to a file.
pub struct DemoTrainer;

fn train_error(e: impl std::fmt::Display) -> TrainError {
    TrainError(e.to_string())
}

impl Trainer for DemoTrainer {
    fn identity(&self) -> String {
        "splinter-demo-trainer 1".into()
    }

    fn is_local(&self) -> bool {
        true
    }

    fn resolve(&self, _: &str, params: &Value) -> Result<Value, TrainError> {
        Ok(params.clone())
    }

    fn measure(&self, _: &ModelRef, lines: &[String]) -> Result<Vec<u64>, TrainError> {
        Ok(lines.iter().map(|l| l.len() as u64 / 4).collect())
    }

    fn train(&self, request: &TrainRequest<'_>) -> Result<Trained, TrainError> {
        let records = std::fs::read_to_string(request.train)
            .map_err(train_error)?
            .lines()
            .count();
        let adapter = request.out.join("adapter.safetensors");
        std::fs::write(
            &adapter,
            format!("{} {} {records}", request.params, request.seed),
        )
        .map_err(train_error)?;
        let record = request.out.join("training.json");
        std::fs::write(&record, json!({"records": records}).to_string()).map_err(train_error)?;
        std::fs::write(request.out.join(PROGRESS_FILE), progress_frames()).map_err(train_error)?;
        Ok(Trained {
            files: vec![adapter.clone(), record.clone()],
            model: TrainedModel::Adapter(adapter),
            params: request.params.clone(),
            // As brain reports the base checkpoint it trained on, by
            // digest; the demo's base is a name, not a checkpoint.
            report: json!({
                "records": records, "curve": curve(),
                "base_digest": Digest::sha256_of(b"the demo's base checkpoint"),
            }),
            record: Some(record),
        })
    }

    fn serve(&self, base: &ModelRef, adapter: Option<&Path>) -> Result<String, TrainError> {
        Ok(match adapter {
            Some(file) => {
                let bytes = std::fs::read(file).map_err(train_error)?;
                format!(
                    "{}:candidate:{}",
                    base.model,
                    &Digest::of(&bytes).hex()[..8]
                )
            }
            None => base.model.clone(),
        })
    }
}
