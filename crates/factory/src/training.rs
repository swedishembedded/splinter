// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning pipelines whose interrupted
// runs resume and whose finished candidates are served automatically, for
// its clients. If your team needs expertise in model training
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What trains and serves candidates: the seam between the controller and
//! the training engine.
//!
//! [`Trainer::train`] trains one variant from a dataset product's files;
//! [`Trainer::serve`] makes a model servable and returns the id the
//! endpoint lists it under, after the endpoint has listed it (the load
//! check). [`BrainTrainer`] is the production trainer: brain's training jobs
//! and adapter serving through its API.

use std::path::{Path, PathBuf};

use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::served_train::{
    fine_tune_served, train_feedback_served, train_policy_gradient_served, train_preference_served,
    validate_feedback, validate_fine_tune, validate_policy_gradient, validate_preference,
};
pub use splinter_model::served_train::{DatasetCounts, TrainCheck};
use splinter_model::train::BasePrecision;
use splinter_model::{LocalWeights, PolicyError};

use crate::recipe::ModelRef;

mod full;
mod measure;
mod monitoring;
mod params;
mod regimes;

pub use measure::{RenderedLine, TokenCount};
pub use monitoring::MIN_VALIDATION_FOR_PATIENCE;
use regimes::Regime;

/// How long a new online run may take to serve its first version: brain loads the base (minutes for a large one
/// read from a network disk) before it publishes the policy rollouts are drawn from.
const POLICY_SERVED_WAIT: std::time::Duration = std::time::Duration::from_secs(900);

/// The method that trains an adapter over the base.
pub const LORA: &str = "lora";

/// The method that trains every weight of the base into a checkpoint.
pub const FULL: &str = "full";

/// Why a trainer refused or failed.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct TrainError(pub String);

/// One variant to train.
#[derive(Clone, Debug)]
pub struct TrainRequest<'a> {
    /// The base model.
    pub base: &'a ModelRef,
    /// The method: `lora` (an adapter over the base) or `full` (every
    /// weight).
    pub method: &'a str,
    /// The trainer's own parameters, as the recipe wrote them.
    pub params: &'a Value,
    /// The dataset's objective (`sft`, `cpt`, `preference`, `feedback`,
    /// `policy-gradient`): the regime it is trained by.
    pub objective: &'a str,
    /// The training records.
    pub train: &'a Path,
    /// The validation records (may be empty).
    pub validation: &'a Path,
    /// Earlier datasets' training records rehearsed beside `train` (chat
    /// records only).
    pub replay: &'a [PathBuf],
    /// The share of the training draws that come from `replay`; `None`
    /// mixes the plain union.
    pub replay_share: Option<f32>,
    /// The seed.
    pub seed: u64,
    /// Train reasoning (the dataset's `thinking`).
    pub thinking: bool,
    /// The run's durable identity at the trainer: asked again under it, an
    /// interrupted run continues and a completed one is answered from its
    /// record.
    pub resume_key: &'a str,
    /// The adapter the candidate continues (a champion's), if it continues one.
    pub start: Option<&'a Path>,
    /// Where the trained files go; its name tags the candidate.
    pub out: &'a Path,
}

/// The model a training produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrainedModel {
    /// An adapter over the base: its file, among the trained files.
    Adapter(PathBuf),
    /// Every weight of the base trained into a checkpoint the trainer
    /// installed in its model store, where it is served by name.
    Checkpoint {
        /// The checkpoint's directory; its files are the trained files under
        /// it.
        dir: PathBuf,
        /// The model-store name it is installed and served under
        /// (`local/<name>`).
        installed_as: String,
        /// Whether the trainer's server serves it by that name, as it said
        /// when it installed it; `None` when it did not say.
        served: Option<bool>,
        /// The checkpoint-manifest digest of the base it was trained from,
        /// when the trainer reports it.
        base_manifest_digest: Option<Digest>,
        /// The checkpoint-manifest digest of the files installed, when the
        /// trainer reports it.
        installed_manifest_digest: Option<Digest>,
    },
}

/// What training produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Trained {
    /// The trained files: in `out`, or the checkpoint's under its directory.
    pub files: Vec<PathBuf>,
    /// The model they make.
    pub model: TrainedModel,
    /// The parameters as the trainer took them.
    pub params: Value,
    /// The trainer's report.
    pub report: Value,
    /// The training record among `files` (a JSON object), if the trainer
    /// writes one.
    pub record: Option<PathBuf>,
}

impl Trained {
    /// The adapter file, for an adapter.
    #[must_use]
    pub fn adapter(&self) -> Option<&Path> {
        match &self.model {
            TrainedModel::Adapter(file) => Some(file),
            TrainedModel::Checkpoint { .. } => None,
        }
    }
}

/// What trains and serves.
pub trait Trainer: Send + Sync {
    /// The trainer's identity, part of every training stage's.
    fn identity(&self) -> String;

    /// Whether everything sent to the trainer stays on this machine: a
    /// trainer that runs in process, or whose every server is at a loopback
    /// address. Data under a data use agreement is never uploaded to one for
    /// which this is false.
    fn is_local(&self) -> bool;

    /// A variant's parameters as this trainer will train them: validated,
    /// with every default the trainer would apply written in, so a change of
    /// a default is a change of every stage identity it affects.
    ///
    /// # Errors
    /// The method or a parameter is refused.
    fn resolve(&self, method: &str, params: &Value) -> Result<Value, TrainError>;

    /// The records one optimizer step of `method` consumes under `params`
    /// (a budget in steps), what an epoch budget is divided by.
    ///
    /// # Errors
    /// The trainer cannot size a step, or a parameter is refused.
    fn records_per_step(&self, method: &str, params: &Value) -> Result<u64, TrainError> {
        let _ = (method, params);
        Err(TrainError(format!(
            "{} cannot state a budget in epochs; give steps",
            self.identity()
        )))
    }

    /// The length in the target's tokens of each line of a chat dataset.
    ///
    /// # Errors
    /// The target is unknown, or a line is refused.
    fn measure(&self, target: &ModelRef, lines: &[String]) -> Result<Vec<u64>, TrainError>;

    /// Each line's length in the target's tokens, with how many of them are
    /// context and how many supervised when the trainer counts them apart
    /// (absent when it does not).
    ///
    /// # Errors
    /// As [`Self::measure`].
    fn measure_tokens(
        &self,
        target: &ModelRef,
        lines: &[String],
    ) -> Result<Vec<TokenCount>, TrainError> {
        self.measure(target, lines).map(TokenCount::totals)
    }

    /// Each of `lines`, a chat record, as the trainer reads it for
    /// `target`, its tokenizer and chat template: its token counts, or why
    /// the trainer refused it. A trainer that cannot tell the records it
    /// refuses apart refuses them all with one reason.
    ///
    /// # Errors
    /// The check itself fails, or (for such a trainer) a record is refused.
    fn check_lines(
        &self,
        target: &ModelRef,
        lines: &[String],
    ) -> Result<Vec<Result<TokenCount, String>>, TrainError> {
        self.measure_tokens(target, lines)
            .map(|counts| counts.into_iter().map(Ok).collect())
    }

    /// Each of `lines`, a chat record, rendered by the trainer for `target`
    /// (as a run that keeps reasoning when `thinking`): its token counts and
    /// each example's runs of one loss-mask value, or why the trainer refused
    /// it.
    ///
    /// # Errors
    /// The trainer renders no records, or the check itself fails.
    fn render_lines(
        &self,
        target: &ModelRef,
        lines: &[String],
        thinking: bool,
    ) -> Result<Vec<Result<RenderedLine, String>>, TrainError> {
        let _ = (target, lines, thinking);
        Err(TrainError(format!(
            "{} renders no records with their chat template",
            self.identity()
        )))
    }

    /// What the trainer says of `request` before it is queued: every check
    /// its run makes before the first step, its datasets read as the run
    /// reads them, and nothing trained.
    ///
    /// # Errors
    /// The trainer checks no run before it is sent, or it refuses this one
    /// (a setting, or a record named by its dataset and line).
    fn validate(&self, request: &TrainRequest<'_>) -> Result<TrainCheck, TrainError> {
        let _ = request;
        Err(TrainError(format!(
            "{} checks no run before it is queued",
            self.identity()
        )))
    }

    /// Train one variant.
    ///
    /// # Errors
    /// The parameters are refused or the run failed.
    fn train(&self, request: &TrainRequest<'_>) -> Result<Trained, TrainError>;

    /// Serve `base` with `adapter` (or the base alone) and return the id the
    /// endpoint lists it under, once listed.
    ///
    /// # Errors
    /// The endpoint does not serve it.
    fn serve(&self, base: &ModelRef, adapter: Option<&Path>) -> Result<String, TrainError>;

    /// Whether the trainer's servers serve one adapter at a time: offering
    /// one withdraws the one offered before, so no two stages that serve a
    /// candidate may run at once.
    fn serves_one_adapter_at_a_time(&self) -> bool {
        false
    }

    /// What every brain server the trainer reaches says it is (its build,
    /// backend, record contract and devices), for the revision manifest of
    /// a stage it trains or evaluates; empty for a trainer that reaches
    /// none.
    ///
    /// # Errors
    /// A server could not be asked.
    fn served_revisions(&self) -> Result<Vec<splinter_core::revision::ServedRevision>, TrainError> {
        Ok(Vec::new())
    }

    /// The adapter an online run published under `digest` (a version's, as
    /// its learner named it), copied to `to`: a frozen copy of that version,
    /// to serve or to continue from.
    ///
    /// # Errors
    /// The trainer keeps no published adapters, or none under `digest`.
    fn published_adapter(&self, digest: &str, to: &Path) -> Result<(), TrainError> {
        let _ = (digest, to);
        Err(TrainError(format!(
            "{} keeps no published adapters",
            self.identity()
        )))
    }

    /// Start (or continue, under the same resume key) an online
    /// policy-gradient run that takes groups while it trains and serves every
    /// version it publishes.
    ///
    /// # Errors
    /// The trainer cannot train online, or the run is refused.
    fn stream(
        &self,
        request: &OnlineTrain<'_>,
    ) -> Result<Box<dyn crate::online::seams::StreamLearner>, TrainError> {
        let _ = request;
        Err(TrainError(format!(
            "{} cannot train online",
            self.identity()
        )))
    }

    /// Run one action of a served model as a job (`brain/train`'s
    /// `recognizer_train`, a detector's `eval`): its params as given, each
    /// `(param, file)` of `artifacts` published and the param set to the
    /// file's digest, the files the job publishes (a checkpoint) fetched into
    /// `out` by digest, each step frame to `on_frame`; returns the action's
    /// outputs.
    ///
    /// # Errors
    /// The trainer runs no served jobs, or the job was refused or failed.
    fn run_job(
        &self,
        model: &str,
        action: &str,
        params: &serde_json::Map<String, Value>,
        artifacts: &[(String, PathBuf)],
        out: &Path,
        on_frame: &mut dyn FnMut(&Value),
    ) -> Result<Value, TrainError> {
        let _ = (model, action, params, artifacts, out, on_frame);
        Err(TrainError(format!(
            "{} runs no served jobs",
            self.identity()
        )))
    }
}

pub use crate::online::seams::{OnlineTrain, PolicyStart};

pub use params::{FullParams, LoraParams, PolicyGradientParams};

/// brain, reached through its API.
pub struct BrainTrainer {
    endpoints: BrainEndpoints,
    /// The directory base names are read under (`<models>/<org>/<name>`);
    /// only the names reach brain.
    models: PathBuf,
}

impl BrainTrainer {
    /// A trainer over `endpoints`, which need an artifact store and a way
    /// to offer adapters (a directory or manifest the endpoint follows).
    #[must_use]
    pub fn new(endpoints: BrainEndpoints, models: PathBuf) -> Self {
        Self { endpoints, models }
    }

    fn base_dir(&self, base: &ModelRef) -> PathBuf {
        self.models.join(&base.model)
    }

    fn trained(
        params: &LoraParams,
        adapter: PathBuf,
        record: PathBuf,
        report: Value,
    ) -> Result<Trained, TrainError> {
        Ok(Trained {
            files: vec![adapter.clone(), record.clone()],
            model: TrainedModel::Adapter(adapter),
            params: serde_json::to_value(params).map_err(error)?,
            report,
            record: Some(record),
        })
    }

    /// The parameters of `request` as this trainer trains them.
    fn lora(&self, request: &TrainRequest<'_>) -> Result<LoraParams, TrainError> {
        let resolved = self.resolve(request.method, request.params)?;
        serde_json::from_value(resolved).map_err(|e| TrainError(format!("lora params: {e}")))
    }
}

fn error(e: impl ToString) -> TrainError {
    TrainError(e.to_string())
}

/// brain's refusal of a checked run in its own words: a check runs in a
/// directory of its own, which names nothing the caller knows.
fn refusal(e: PolicyError) -> TrainError {
    match e {
        PolicyError::Train { reason, .. } => TrainError(reason),
        other => TrainError(other.to_string()),
    }
}

impl Trainer for BrainTrainer {
    fn identity(&self) -> String {
        "brain served-train".into()
    }

    fn is_local(&self) -> bool {
        self.endpoints
            .urls()
            .iter()
            .all(|url| splinter_core::factory::execution::endpoint_is_local(url))
    }

    fn run_job(
        &self,
        model: &str,
        action: &str,
        params: &serde_json::Map<String, Value>,
        artifacts: &[(String, PathBuf)],
        out: &Path,
        on_frame: &mut dyn FnMut(&Value),
    ) -> Result<Value, TrainError> {
        let job = splinter_model::served_train::ServedJob {
            model,
            action,
            params,
            artifacts,
            out_dir: Some(out),
            cancel: None,
        };
        splinter_model::served_train::run_served_job(&self.endpoints, &job, on_frame)
            .map(|report| report.result)
            .map_err(|e| TrainError(format!("{model} {action}: {e}")))
    }

    fn serves_one_adapter_at_a_time(&self) -> bool {
        self.endpoints.offers_adapters()
    }

    fn served_revisions(&self) -> Result<Vec<splinter_core::revision::ServedRevision>, TrainError> {
        splinter_model::revision::served_revisions(&self.endpoints).map_err(error)
    }

    fn resolve(&self, method: &str, params: &Value) -> Result<Value, TrainError> {
        match method {
            LORA => {
                let mut lora: LoraParams = serde_json::from_value(params.clone())
                    .map_err(|e| TrainError(format!("lora params: {e}")))?;
                lora.alpha.get_or_insert(2.0 * lora.rank as f32);
                let precision = match &lora.base_precision {
                    Some(text) => text
                        .parse::<BasePrecision>()
                        .map_err(|e| TrainError(format!("lora params: base_precision: {e}")))?,
                    None => BasePrecision::default(),
                };
                lora.base_precision = Some(
                    serde_json::to_value(precision)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default(),
                );
                serde_json::to_value(&lora).map_err(error)
            }
            FULL => serde_json::to_value(full::params(params)?).map_err(error),
            other => Err(TrainError(format!(
                "brain trainer: method {other} is not supported here ({LORA}, {FULL})"
            ))),
        }
    }

    /// One record per micro-batch, `grad_accum` micro-batches a step on
    /// every data-parallel rank: brain's fine-tune draws one record a
    /// micro-batch, and each rank its own record of every round of ranks.
    fn records_per_step(&self, method: &str, params: &Value) -> Result<u64, TrainError> {
        // What a step consumes does not depend on how many steps run: the
        // budget asks before it has a step count.
        // The epochs are the factory's budget, not a parameter brain takes: they are dropped here.
        let mut sized = params.clone();
        if let Some(object) = sized.as_object_mut() {
            object.remove(crate::budget::EPOCHS);
        }
        if sized.get(crate::budget::STEPS).is_none() {
            sized[crate::budget::STEPS] = Value::from(1);
        }
        let resolved = self.resolve(method, &sized)?;
        let grad_accum = resolved[full::GRAD_ACCUM].as_u64().unwrap_or(0);
        if grad_accum == 0 {
            return Err(TrainError(format!(
                "{method} params: grad_accum must be at least 1"
            )));
        }
        Ok(grad_accum * u64::from(self.endpoints.train_span().ranks()))
    }

    fn measure(&self, target: &ModelRef, lines: &[String]) -> Result<Vec<u64>, TrainError> {
        self.measure_tokens(target, lines)
            .map(|counts| TokenCount::lengths(&counts))
    }

    fn measure_tokens(
        &self,
        target: &ModelRef,
        lines: &[String],
    ) -> Result<Vec<TokenCount>, TrainError> {
        measure::token_counts(&self.endpoints, target, lines)
    }

    fn check_lines(
        &self,
        target: &ModelRef,
        lines: &[String],
    ) -> Result<Vec<Result<TokenCount, String>>, TrainError> {
        measure::checked_lines(&self.endpoints, target, lines)
    }

    fn render_lines(
        &self,
        target: &ModelRef,
        lines: &[String],
        thinking: bool,
    ) -> Result<Vec<Result<RenderedLine, String>>, TrainError> {
        measure::rendered_lines(&self.endpoints, target, lines, thinking)
    }

    fn validate(&self, request: &TrainRequest<'_>) -> Result<TrainCheck, TrainError> {
        if request.method == FULL {
            return full::validate(self, request);
        }
        let params = self.lora(request)?;
        let model_dir = self.base_dir(request.base);
        let brain = &self.endpoints;
        match regimes::regime(request, &params, &model_dir)? {
            Regime::Supervised { tune, .. } => validate_fine_tune(brain, &tune),
            Regime::Preference(tune) => validate_preference(brain, &tune),
            Regime::Feedback { tune, .. } => validate_feedback(brain, &tune),
            Regime::PolicyGradient(tune) => validate_policy_gradient(brain, &tune),
        }
        .map_err(refusal)
    }

    fn train(&self, request: &TrainRequest<'_>) -> Result<Trained, TrainError> {
        if request.method == FULL {
            return full::train(self, request);
        }
        let params = self.lora(request)?;
        let model_dir = self.base_dir(request.base);
        let brain = &self.endpoints;
        let (adapter, record, report) = match regimes::regime(request, &params, &model_dir)? {
            Regime::Supervised {
                tune,
                monitoring_skipped,
                held_out_is_train,
            } => {
                let mut trained = fine_tune_served(brain, &tune).map_err(error)?;
                trained.curve.monitoring_skipped = monitoring_skipped;
                let report = serde_json::json!({
                    "records": trained.records, "block": trained.block,
                    "base_score": trained.base, "tuned_score": trained.tuned, "curve": trained.curve,
                    "held_out": if held_out_is_train { "train" } else { "validation" },
                    "adapter_sha256": trained.adapter_digest, "base_digest": trained.base_digest,
                });
                (trained.adapter, trained.training_record, report)
            }
            // Direct preference optimisation against the base as the frozen reference.
            Regime::Preference(tune) => {
                let trained = train_preference_served(brain, &tune).map_err(error)?;
                let report = serde_json::json!({
                    "regime": "preference", "records": trained.records, "block": trained.block,
                    "beta": trained.beta, "adapter_sha256": trained.adapter_digest,
                    "base_digest": trained.base_digest,
                });
                (trained.adapter, trained.training_record, report)
            }
            Regime::Feedback {
                tune,
                desirable,
                undesirable,
            } => {
                let trained = train_feedback_served(brain, &tune).map_err(error)?;
                let report = serde_json::json!({
                    "regime": "feedback", "records": trained.records, "summary": trained.summary,
                    "desirable": desirable, "undesirable": undesirable,
                    "adapter_sha256": trained.adapter_digest, "base_digest": trained.base_digest,
                });
                (trained.adapter, trained.training_record, report)
            }
            // On the advantages brain computes from each group's rewards.
            Regime::PolicyGradient(tune) => {
                let trained = train_policy_gradient_served(brain, &tune).map_err(error)?;
                let report = serde_json::json!({
                    "regime": "policy-gradient", "records": trained.records, "block": trained.block,
                    "statistics": trained.statistics, "adapter_sha256": trained.adapter_digest,
                    "base_digest": trained.base_digest,
                });
                (trained.adapter, trained.training_record, report)
            }
        };
        Self::trained(&params, adapter, record, report)
    }

    fn published_adapter(&self, digest: &str, to: &Path) -> Result<(), TrainError> {
        let store = self.endpoints.artifact_store().map_err(error)?;
        let parsed = if digest.contains(':') {
            splinter_core::digest::Digest::parse(digest)
        } else {
            splinter_core::digest::Digest::from_content_hex(digest)
        }
        .map_err(|e| TrainError(format!("adapter digest {digest}: {e}")))?;
        store.fetch(&parsed, to).map_err(error)
    }

    fn stream(
        &self,
        request: &OnlineTrain<'_>,
    ) -> Result<Box<dyn crate::online::seams::StreamLearner>, TrainError> {
        use splinter_model::served_train::{JobPlace, Publish, StreamDoc, StreamJob, StreamSpec};
        let store = self.endpoints.artifact_store().map_err(error)?.clone();
        let (publish, start_adapter, start_weights) = match request.policy {
            PolicyStart::Adapter(start) => (
                Publish::Adapter(request.publish.to_string()),
                start
                    .map(|adapter| {
                        store
                            .publish(adapter)
                            .map(|digest| serde_json::json!({ "digest": digest.hex() }))
                            .map_err(error)
                    })
                    .transpose()?,
                None,
            ),
            PolicyStart::Weights(start) => (
                Publish::Weights(request.publish.to_string()),
                None,
                start.map(|version| serde_json::json!({ "version": version })),
            ),
        };
        let spec = StreamSpec {
            base: request.base.model.clone(),
            params: request.params.clone(),
            resume_key: Some(request.resume_key.to_string()),
            checkpoint_every: request.checkpoint_every,
            stream: StreamDoc {
                publish,
                publish_every: request.publish_every,
                step_tokens: request.step_tokens,
                queue_tokens: request.queue_tokens,
                max_staleness: Some(request.max_staleness),
                max_steps: request.max_steps,
                top_k: request.top_k,
                retain_versions: request.retain_versions,
                start_adapter,
                start_weights,
            },
        };
        // A job a stopped controller left running holds the run: brain starts no other job of it meanwhile.
        match std::fs::read(request.job_place) {
            Ok(bytes) => {
                let left: JobPlace = serde_json::from_slice(&bytes)
                    .map_err(|e| TrainError(format!("{}: {e}", request.job_place.display())))?;
                StreamJob::cancel_left(&self.endpoints, &left).map_err(error)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(TrainError(format!("{}: {e}", request.job_place.display()))),
        }
        let mut job = StreamJob::start(&self.endpoints, &spec).map_err(error)?;
        let kept = request.job_place.with_extension("tmp");
        serde_json::to_vec(&job.job_place())
            .map_err(error)
            .and_then(|bytes| std::fs::write(&kept, bytes).map_err(error))
            .and_then(|()| std::fs::rename(&kept, request.job_place).map_err(error))?;
        // Rollouts are drawn from the published policy: none starts before the server serves it.
        job.await_served(POLICY_SERVED_WAIT).map_err(error)?;
        let progress =
            splinter_model::served_train::ProgressLog::open(request.progress_dir).map_err(error)?;
        Ok(Box::new(crate::online::brain::BrainLearner::new(
            job, store, progress,
        )))
    }

    fn serve(&self, base: &ModelRef, adapter: Option<&Path>) -> Result<String, TrainError> {
        let weights = LocalWeights {
            base: self.base_dir(base),
            adapter: adapter.map(Path::to_path_buf),
            context_tokens: None,
        };
        let ids = self.endpoints.locate(&weights).map_err(error)?;
        ids.into_iter()
            .next()
            .ok_or_else(|| TrainError("brain lists no endpoint".into()))
    }
}

/// The SHA-256 of a file, as candidates pin their artifacts.
///
/// # Errors
/// It cannot be read.
pub fn sha256(path: &Path) -> std::io::Result<Digest> {
    Digest::sha256_of_reader(std::fs::File::open(path)?)
}
