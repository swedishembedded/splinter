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
use splinter_model::policy_gradient::PolicyGradientTune;
use splinter_model::served_train::{
    check_dataset, fine_tune_served, train_feedback_served, train_policy_gradient_served,
    train_preference_served, CheckSpec, DEFAULT_DPO_BETA,
};
use splinter_model::train::{BasePrecision, FeedbackTune, FineTune, PairLoss, PreferenceTune};
use splinter_model::LocalWeights;

use crate::recipe::ModelRef;

mod params;
use params::policy_gradient_options;

/// How long a new online run may take to serve its first version: brain loads the base (minutes for a large one
/// read from a network disk) before it publishes the policy rollouts are drawn from.
const POLICY_SERVED_WAIT: std::time::Duration = std::time::Duration::from_secs(900);

/// The fewest validation records a run stops early on. A loss over fewer moves
/// by more between evaluations than the improvement a patience waits for, so
/// the run would stop on noise; below it the validation records are watched
/// and the curve kept, and the run trains its whole budget.
pub const MIN_VALIDATION_FOR_PATIENCE: usize = 20;

/// What a supervised run watches of its validation records, as brain's job
/// is asked for it.
struct Monitoring {
    /// Steps between evaluations; 0 with no validation records, which
    /// brain evaluates nothing without.
    eval_every: u32,
    /// Evaluations without improvement before the run stops; 0 where there
    /// is nothing to evaluate (brain refuses a patience then) or too little
    /// to stop on ([`MIN_VALIDATION_FOR_PATIENCE`]).
    patience: u32,
    /// Why monitoring was asked for and not done in full.
    skipped: Option<String>,
}

impl Monitoring {
    fn of(params: &LoraParams, validation_records: usize) -> Self {
        if validation_records == 0 {
            return Self {
                eval_every: 0,
                patience: 0,
                skipped: (params.eval_every > 0 || params.patience > 0).then(|| {
                    "no validation records: nothing was evaluated during training and the \
                     last step is exported"
                        .to_owned()
                }),
            };
        }
        if params.patience > 0 && validation_records < MIN_VALIDATION_FOR_PATIENCE {
            return Self {
                eval_every: params.eval_every,
                patience: 0,
                skipped: Some(format!(
                    "early stopping is off: {validation_records} validation records are fewer \
                     than the {MIN_VALIDATION_FOR_PATIENCE} a patience stops on; the run \
                     trains its whole budget and exports its best evaluation"
                )),
            };
        }
        Self {
            eval_every: params.eval_every,
            patience: params.patience,
            skipped: None,
        }
    }
}

/// Why a trainer refused or failed.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct TrainError(pub String);

/// One variant to train.
#[derive(Clone, Debug)]
pub struct TrainRequest<'a> {
    /// The base model.
    pub base: &'a ModelRef,
    /// The method (`lora`).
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

/// What training produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Trained {
    /// The trained files, in `out`.
    pub files: Vec<PathBuf>,
    /// The adapter, for an adapter.
    pub adapter: Option<PathBuf>,
    /// The parameters as the trainer took them.
    pub params: Value,
    /// The trainer's report.
    pub report: Value,
    /// The training record among `files` (a JSON object), if the trainer
    /// writes one.
    pub record: Option<PathBuf>,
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

pub use params::{LoraParams, PolicyGradientParams};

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

    /// The held-out records of `request`: its validation file, else its
    /// training file when it held none out.
    fn held_out<'r>(request: &TrainRequest<'r>) -> &'r Path {
        let empty = std::fs::metadata(request.validation)
            .map(|m| m.len() == 0)
            .unwrap_or(true);
        if empty {
            request.train
        } else {
            request.validation
        }
    }

    fn precision(params: &LoraParams) -> Result<BasePrecision, TrainError> {
        match &params.base_precision {
            Some(text) => text
                .parse::<BasePrecision>()
                .map_err(|e| TrainError(format!("lora params: base_precision: {e}"))),
            None => Ok(BasePrecision::default()),
        }
    }

    fn trained(
        params: &LoraParams,
        adapter: PathBuf,
        record: PathBuf,
        report: Value,
    ) -> Result<Trained, TrainError> {
        Ok(Trained {
            files: vec![adapter.clone(), record.clone()],
            adapter: Some(adapter),
            params: serde_json::to_value(params).map_err(error)?,
            report,
            record: Some(record),
        })
    }

    /// Direct preference optimisation on the dataset's pairs, against the
    /// base as the frozen reference.
    fn preference(
        &self,
        request: &TrainRequest<'_>,
        params: &LoraParams,
    ) -> Result<Trained, TrainError> {
        let loss = params
            .loss
            .as_deref()
            .map(str::parse::<PairLoss>)
            .transpose()
            .map_err(TrainError)?
            .unwrap_or_default();
        let model_dir = self.base_dir(request.base);
        let trained = train_preference_served(
            &self.endpoints,
            &PreferenceTune {
                model_dir: &model_dir,
                train: request.train,
                held_out: Self::held_out(request),
                attempt_dir: request.out,
                steps: params.steps,
                rank: params.rank,
                alpha: params.alpha.unwrap_or(2.0 * params.rank as f32),
                beta: params.beta.unwrap_or(DEFAULT_DPO_BETA),
                nll_weight: params.nll_weight.unwrap_or(0.0),
                loss,
                gamma: params.gamma,
                grad_accum: params.grad_accum,
                learning_rate: params.learning_rate,
                seed: request.seed,
                continue_from: request.start,
                cancel: None,
            },
        )
        .map_err(error)?;
        let report = serde_json::json!({
            "regime": "preference", "records": trained.records, "block": trained.block,
            "beta": trained.beta, "adapter_sha256": trained.adapter_digest,
            "base_digest": trained.base_digest,
        });
        Self::trained(params, trained.adapter, trained.training_record, report)
    }

    /// KTO on the dataset's judged completions, the smaller class weighed
    /// up so both weigh the same in all.
    fn feedback(
        &self,
        request: &TrainRequest<'_>,
        params: &LoraParams,
    ) -> Result<Trained, TrainError> {
        let text = std::fs::read_to_string(request.train).map_err(error)?;
        let (mut desirable, mut undesirable) = (0usize, 0usize);
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let record: Value = serde_json::from_str(line).map_err(error)?;
            match record.get("desirable").and_then(Value::as_bool) {
                Some(true) => desirable += 1,
                Some(false) => undesirable += 1,
                None => {
                    return Err(TrainError(
                        "a feedback record says not whether it is desirable".into(),
                    ))
                }
            }
        }
        let balance = splinter_data::FeedbackBalance::of(desirable, undesirable);
        let model_dir = self.base_dir(request.base);
        let trained = train_feedback_served(
            &self.endpoints,
            &FeedbackTune {
                model_dir: &model_dir,
                train: request.train,
                attempt_dir: request.out,
                steps: params.steps,
                rank: params.rank,
                alpha: params.alpha.unwrap_or(2.0 * params.rank as f32),
                beta: None,
                desirable_weight: balance.desirable_weight as f32,
                undesirable_weight: balance.undesirable_weight as f32,
                grad_accum: params.grad_accum,
                learning_rate: params.learning_rate,
                seed: request.seed,
                continue_from: request.start,
                cancel: None,
            },
        )
        .map_err(error)?;
        let report = serde_json::json!({
            "regime": "feedback", "records": trained.records, "summary": trained.summary,
            "desirable": desirable, "undesirable": undesirable,
            "adapter_sha256": trained.adapter_digest, "base_digest": trained.base_digest,
        });
        Self::trained(params, trained.adapter, trained.training_record, report)
    }

    /// The clipped policy gradient on the dataset's rollout records, on the
    /// advantages brain computes from each group's rewards.
    fn policy_gradient(
        &self,
        request: &TrainRequest<'_>,
        params: &LoraParams,
    ) -> Result<Trained, TrainError> {
        let model_dir = self.base_dir(request.base);
        let trained = train_policy_gradient_served(
            &self.endpoints,
            &PolicyGradientTune {
                model_dir: &model_dir,
                train: request.train,
                attempt_dir: request.out,
                steps: params.steps,
                rank: params.rank,
                alpha: params.alpha.unwrap_or(2.0 * params.rank as f32),
                weight_decay: params.weight_decay,
                grad_accum: params.grad_accum,
                continue_from: request.start,
                cancel: None,
                base: Self::precision(params)?,
                learning_rate: params.learning_rate,
                seed: request.seed,
                max_block: params.max_block,
                thinking: request.thinking,
                pack_answers: true,
                options: policy_gradient_options(params)?,
            },
        )
        .map_err(error)?;
        let report = serde_json::json!({
            "regime": "policy-gradient", "records": trained.records, "block": trained.block,
            "statistics": trained.statistics, "adapter_sha256": trained.adapter_digest,
            "base_digest": trained.base_digest,
        });
        Self::trained(params, trained.adapter, trained.training_record, report)
    }
}

fn error(e: impl ToString) -> TrainError {
    TrainError(e.to_string())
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
        if method != "lora" {
            return Err(TrainError(format!(
                "brain trainer: method {method} is not supported here (lora)"
            )));
        }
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
        let lora: LoraParams = serde_json::from_value(resolved)
            .map_err(|e| TrainError(format!("lora params: {e}")))?;
        if lora.grad_accum == 0 {
            return Err(TrainError(
                "lora params: grad_accum must be at least 1".into(),
            ));
        }
        Ok(u64::from(lora.grad_accum) * u64::from(self.endpoints.train_span().ranks()))
    }

    fn measure(&self, target: &ModelRef, lines: &[String]) -> Result<Vec<u64>, TrainError> {
        let dir = tempfile::tempdir().map_err(error)?;
        let path = dir.path().join("measure.jsonl");
        std::fs::write(&path, lines.join("\n")).map_err(error)?;
        let report = check_dataset(
            &self.endpoints,
            &path,
            &CheckSpec::chat(&target.model, false, true),
        )
        .map_err(error)?;
        // Brain numbers the file's lines from 1; record `i` is line `i + 1`.
        (0..lines.len())
            .map(|record| {
                report
                    .tokens_at(record + 1)
                    .map(|t| t as u64)
                    .ok_or_else(|| {
                        let line = record + 1;
                        TrainError(match report.refused.iter().find(|r| r.line == line) {
                            Some(refusal) => {
                                format!("brain refused record {record}: {}", refusal.error)
                            }
                            None => format!("brain gave no length for record {record}"),
                        })
                    })
            })
            .collect()
    }

    fn train(&self, request: &TrainRequest<'_>) -> Result<Trained, TrainError> {
        let resolved = self.resolve(request.method, request.params)?;
        let params: LoraParams = serde_json::from_value(resolved)
            .map_err(|e| TrainError(format!("lora params: {e}")))?;
        if !request.replay.is_empty() && request.objective != "sft" {
            return Err(TrainError(format!(
                "brain trainer: replay rehearses chat records; a {} dataset trains without it{}",
                request.objective,
                if request.objective == "cpt" {
                    " (a run trains one kind of record, and a text is not a conversation)"
                } else {
                    ""
                }
            )));
        }
        match request.objective {
            // Continued pretraining trains by the supervised regime: brain's
            // trainer reads a dataset of raw-text records as it reads chat.
            "sft" | "cpt" => {}
            "preference" => return self.preference(request, &params),
            "feedback" => return self.feedback(request, &params),
            // Self-distillation records are rollout records with a teacher
            // context, trained by the same objective.
            "policy-gradient" | "distill" => return self.policy_gradient(request, &params),
            other => {
                return Err(TrainError(format!(
                    "brain trainer: a {other} dataset has no LoRA regime here"
                )))
            }
        }
        let validation_records = std::fs::read_to_string(request.validation)
            .map(|text| text.lines().filter(|line| !line.trim().is_empty()).count())
            .map_err(|e| {
                TrainError(format!(
                    "brain trainer: cannot read the validation records {}: {e}",
                    request.validation.display()
                ))
            })?;
        let validation_empty = validation_records == 0;
        let held_out = if validation_empty {
            request.train
        } else {
            request.validation
        };
        let monitoring = Monitoring::of(&params, validation_records);
        let model_dir = self.base_dir(request.base);
        let tune = FineTune {
            model_dir: &model_dir,
            train: request.train,
            held_out,
            held_out_text: None,
            // The validation records are what the best step is chosen on
            // (and what the held-out scores are read over).
            monitor: (params.eval_every > 0 && !validation_empty).then_some(request.validation),
            eval_every: monitoring.eval_every,
            patience: monitoring.patience,
            attempt_dir: request.out,
            steps: params.steps,
            rank: params.rank,
            alpha: params.alpha.unwrap_or(2.0 * params.rank as f32),
            replay: request.replay,
            replay_share: request.replay_share,
            weighted_replay: &[],
            grad_accum: params.grad_accum,
            // A named start is continued here as in every other regime: the
            // stage's identity already names it.
            continue_from: request.start,
            cancel: None,
            base: match &params.base_precision {
                Some(text) => text
                    .parse::<BasePrecision>()
                    .map_err(|e| TrainError(format!("lora params: base_precision: {e}")))?,
                None => BasePrecision::default(),
            },
            learning_rate: params.learning_rate,
            weight_decay: params.weight_decay,
            seed: request.seed,
            max_block: params.max_block,
            thinking: request.thinking,
            pack_answers: true,
            on_step: None,
            keep_evaluations: None,
            resume_key: Some(request.resume_key),
        };
        let mut trained = fine_tune_served(&self.endpoints, &tune).map_err(error)?;
        trained.curve.monitoring_skipped = monitoring.skipped;
        let report = serde_json::json!({
            "records": trained.records, "block": trained.block,
            "base_score": trained.base, "tuned_score": trained.tuned, "curve": trained.curve,
            "held_out": if validation_empty { "train" } else { "validation" },
            "adapter_sha256": trained.adapter_digest, "base_digest": trained.base_digest,
        });
        Ok(Trained {
            files: vec![trained.adapter.clone(), trained.training_record.clone()],
            adapter: Some(trained.adapter),
            params: serde_json::to_value(&params).map_err(error)?,
            report,
            record: Some(trained.training_record),
        })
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
