// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that train, calibrate and
// ask a time-to-event risk model through a shared model service, with the
// checkpoints moving by content, for its clients. If your team needs expertise
// in serving survival models to many callers at once, you can procure our
// services by sending an email to info@swedishembedded.com.

//! brain's timeline model, reached through its API.
//!
//! Training (`timeline_train`), the synthetic population
//! (`timeline_synthesize`), calibration (`timeline_calibrate`) and installing
//! a published checkpoint (`install_checkpoint`) are jobs of brain's training
//! service; a model they install is served as `local/<name>` and answers
//! `predict`, `eval` and `calibrate` like any served model. Nothing bulk goes
//! through the API: subjects and checkpoints move by digest through the
//! artifact store the service shares with the caller, and a checkpoint is a
//! directory of files that arrives and leaves as a manifest of their digests.
//!
//! A [`ServedTimeline`] is one such model: its name on the server and what
//! the caller knows about it (its outcome codes, the knots that bound the
//! horizons it can be asked about, whether it is calibrated). It answers at
//! the times it is asked for, never between them.

use std::collections::BTreeSet;
use std::path::Path;

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value as Json};
use splinter_core::digest::Digest;

use super::training::TimelineError;
use super::wire::{to_jsonl, Prediction, Subject, Support};
use crate::endpoint::BrainEndpoints;
use crate::error::PolicyError;
use crate::served_train::{self, JobTarget};

/// The file a checkpoint carries that tells the model store what it is.
pub const MODEL_MANIFEST: &str = "brain.manifest.json";
/// The format of the manifest a checkpoint is published under.
const CHECKPOINT_FORMAT: &str = "brain-checkpoint-manifest-v1";
/// Subjects asked of a served model in one call: the request body is bounded.
const CALL_SUBJECTS: usize = 400;
/// The support threshold of a call that wants every subject answered: a
/// subject beyond the training support is still assessed (`support`), not
/// withheld, so a score is taken on every subject it is asked of.
const NEVER_WITHHOLD: f64 = 1.0e300;
/// The event minimum of an `eval` call that wants only the likelihood: no
/// (code, horizon) reaches it, and none is computed.
const NO_METRICS: u64 = 1_000_000;

/// What a caller knows of a served timeline model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelShape {
    /// The outcome codes it predicts, in its order.
    pub codes: Vec<String>,
    /// The hazard knots; the last bounds every horizon it can be asked about.
    pub knots: Vec<f32>,
    /// Whether it carries a calibration.
    pub calibrated: bool,
}

/// One timeline model of a brain server's model store, and the server.
#[derive(Clone, Debug)]
pub struct ServedTimeline {
    brain: BrainEndpoints,
    id: String,
    shape: ModelShape,
    checkpoint: String,
}

/// The synthetic population's shift, as `timeline_synthesize` takes it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shift {
    /// Years added to every subject's entry age.
    pub age: f64,
    /// Added to the mean of the risk factor `x1`.
    pub x1: f64,
}

fn failed(what: &str, e: impl std::fmt::Display) -> TimelineError {
    TimelineError::Brain(format!("{what}: {e}"))
}

fn policy(what: &str) -> impl Fn(PolicyError) -> TimelineError + '_ {
    move |e| failed(what, e)
}

/// The report of the training-service job `action` run with `params`, on the
/// endpoint `pin` (what the job is about) picks first.
pub(super) fn run_job(
    brain: &BrainEndpoints,
    action: &str,
    pin: &[u8],
    params: &Json,
) -> Result<Json, TimelineError> {
    served_train::run_action_pinned(
        brain,
        Path::new("timeline"),
        pin,
        JobTarget::train(action),
        params,
        None,
        &mut |_| {},
    )
    .map_err(policy(action))
}

/// The text of `blob` of a call's reply.
fn blob_text(reply: &Json, blob: &str) -> Result<String, TimelineError> {
    let data = reply["blobs"][blob]["data"]
        .as_str()
        .ok_or_else(|| failed("a served reply", format!("no blob {blob:?}")))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|e| failed("a served reply", format!("blob {blob:?}: {e}")))?;
    String::from_utf8(bytes).map_err(|e| failed("a served reply", format!("blob {blob:?}: {e}")))
}

fn text_blob(text: &str) -> Json {
    json!({"media": "text", "data": base64::engine::general_purpose::STANDARD.encode(text)})
}

fn comma_list<T: std::fmt::Display>(values: &[T]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Draws `subjects` of the synthetic population whose hazards are known, shifted
/// as `shift` says, from `seed`: brain's `timeline_synthesize`, the same seed
/// drawing the same subjects.
pub fn synthesize(
    brain: &BrainEndpoints,
    subjects: usize,
    seed: u64,
    shift: Shift,
) -> Result<Vec<Subject>, TimelineError> {
    let params = json!({
        "subjects": subjects, "seed": seed, "shift_age": shift.age, "shift_x1": shift.x1,
    });
    let report = run_job(brain, "timeline_synthesize", &seed.to_le_bytes(), &params)?;
    let digest = report["dataset_digest"].as_str().ok_or_else(|| {
        failed(
            "timeline_synthesize",
            "the server has no artifact store to publish to",
        )
    })?;
    let digest = Digest::from_content_hex(digest).map_err(|e| failed("timeline_synthesize", e))?;
    let bytes = brain
        .artifact_store()
        .and_then(|s| s.read(&digest))
        .map_err(policy("timeline_synthesize"))?;
    let text = String::from_utf8(bytes).map_err(|e| failed("timeline_synthesize", e))?;
    super::wire::parse_jsonl(&text).map_err(|e| failed("timeline_synthesize", e))
}

/// Publishes `subjects` to the artifact store and returns the digest that names
/// them.
pub(super) fn publish_subjects(
    brain: &BrainEndpoints,
    subjects: &[Subject],
) -> Result<String, TimelineError> {
    let store = brain
        .artifact_store()
        .map_err(policy("the artifact store"))?;
    let digest = store
        .publish_bytes(to_jsonl(subjects)?.as_bytes())
        .map_err(policy("publishing subjects"))?;
    Ok(digest.hex().to_string())
}

/// A name for a model nothing else is called: letters, digits and `-` only.
pub(super) fn fresh_name(what: &str) -> String {
    format!("splinter-{what}-{:016x}", crate::seed::draw().value())
}

/// One file of a checkpoint a manifest lists.
#[derive(Deserialize)]
struct Listed {
    name: String,
}

/// The files the checkpoint under `manifest` lists, in name order.
fn listed_files(brain: &BrainEndpoints, manifest: &str) -> Result<Vec<String>, TimelineError> {
    let store = brain
        .artifact_store()
        .map_err(policy("the artifact store"))?;
    let digest =
        Digest::from_content_hex(manifest).map_err(|e| failed("a checkpoint manifest", e))?;
    let text = store
        .read(&digest)
        .map_err(policy("a checkpoint manifest"))?;
    #[derive(Deserialize)]
    struct Manifest {
        files: Vec<Listed>,
    }
    let manifest: Manifest =
        serde_json::from_slice(&text).map_err(|e| failed("a checkpoint manifest", e))?;
    let mut names: Vec<String> = manifest.files.into_iter().map(|f| f.name).collect();
    names.sort();
    Ok(names)
}

impl ServedTimeline {
    /// The model `id` the server serves, known to have `shape`, whose files
    /// are the checkpoint published under `checkpoint`.
    pub fn new(brain: &BrainEndpoints, id: String, shape: ModelShape, checkpoint: String) -> Self {
        Self {
            brain: brain.clone(),
            id,
            shape,
            checkpoint,
        }
    }

    /// The server this model is served by.
    #[must_use]
    pub fn brain(&self) -> &BrainEndpoints {
        &self.brain
    }

    /// Its name in the server's model store, `local/<name>`.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The manifest digest of its checkpoint in the artifact store.
    #[must_use]
    pub fn checkpoint(&self) -> &str {
        &self.checkpoint
    }

    /// The outcome codes it predicts.
    #[must_use]
    pub fn codes(&self) -> &[String] {
        &self.shape.codes
    }

    /// What the caller knows of it.
    #[must_use]
    pub fn shape(&self) -> &ModelShape {
        &self.shape
    }

    /// The last knot: no horizon past it can be asked about.
    #[must_use]
    pub fn last_knot(&self) -> f64 {
        self.shape.knots.last().copied().map_or(0.0, f64::from)
    }

    /// Whether it carries a calibration.
    #[must_use]
    pub fn is_calibrated(&self) -> bool {
        self.shape.calibrated
    }

    /// The same model with its calibration known to be what `calibrated` says.
    pub(super) fn with_calibrated(mut self, calibrated: bool) -> Self {
        self.shape.calibrated = calibrated;
        self
    }

    fn call(&self, action: &str, params: Json, blobs: Json) -> Result<Json, TimelineError> {
        let body = json!({"model": self.id, "action": action, "params": params, "blobs": blobs});
        served_train::call_action(&self.brain, self.id.as_bytes(), &body)
            .map_err(|e| failed(&format!("{} {action}", self.id), e))
    }

    /// The files of its checkpoint, fetched into the new directory `dir`, each
    /// checked against its digest, without the manifest the model store keeps
    /// to know it by (what a model is does not depend on the name it was
    /// installed under). Returns the names of the files, in order.
    pub fn fetch_files(&self, dir: &Path) -> Result<Vec<String>, TimelineError> {
        let store = self
            .brain
            .artifact_store()
            .map_err(policy("the artifact store"))?;
        store
            .fetch_checkpoint(&self.checkpoint, dir)
            .map_err(policy("fetching a checkpoint"))?;
        let manifest = dir.join(MODEL_MANIFEST);
        match std::fs::remove_file(&manifest) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(failed(
                    "fetching a checkpoint",
                    format!("{}: {e}", manifest.display()),
                ))
            }
        }
        Ok(listed_files(&self.brain, &self.checkpoint)?
            .into_iter()
            .filter(|n| n != MODEL_MANIFEST)
            .collect())
    }

    /// What it answers for `subjects` at `times` after their entries: one
    /// [`Prediction`] per subject, in order. Every subject is answered,
    /// support is reported, never withheld on.
    pub fn predict(
        &self,
        subjects: &[Subject],
        times: &[f64],
    ) -> Result<Vec<Prediction>, TimelineError> {
        let mut out = Vec::with_capacity(subjects.len());
        for chunk in subjects.chunks(CALL_SUBJECTS) {
            let params = json!({"times": comma_list(times), "max_ood_score": NEVER_WITHHOLD});
            let reply = self.call(
                "predict",
                params,
                json!({"subjects": text_blob(&to_jsonl(chunk)?)}),
            )?;
            let text = blob_text(&reply, "predictions")?;
            let lines: Vec<Json> = text
                .lines()
                .map(serde_json::from_str)
                .collect::<Result<_, _>>()
                .map_err(|e| failed(&self.id, format!("a prediction line: {e}")))?;
            if lines.len() != chunk.len() {
                return Err(failed(
                    &self.id,
                    format!("{} predictions for {} subjects", lines.len(), chunk.len()),
                ));
            }
            for (line, subject) in lines.iter().zip(chunk) {
                let p = Prediction::from_line(line, times)?.ok_or_else(|| {
                    failed(&self.id, format!("{} was withheld", subject.subject_id))
                })?;
                if p.subject_id != subject.subject_id {
                    return Err(failed(
                        &self.id,
                        format!(
                            "answered {} where {} was asked",
                            p.subject_id, subject.subject_id
                        ),
                    ));
                }
                out.push(p);
            }
        }
        Ok(out)
    }

    /// Where each of `subjects` stands against the training support.
    pub fn support(&self, subjects: &[Subject]) -> Result<Vec<Support>, TimelineError> {
        Ok(self
            .predict(subjects, &[self.last_knot()])?
            .into_iter()
            .map(|p| p.support)
            .collect())
    }

    /// A risk forecast for each patient history, as brain's `predict` writes
    /// it (one JSON object each), at `horizons` after each history's `as_of`.
    /// A history is in the update format (`as_of`, `calendar`, `events`); the
    /// server refuses what the format does not allow, naming the field.
    pub fn forecast(
        &self,
        histories: &[Json],
        horizons: &[f64],
    ) -> Result<Vec<Json>, TimelineError> {
        let mut text = String::new();
        for h in histories {
            text.push_str(&h.to_string());
            text.push('\n');
        }
        let reply = self.call(
            "predict",
            json!({"times": comma_list(horizons)}),
            json!({"history": text_blob(&text)}),
        )?;
        let forecasts = blob_text(&reply, "predictions")?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Json>, _>>()
            .map_err(|e| failed(&self.id, format!("a forecast line: {e}")))?;
        if forecasts.len() != histories.len() {
            return Err(failed(
                &self.id,
                format!(
                    "{} forecasts for {} histories",
                    forecasts.len(),
                    histories.len()
                ),
            ));
        }
        Ok(forecasts)
    }

    /// brain's judgement of the model on held-out `subjects`: per outcome and
    /// horizon Uno C, AUC, IPCW Brier, integrated Brier and calibration, and
    /// the event likelihood, both overall and of each subject
    /// ([`Evaluation::subjects_event_nll`], in the order of `subjects`). A
    /// (code, horizon) with fewer than `min_events` events is absent. The
    /// group bootstrap is not run: no caller reads its intervals.
    pub fn evaluate(
        &self,
        subjects: &[Subject],
        horizons: &[f64],
        min_events: usize,
    ) -> Result<Evaluation, TimelineError> {
        let evaluation = self.eval(subjects, horizons, min_events as u64, true)?;
        evaluation.check_subjects(&self.id, subjects)?;
        Ok(evaluation)
    }

    /// The weighted mean event negative log-likelihood of `subjects`.
    pub fn event_nll(&self, subjects: &[Subject]) -> Result<f64, TimelineError> {
        Ok(self
            .eval(subjects, &[self.last_knot()], NO_METRICS, false)?
            .event_nll)
    }

    fn eval(
        &self,
        subjects: &[Subject],
        horizons: &[f64],
        min_events: u64,
        per_subject: bool,
    ) -> Result<Evaluation, TimelineError> {
        let params = json!({
            "horizons": comma_list(horizons),
            "min_events": min_events,
            "per_subject": per_subject,
            "bootstrap": false,
        });
        let reply = self.call(
            "eval",
            params,
            json!({"dataset": text_blob(&to_jsonl(subjects)?)}),
        )?;
        serde_json::from_value(reply["outputs"].clone())
            .map_err(|e| failed(&self.id, format!("its evaluation: {e}")))
    }
}

/// brain's evaluation of a model on subjects, as `eval` reports it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Evaluation {
    /// Subjects evaluated.
    pub subjects: usize,
    /// The weighted mean event negative log-likelihood of the outcome codes.
    pub event_nll: f64,
    /// Metrics per (code, horizon) with enough events.
    pub results: Vec<HorizonMetrics>,
    /// Each subject's own event negative log-likelihood, in the order of the
    /// dataset; empty unless the call asked for it. Their weighted mean is
    /// `event_nll`.
    #[serde(default)]
    pub subjects_event_nll: Vec<SubjectNll>,
}

/// One subject's event negative log-likelihood, with the identities a caller
/// pairs two models' answers by.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SubjectNll {
    /// The subject's id.
    pub subject_id: String,
    /// The subject's group, if it has one.
    pub group_id: Option<String>,
    /// Its event negative log-likelihood.
    pub event_nll: f64,
}

impl Evaluation {
    /// Refuses an answer whose per-subject likelihoods are not for exactly
    /// `subjects`, in order: two models are compared subject by subject, so a
    /// shifted or short list must never be paired.
    fn check_subjects(&self, model: &str, subjects: &[Subject]) -> Result<(), TimelineError> {
        let paired = self.subjects_event_nll.len() == subjects.len()
            && self
                .subjects_event_nll
                .iter()
                .zip(subjects)
                .all(|(row, s)| row.subject_id == s.subject_id);
        if paired {
            Ok(())
        } else {
            Err(failed(
                model,
                format!(
                    "its evaluation answered {} subject likelihoods that are not those of the {} subjects asked, in order",
                    self.subjects_event_nll.len(),
                    subjects.len()
                ),
            ))
        }
    }

    /// The metrics of `code` at `horizon`, if reported.
    #[must_use]
    pub fn at(&self, code: &str, horizon: f64) -> Option<&HorizonMetrics> {
        self.results
            .iter()
            .find(|r| r.code == code && r.horizon == horizon)
    }
}

/// One outcome code at one horizon.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct HorizonMetrics {
    /// The outcome code.
    pub code: String,
    /// The horizon.
    pub horizon: f64,
    /// Subjects with an event of the code by the horizon.
    pub events: usize,
    /// Uno's concordance truncated at the horizon.
    pub uno_c: Option<f64>,
    /// The time-dependent AUC.
    pub auc: Option<f64>,
    /// The IPCW Brier score.
    pub brier: Option<f64>,
    /// The Brier score integrated over `(0, horizon]`.
    pub integrated_brier: Option<f64>,
    /// Calibration at the horizon.
    pub calibration: CalibrationMetrics,
}

/// Calibration of the risk by one horizon.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct CalibrationMetrics {
    /// Recalibration slope.
    pub slope: Option<f64>,
    /// Recalibration intercept.
    pub intercept: Option<f64>,
    /// The intercept with the slope fixed at one.
    pub intercept_in_the_large: Option<f64>,
    /// Observed over expected risk.
    pub observed_over_expected: Option<f64>,
    /// Weighted mean absolute gap between observed and expected.
    pub ece: Option<f64>,
}

/// Publishes the checkpoint directory `dir` to the artifact store as brain's
/// `install_checkpoint` reads it, with a model-store manifest naming the model
/// `local/<name>`, and returns the manifest's digest.
fn publish_checkpoint(
    brain: &BrainEndpoints,
    dir: &Path,
    name: &str,
) -> Result<String, TimelineError> {
    let store = brain
        .artifact_store()
        .map_err(policy("the artifact store"))?;
    let io =
        |path: &Path, e: std::io::Error| failed("a checkpoint", format!("{}: {e}", path.display()));
    let mut names: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| io(dir, e))? {
        let entry = entry.map_err(|e| io(dir, e))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().map_err(|e| io(dir, e))?.is_file() && name != MODEL_MANIFEST {
            names.push(name);
        }
    }
    names.sort();
    let mut listed = Vec::new();
    for file in &names {
        let digest = store
            .publish(&dir.join(file))
            .map_err(policy("publishing a checkpoint"))?;
        let bytes = std::fs::metadata(dir.join(file))
            .map_err(|e| io(&dir.join(file), e))?
            .len();
        listed.push(json!({"name": file, "digest": digest.hex(), "bytes": bytes}));
    }
    let manifest =
        json!({"id": format!("local/{name}"), "family": "horizon", "roles": {"weights": "."}});
    let manifest = manifest.to_string();
    let digest = store
        .publish_bytes(manifest.as_bytes())
        .map_err(policy("publishing a checkpoint"))?;
    listed.push(json!({"name": MODEL_MANIFEST, "digest": digest.hex(), "bytes": manifest.len()}));
    let manifest = json!({"format": CHECKPOINT_FORMAT, "files": listed});
    store
        .publish_bytes(manifest.to_string().as_bytes())
        .map(|d| d.hex().to_string())
        .map_err(policy("publishing a checkpoint"))
}

/// The name a checkpoint directory is installed under: the same files are
/// always the same model, so installing them again finds it.
fn content_name(dir: &Path) -> Result<String, TimelineError> {
    let mut lines = BTreeSet::new();
    for entry in std::fs::read_dir(dir)
        .map_err(|e| failed("a checkpoint", format!("{}: {e}", dir.display())))?
    {
        let entry = entry.map_err(|e| failed("a checkpoint", e))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == MODEL_MANIFEST || !entry.path().is_file() {
            continue;
        }
        let bytes = std::fs::read(entry.path())
            .map_err(|e| failed("a checkpoint", format!("{name}: {e}")))?;
        lines.insert(format!("{name}:{}\n", Digest::of(&bytes).hex()));
    }
    let listing: String = lines.into_iter().collect();
    Ok(format!(
        "splinter-timeline-{}",
        &Digest::of(listing.as_bytes()).hex()[..24]
    ))
}

/// Installs the checkpoint directory `dir` (what a candidate's file unpacks
/// to) in the server's model store and returns the model, known to have
/// `shape`. A directory with the same files is the same model: installing it
/// again is a no-op on the server.
pub fn install_directory(
    brain: &BrainEndpoints,
    dir: &Path,
    shape: ModelShape,
) -> Result<ServedTimeline, TimelineError> {
    let name = content_name(dir)?;
    let id = format!("local/{name}");
    let checkpoint = publish_checkpoint(brain, dir, &name)?;
    let params = json!({"checkpoint_digest": checkpoint, "install_as": name});
    run_job(brain, "install_checkpoint", name.as_bytes(), &params)?;
    Ok(ServedTimeline::new(brain, id, shape, checkpoint))
}
