// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training of time-to-event risk
// models on longitudinal records, for its clients. If your team needs
// expertise in training risk models whose configuration, data membership and
// seed can be audited, you can procure our services by sending an email to
// info@swedishembedded.com.

//! One training run of brain's timeline model, as a value.
//!
//! [`TimelineTraining`] is everything a run is told apart from its data: the
//! outcome codes and which of them are absorbing, the hazard knots (derived
//! from the training outcome times when the request gives none, so the
//! configuration that was actually trained is a recorded value, never an
//! implicit default), the optional next-event group, forecast head and visit
//! state, the schedule and the seed. [`train_timeline`] asks brain's training
//! service to fit the model on the training subjects only (the vocabulary and
//! the value normalisation are fitted inside brain on exactly the slice it is
//! handed) and to stop early on the held-out subjects' event likelihood; the
//! model comes back installed in the service's model store. No training
//! algorithm is here.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as Json};
use splinter_core::digest::{canonical_json, Digest};

use super::served::{fresh_name, publish_subjects, run_job, ModelShape, ServedTimeline};
use super::wire::{observed, Subject};
use crate::endpoint::BrainEndpoints;
use crate::error::PolicyError;

/// Optimiser steps at most, when the request names no count: the service's own default.
pub const DEFAULT_STEPS: u32 = 4000;
/// Subjects per batch: the service's own default.
pub const DEFAULT_BATCH: u32 = 256;
/// Peak learning rate: the service's own default.
pub const DEFAULT_LR: f32 = 1e-3;
/// Held-out evaluations without improvement before training stops: the service's own default.
pub const DEFAULT_PATIENCE: u32 = 8;
/// Steps between held-out evaluations: the service's own default.
pub const DEFAULT_EVAL_INTERVAL: u32 = 100;
/// Share of numeric values hidden for the value objective: the service's own default.
pub const DEFAULT_MASK_RATE: f64 = 0.3;
/// Every how-many-th block of a hybrid stack is full attention: the only period the service trains.
pub const HYBRID_PERIOD: u32 = 4;

/// Hazard pieces a derived knot grid has when the request names no count.
pub const DEFAULT_PIECES: usize = 8;
/// The widest ratio between the last knot and the first nonzero one: a day
/// against a few decades, so a piece is never narrower than a dataset can
/// resolve.
pub const MAX_KNOT_SPAN: f64 = 5000.0;
/// The share of outcome times the first knot is drawn from.
const FIRST_KNOT_QUANTILE: f64 = 0.01;
/// The fewest positive outcome times a knot grid can be derived from.
pub const MIN_TIMES_FOR_KNOTS: usize = 10;

/// Why a timeline run could not be set up or trained.
#[derive(Debug, thiserror::Error)]
pub enum TimelineError {
    /// The request is not one a run can be made from.
    #[error("timeline training request: {0}")]
    Request(String),
    /// brain refused or failed the run.
    #[error("brain timeline model: {0}")]
    Brain(String),
    /// A file could not be read or written.
    #[error("{path}: {reason}")]
    Io {
        /// The file or directory.
        path: std::path::PathBuf,
        /// What failed.
        reason: String,
    },
}

impl From<PolicyError> for TimelineError {
    fn from(e: PolicyError) -> Self {
        Self::Brain(e.to_string())
    }
}

/// What mixes the visit sequence in each block of a stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mixer {
    /// Every block is full attention over the visits.
    Attention,
    /// Every block is a Gated DeltaNet.
    GatedDeltaNet,
    /// Gated DeltaNet blocks with a full-attention block every [`HYBRID_PERIOD`] blocks.
    Hybrid,
}

impl Mixer {
    fn name(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::GatedDeltaNet => "gated-delta-net",
            Self::Hybrid => "hybrid",
        }
    }
}

/// The shape of a stack of residual blocks over the visit sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackConfig {
    /// How the blocks mix the visit sequence.
    pub mixer: Mixer,
    /// The number of blocks.
    pub blocks: u32,
    /// With [`Mixer::Hybrid`]: every this-many-th block is full attention.
    #[serde(default = "hybrid_period")]
    pub hybrid_period: u32,
}

fn hybrid_period() -> u32 {
    HYBRID_PERIOD
}

impl StackConfig {
    /// `blocks` blocks mixing as `mixer`, with the default hybrid period.
    #[must_use]
    pub fn new(mixer: Mixer, blocks: u32) -> Self {
        Self {
            mixer,
            blocks,
            hybrid_period: HYBRID_PERIOD,
        }
    }
}

/// What carries a subject's visits to the prediction time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backbone {
    /// A per-channel state that reverts towards the population over the elapsed time.
    #[default]
    State,
    /// One layer of attention from a query token at the prediction time over the visits.
    Attention,
    /// A stack of residual blocks over the visit sequence.
    Stack(StackConfig),
}

/// A group of events modelled for which comes first after the prediction
/// time: a self-supervised signal on every history.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NextEvents {
    /// The event codes in the group.
    pub codes: Vec<String>,
    /// Its weight against the outcome codes.
    pub weight: f32,
}

/// The encoder's sizes and the weight of its masked-value objective; each one
/// left `None` is the model's own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EncoderSize {
    /// Width of the encoder.
    pub d_model: Option<u32>,
    /// Encoder layers.
    pub layers: Option<u32>,
    /// Attention heads; `d_model` is a multiple of them.
    pub heads: Option<u32>,
    /// Width of the feed-forward layers.
    pub d_ff: Option<u32>,
    /// Rank of the hazard head.
    pub rank: Option<u32>,
    /// Bins a numeric value is read in.
    pub value_bins: Option<u32>,
    /// Bins an observation's time is read in.
    pub time_bins: Option<u32>,
    /// Weight of the value objective against the event objective.
    pub value_weight: Option<f32>,
}

impl EncoderSize {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// What one training run is told, apart from its data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelineTraining {
    /// The outcome codes predicted, in the model's order.
    pub codes: Vec<String>,
    /// Which of them end follow-up for all of them.
    pub absorbing: Vec<String>,
    /// Hazard piece boundaries over time since prediction, starting at 0;
    /// derived from the training outcome times when `None` (see
    /// [`derive_knots`]). A resolved configuration always names them.
    pub knots: Option<Vec<f32>>,
    /// The next-event group, if any.
    pub next_events: Option<NextEvents>,
    /// A forecast head on up to this many future measurements per subject,
    /// weighted as given.
    pub forecasts: Option<(u32, f32)>,
    /// Carry a continuous-time state over this many visits.
    pub visits: Option<u32>,
    /// What carries the visits to the prediction time.
    pub backbone: Option<Backbone>,
    /// Train the additive proportional-hazards baseline instead of the set
    /// encoder: the age-and-covariates reference a candidate is compared to.
    pub additive: bool,
    /// The encoder's sizes; the model's own unless named.
    #[serde(default, skip_serializing_if = "EncoderSize::is_default")]
    pub encoder: EncoderSize,
    /// Tokens per subject, including the summary token; brain's default
    /// when `None`.
    pub max_tokens: Option<u32>,
    /// Seed of the initial weights, the batches and the masks.
    pub seed: u64,
    /// Optimiser steps at most.
    pub steps: u32,
    /// Subjects per batch.
    pub batch: u32,
    /// Peak learning rate.
    pub lr: f32,
    /// Held-out evaluations without improvement before training stops.
    pub patience: u32,
    /// Steps between held-out evaluations.
    pub eval_interval: u32,
    /// Share of numeric values hidden for the value objective.
    pub mask_rate: f64,
}

impl TimelineTraining {
    /// A run predicting `codes`, `absorbing` of them ending follow-up, with
    /// brain's schedule and the caller's `seed` for the weights, the batches
    /// and the masks.
    pub fn new<C: Into<String>, A: Into<String>>(
        codes: impl IntoIterator<Item = C>,
        absorbing: impl IntoIterator<Item = A>,
        seed: u64,
    ) -> Self {
        Self {
            codes: codes.into_iter().map(Into::into).collect(),
            absorbing: absorbing.into_iter().map(Into::into).collect(),
            knots: None,
            next_events: None,
            forecasts: None,
            visits: None,
            backbone: None,
            additive: false,
            encoder: EncoderSize::default(),
            max_tokens: None,
            seed,
            steps: DEFAULT_STEPS,
            batch: DEFAULT_BATCH,
            lr: DEFAULT_LR,
            patience: DEFAULT_PATIENCE,
            eval_interval: DEFAULT_EVAL_INTERVAL,
            mask_rate: DEFAULT_MASK_RATE,
        }
    }

    /// The same run with its knots fixed: the explicit ones when the request
    /// gave them, else [`derive_knots`] over the training subjects.
    pub fn resolve(&self, train: &[Subject]) -> Result<Self, TimelineError> {
        let mut resolved = self.clone();
        if resolved.knots.is_none() {
            resolved.knots = Some(derive_knots(train, &self.codes, DEFAULT_PIECES)?);
        }
        Ok(resolved)
    }

    /// The address of the canonical form of this configuration: what a
    /// release records as the training configuration it was made under.
    pub fn digest(&self) -> Result<Digest, TimelineError> {
        canonical_json(self)
            .map(|bytes| Digest::of(&bytes))
            .map_err(|e| {
                TimelineError::Request(format!("the configuration has no canonical form: {e}"))
            })
    }

    /// The parameters of the service's `timeline_train` action for this run,
    /// with the datasets named by digest. Every choice is stated: nothing is
    /// left to the service's default.
    fn job_params(&self, dataset_digest: &str, held_out_digest: &str, install_as: &str) -> Json {
        let mut params = json!({
            "dataset_digest": dataset_digest,
            "held_out_digest": held_out_digest,
            "install_as": install_as,
            "codes": self.codes.join(","),
            "absorbing": self.absorbing.join(","),
            "additive": self.additive,
            "batch": self.batch,
            "steps": self.steps,
            "lr": f64::from(self.lr),
            "patience": self.patience,
            "eval_interval": self.eval_interval,
            "mask_rate": self.mask_rate,
            "seed": self.seed,
        });
        let mut set = |name: &str, value: Json| params[name] = value;
        if let Some(knots) = &self.knots {
            let knots: Vec<f64> = knots.iter().copied().map(f64::from).collect();
            set(
                "knots",
                json!(knots
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")),
            );
        }
        if let Some(n) = self.max_tokens {
            set("max_tokens", json!(n));
        }
        let e = &self.encoder;
        for (name, value) in [
            ("d_model", e.d_model),
            ("layers", e.layers),
            ("heads", e.heads),
            ("d_ff", e.d_ff),
            ("rank", e.rank),
            ("value_bins", e.value_bins),
            ("time_bins", e.time_bins),
        ] {
            if let Some(n) = value {
                set(name, json!(n));
            }
        }
        if let Some(weight) = e.value_weight {
            set("value_weight", json!(f64::from(weight)));
        }
        if let Some(group) = &self.next_events {
            set("next_events", json!(group.codes.join(",")));
            set("next_weight", json!(f64::from(group.weight)));
        }
        if let Some((per_subject, weight)) = self.forecasts {
            set("forecasts", json!(per_subject));
            set("forecast_weight", json!(f64::from(weight)));
        }
        if let Some(visits) = self.visits {
            set("visits", json!(visits));
        }
        match self.backbone {
            Some(Backbone::State) => set("backbone", json!("state")),
            Some(Backbone::Attention) => set("backbone", json!("attention")),
            Some(Backbone::Stack(stack)) => {
                set("mixer", json!(stack.mixer.name()));
                set("blocks", json!(stack.blocks));
            }
            None => {}
        }
        params
    }

    fn check(&self) -> Result<(), TimelineError> {
        let bad = |why: String| Err(TimelineError::Request(why));
        if self.codes.is_empty() {
            return bad("no outcome code is named".into());
        }
        if let Some(code) = self.absorbing.iter().find(|a| !self.codes.contains(a)) {
            return bad(format!(
                "absorbing code {code:?} is not one of the outcome codes {:?}",
                self.codes
            ));
        }
        if self.steps == 0 || self.batch == 0 {
            return bad(format!(
                "steps ({}) and batch ({}) must both be positive",
                self.steps, self.batch
            ));
        }
        if !(0.0..=1.0).contains(&self.mask_rate) {
            return bad(format!("mask_rate {} is outside [0, 1]", self.mask_rate));
        }
        if let Some(code) = self
            .codes
            .iter()
            .chain(&self.absorbing)
            .chain(self.next_events.iter().flat_map(|g| &g.codes))
            .find(|c| c.contains(','))
        {
            return bad(format!(
                "code {code:?} holds a comma, which separates codes in the request"
            ));
        }
        if let Some(Backbone::Stack(stack)) = self.backbone {
            if stack.hybrid_period != HYBRID_PERIOD {
                return bad(format!(
                    "the service trains a hybrid stack with attention every {HYBRID_PERIOD} blocks, not {}",
                    stack.hybrid_period
                ));
            }
        }
        Ok(())
    }
}

/// The hazard knots for a training set: 0, then `pieces` boundaries spaced
/// geometrically from a low quantile of the observed outcome times (time to
/// the first outcome or to the end of follow-up) to the longest of them, so a
/// dataset of days and a dataset of decades both get pieces where its events
/// are. The first boundary is never closer to zero than `1 / MAX_KNOT_SPAN`
/// of the last, and the last is the longest follow-up seen: the model says
/// nothing beyond what the training data observed.
pub fn derive_knots(
    train: &[Subject],
    codes: &[String],
    pieces: usize,
) -> Result<Vec<f32>, TimelineError> {
    if pieces < 2 {
        return Err(TimelineError::Request(format!(
            "{pieces} hazard piece(s): at least 2 are needed"
        )));
    }
    let names: Vec<&str> = codes.iter().map(String::as_str).collect();
    let mut times: Vec<f64> = observed(train, &names)
        .into_iter()
        .map(|o| o.time)
        .filter(|t| t.is_finite() && *t > 0.0)
        .collect();
    if times.len() < MIN_TIMES_FOR_KNOTS {
        return Err(TimelineError::Request(format!(
            "{} subject(s) have a positive follow-up time; at least {MIN_TIMES_FOR_KNOTS} are \
             needed to derive hazard knots (name them in the request instead)",
            times.len()
        )));
    }
    times.sort_by(f64::total_cmp);
    let last = times[times.len() - 1];
    let quantile =
        splinter_core::quantile::nearest_rank(&times, FIRST_KNOT_QUANTILE).unwrap_or(last);
    let first = quantile.max(last / MAX_KNOT_SPAN);
    if first >= last {
        return Err(TimelineError::Request(format!(
            "every follow-up time is about {last}: there is no spread to place {pieces} pieces on"
        )));
    }
    let ratio = (last / first).powf(1.0 / (pieces - 1) as f64);
    let mut knots = vec![0.0f32];
    for i in 0..pieces {
        let knot = if i + 1 == pieces {
            last
        } else {
            first * ratio.powi(i as i32)
        };
        knots.push(knot as f32);
    }
    if knots.windows(2).any(|w| w[1] <= w[0]) {
        return Err(TimelineError::Request(format!(
            "derived knots {knots:?} do not increase"
        )));
    }
    Ok(knots)
}

/// What training did, as brain's service reports it for the model it kept.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct TimelineReport {
    /// Optimiser steps run.
    pub steps: u32,
    /// Training loss before the first step.
    pub initial_loss: f32,
    /// Training loss at the last step.
    pub final_loss: Option<f32>,
    /// Weighted event negative log-likelihood on the early-stopping units.
    pub held_out_event_nll: f32,
    /// Trainable parameters.
    pub parameters: usize,
    /// Known tokens dropped because a subject had too many.
    pub truncated_tokens: usize,
}

/// A trained model and what training did.
pub struct TrainedTimeline {
    /// The model kept (the best on the held-out likelihood), installed in the
    /// service's model store.
    pub model: ServedTimeline,
    /// brain's report of the run.
    pub report: TimelineReport,
    /// The configuration that was trained, with its knots fixed.
    pub config: TimelineTraining,
}

/// Trains one model on brain's training service: the configuration is
/// resolved on `train` (knots), the vocabulary and normalisation are fitted by
/// brain on `train` alone, and early stopping reads `held_out`. Refused when
/// either is empty, when the two share a subject, or when the configuration
/// is not one a run can be made from.
pub fn train_timeline(
    brain: &BrainEndpoints,
    train: &[Subject],
    held_out: &[Subject],
    config: &TimelineTraining,
) -> Result<TrainedTimeline, TimelineError> {
    config.check()?;
    if train.is_empty() || held_out.is_empty() {
        return Err(TimelineError::Request(
            "training and held-out subjects are both required".into(),
        ));
    }
    let shared: Vec<&str> = {
        let ids: std::collections::HashSet<&str> =
            train.iter().map(|s| s.subject_id.as_str()).collect();
        held_out
            .iter()
            .map(|s| s.subject_id.as_str())
            .filter(|id| ids.contains(id))
            .collect()
    };
    if !shared.is_empty() {
        return Err(TimelineError::Request(format!(
            "{} subject(s) are in both the training and the early-stopping set (e.g. {:?})",
            shared.len(),
            shared[0]
        )));
    }
    let config = config.resolve(train)?;
    let name = fresh_name("timeline");
    let params = config.job_params(
        &publish_subjects(brain, train)?,
        &publish_subjects(brain, held_out)?,
        &name,
    );
    let report = run_job(brain, "timeline_train", &config.seed.to_le_bytes(), &params)?;
    let member = report["members"]
        .get(0)
        .ok_or_else(|| TimelineError::Brain("timeline_train reported no model".into()))?;
    let shape = ModelShape {
        codes: config.codes.clone(),
        knots: config.knots.clone().unwrap_or_default(),
        calibrated: false,
    };
    let checkpoint = report["checkpoint_digest"]
        .as_str()
        .ok_or_else(|| TimelineError::Brain("timeline_train published no checkpoint".into()))?;
    Ok(TrainedTimeline {
        model: ServedTimeline::new(
            brain,
            format!("local/{name}"),
            shape,
            checkpoint.to_string(),
        ),
        report: serde_json::from_value(member.clone())
            .map_err(|e| TimelineError::Brain(format!("timeline_train's report: {e}")))?,
        config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::wire::AtRisk;

    /// Subjects followed for 0.1 to 12 time units from an entry at 50, every
    /// third ending in an outcome: enough spread for a knot grid.
    fn subjects(n: usize) -> Vec<Subject> {
        (0..n)
            .map(|i| {
                let follow = 0.1 + 11.9 * (((i * 7919) % 1000) as f64 / 999.0);
                Subject {
                    subject_id: format!("s{i}"),
                    group_id: None,
                    weight: 1.0,
                    source: "test".into(),
                    entry: 50.0,
                    calendar_at_entry: 2000.0,
                    observations: Vec::new(),
                    events: if i % 3 == 0 {
                        vec![crate::timeline::wire::Event {
                            t: 50.0 + follow,
                            code: "death:a".into(),
                        }]
                    } else {
                        Vec::new()
                    },
                    at_risk: vec![AtRisk {
                        code: "*".into(),
                        from: 50.0,
                        to: 50.0 + follow,
                    }],
                }
            })
            .collect()
    }

    fn unreachable_brain() -> BrainEndpoints {
        BrainEndpoints::new(vec!["http://127.0.0.1:9/v1".into()], "key").unwrap()
    }

    #[test]
    fn derived_knots_start_at_zero_end_at_the_longest_follow_up_and_are_log_spaced() {
        let train = subjects(400);
        let codes = vec!["death:a".to_string()];
        let knots = derive_knots(&train, &codes, 6).unwrap();
        assert_eq!(knots.len(), 7);
        assert_eq!(knots[0], 0.0);
        let longest = train
            .iter()
            .map(|s| s.at_risk[0].to - s.entry)
            .fold(0.0f64, f64::max);
        assert!(
            (f64::from(knots[6]) - longest).abs() < 1e-3,
            "{knots:?} vs {longest}"
        );
        let ratios: Vec<f32> = knots[1..].windows(2).map(|w| w[1] / w[0]).collect();
        for r in &ratios[..ratios.len() - 1] {
            assert!((r - ratios[0]).abs() < 1e-3 * ratios[0], "{ratios:?}");
        }
        assert!(knots[1] >= knots[6] / MAX_KNOT_SPAN as f32);
    }

    #[test]
    fn knots_cannot_be_derived_from_too_little() {
        let codes = vec!["death:a".to_string()];
        assert!(derive_knots(&subjects(5), &codes, 6).is_err());
        assert!(derive_knots(&subjects(100), &codes, 1).is_err());
    }

    #[test]
    fn a_request_that_cannot_train_is_refused_by_name_before_the_service_is_asked() {
        let brain = unreachable_brain();
        let train = subjects(50);
        let held = subjects(60)[50..].to_vec();
        let mut config = TimelineTraining::new(["death:a"], ["death:b"], 1);
        let why = train_timeline(&brain, &train, &held, &config)
            .err()
            .unwrap()
            .to_string();
        assert!(why.contains("death:b"), "{why}");
        config.absorbing.clear();
        let overlap = train_timeline(&brain, &train, &train[..5], &config)
            .err()
            .unwrap()
            .to_string();
        assert!(
            overlap.contains("both the training and the early-stopping"),
            "{overlap}"
        );
        config.codes = vec!["a,b".into()];
        let comma = train_timeline(&brain, &train, &held, &config)
            .err()
            .unwrap()
            .to_string();
        assert!(comma.contains("comma"), "{comma}");
        config.codes = vec!["death:a".into()];
        config.backbone = Some(Backbone::Stack(StackConfig {
            hybrid_period: 2,
            ..StackConfig::new(Mixer::Hybrid, 4)
        }));
        let period = train_timeline(&brain, &train, &held, &config)
            .err()
            .unwrap()
            .to_string();
        assert!(period.contains("every 4 blocks"), "{period}");
    }

    #[test]
    fn the_configuration_digest_is_stable_and_sees_every_field() {
        let a = TimelineTraining::new(["x"], ["x"], 1);
        let mut b = a.clone();
        assert_eq!(a.digest().unwrap(), b.digest().unwrap());
        b.seed += 1;
        assert_ne!(a.digest().unwrap(), b.digest().unwrap());
    }

    #[test]
    fn every_choice_of_a_run_is_stated_to_the_service_not_left_to_its_default() {
        let mut config = TimelineTraining::new(["death:a", "onset"], ["death:a"], 7);
        config.knots = Some(vec![0.0, 0.5, 12.25]);
        config.additive = true;
        config.max_tokens = Some(16);
        config.next_events = Some(NextEvents {
            codes: vec!["dx:a".into(), "dx:b".into()],
            weight: 0.25,
        });
        config.forecasts = Some((3, 0.75));
        config.visits = Some(5);
        config.backbone = Some(Backbone::Stack(StackConfig::new(Mixer::GatedDeltaNet, 3)));
        let p = config.job_params("d1", "d2", "name");
        assert_eq!(
            (
                p["dataset_digest"].as_str(),
                p["held_out_digest"].as_str(),
                p["install_as"].as_str()
            ),
            (Some("d1"), Some("d2"), Some("name"))
        );
        assert_eq!(p["codes"], "death:a,onset");
        assert_eq!(p["absorbing"], "death:a");
        assert_eq!(p["knots"], "0,0.5,12.25");
        assert_eq!(
            (
                p["additive"].clone(),
                p["max_tokens"].clone(),
                p["seed"].clone()
            ),
            (true.into(), 16.into(), 7.into())
        );
        assert_eq!(
            (p["next_events"].as_str(), p["next_weight"].as_f64()),
            (Some("dx:a,dx:b"), Some(0.25))
        );
        assert_eq!(
            (p["forecasts"].clone(), p["forecast_weight"].as_f64()),
            (3.into(), Some(0.75))
        );
        assert_eq!(
            (
                p["visits"].clone(),
                p["mixer"].as_str(),
                p["blocks"].clone()
            ),
            (5.into(), Some("gated-delta-net"), 3.into())
        );
        assert!(
            p.get("backbone").is_none(),
            "a stack is chosen by its mixer"
        );
        for stated in [
            "steps",
            "batch",
            "lr",
            "patience",
            "eval_interval",
            "mask_rate",
        ] {
            assert!(!p[stated].is_null(), "{stated}");
        }
        config.backbone = Some(Backbone::Attention);
        assert_eq!(config.job_params("a", "b", "c")["backbone"], "attention");
        config.encoder = EncoderSize {
            d_model: Some(32),
            layers: Some(2),
            heads: Some(4),
            d_ff: Some(64),
            rank: Some(6),
            value_bins: Some(8),
            time_bins: Some(5),
            value_weight: Some(0.25),
        };
        let p = config.job_params("a", "b", "c");
        assert_eq!(
            [
                &p["d_model"],
                &p["layers"],
                &p["heads"],
                &p["d_ff"],
                &p["rank"],
                &p["value_bins"],
                &p["time_bins"]
            ],
            [
                &json!(32),
                &json!(2),
                &json!(4),
                &json!(64),
                &json!(6),
                &json!(8),
                &json!(5)
            ]
        );
        assert_eq!(p["value_weight"].as_f64(), Some(0.25));
        let plain = TimelineTraining::new(["x"], ["x"], 1).job_params("a", "b", "c");
        for absent in [
            "knots",
            "max_tokens",
            "next_events",
            "forecasts",
            "visits",
            "backbone",
            "mixer",
            "d_model",
            "layers",
            "heads",
            "d_ff",
            "rank",
            "value_bins",
            "time_bins",
            "value_weight",
        ] {
            assert!(plain.get(absent).is_none(), "{absent}");
        }
    }
}
