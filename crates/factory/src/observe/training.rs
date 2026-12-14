// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning loops whose every generation can be
// explained from its own records, for its clients. If your team needs
// expertise in observing and steering agent training loops, you can procure
// our services by sending an email to info@swedishembedded.com.

//! How a candidate was trained: its configuration as the stage resolved it
//! and the parent it continued, and the budget it was actually trained
//! with: the passes over its
//! data at the step its checkpoint was selected, the steps it ran, the tokens
//! it read, its validation curve's ends and whether it stopped early.
//!
//! The effective epochs at the selected step are
//! `selected_step * records_per_step / draws_per_epoch`, the inverse of the
//! epoch budget's resolution: `draws_per_epoch` is the dataset's training
//! records plus the replayed ones (or the dataset's over `1 - replay_share`),
//! and `records_per_step` the budget's own when the stage recorded one, else
//! `grad_accum` (1 when unnamed) on each data-parallel rank the trainer
//! reported.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::budget::Draws;

use super::data::train_records;
use super::records::RunRecords;

/// A candidate's training configuration as its stage resolved it: every
/// default the trainer applied is written in, and a setting the stage did
/// not state or resolve is absent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Configuration {
    /// The training engine.
    pub engine: Option<String>,
    /// The base model, as its reference resolved.
    pub base: Option<String>,
    /// The method (`lora`, `full`).
    pub method: Option<String>,
    /// The adapter's rank.
    pub rank: Option<u64>,
    /// The peak learning rate.
    pub learning_rate: Option<f64>,
    /// What the base is held in while it trains.
    pub precision: Option<String>,
    /// The longest training row, in tokens.
    pub max_block: Option<u64>,
    /// Records averaged into one optimiser step.
    pub grad_accum: Option<u64>,
    /// Optimiser steps between evaluations of the monitoring records.
    pub eval_every: Option<u64>,
    /// The training seed.
    pub seed: Option<u64>,
}

/// What a candidate's training started from.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Parent {
    /// A fresh adapter, or the weights, of the base.
    #[default]
    Base,
    /// The adapter of another candidate of the run, continued.
    Candidate(String),
    /// The adapter of a champion, continued.
    Champion {
        /// The adapter's digest, as hexadecimal digits.
        adapter: String,
        /// The release stage of this run that made it the champion, when
        /// this run's own release did.
        release: Option<String>,
    },
}

/// The training a candidate had.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Training {
    /// The training stage.
    pub stage: String,
    /// Its configuration as resolved.
    #[serde(default)]
    pub configuration: Configuration,
    /// What it started from.
    #[serde(default)]
    pub parent: Parent,
    /// The dataset trained.
    pub dataset: String,
    /// The datasets replayed beside it.
    pub replay: Vec<String>,
    /// The epoch budget asked for, when the stage stated one.
    pub epochs_asked: Option<f64>,
    /// The steps the trainer was given.
    pub steps: Option<u64>,
    /// The steps it ran.
    pub steps_completed: Option<u64>,
    /// The step whose checkpoint is the candidate.
    pub selected_step: Option<u64>,
    /// Whether the trainer stopped before its steps (validation plateau).
    pub stopped_early: Option<bool>,
    /// The records one optimizer step consumed.
    pub records_per_step: Option<u64>,
    /// Whether `records_per_step` is the recorded budget's or derived from
    /// the parameters.
    pub records_per_step_recorded: bool,
    /// The draws of one epoch.
    pub draws_per_epoch: Option<f64>,
    /// The passes over the data at the selected step.
    pub epochs_at_selected: Option<f64>,
    /// The passes over the data at the last step run.
    pub epochs_completed: Option<f64>,
    /// Tokens the trainer read (every row it trained on).
    pub tokens: Option<u64>,
    /// Training throughput the trainer measured.
    pub tokens_per_second: Option<f64>,
    /// Validation loss at the first evaluation.
    pub validation_loss_first: Option<f64>,
    /// Validation loss at the selected step.
    pub validation_loss_selected: Option<f64>,
    /// Validation loss at the last evaluation.
    pub validation_loss_last: Option<f64>,
    /// The base model's loss on the validation records.
    pub validation_loss_base: Option<f64>,
    /// With no validation records the trainer scored its training records:
    /// the loss at the selected step on them, a fit to what it trained on,
    /// never evidence of generalisation. Absent when validation was scored.
    #[serde(default)]
    pub train_fit_loss_selected: Option<f64>,
    /// The base model's loss on those training records.
    #[serde(default)]
    pub train_fit_loss_base: Option<f64>,
}

/// A training's losses by the records they were read over: the validation
/// split, or (`held_out: train` in its report) the training records.
struct Losses {
    /// First, selected, last and base, when validation was scored.
    validation: [Option<f64>; 4],
    train_fit_selected: Option<f64>,
    train_fit_base: Option<f64>,
}

impl Losses {
    /// `read` is the first, selected, last and base loss the report states;
    /// a report that does not name what it scored is read as validation,
    /// as the trainer scores it whenever the dataset has a split.
    fn from_report(report: &Value, read: [Option<f64>; 4]) -> Self {
        if report["held_out"].as_str() == Some("train") {
            Self {
                validation: [None; 4],
                train_fit_selected: read[1],
                train_fit_base: read[3],
            }
        } else {
            Self {
                validation: read,
                train_fit_selected: None,
                train_fit_base: None,
            }
        }
    }
}

/// The configuration `stage` (its `stage.json`) resolved.
fn configuration_of(stage: &Value) -> Configuration {
    let parameters = &stage["parameters"];
    let params = &parameters["params"];
    let text = |v: &Value| v.as_str().map(str::to_owned);
    Configuration {
        engine: text(&parameters["engine"]),
        base: text(&parameters["base"]),
        method: text(&parameters["method"]),
        rank: params["rank"].as_u64(),
        learning_rate: params["learning_rate"].as_f64(),
        precision: text(&params["base_precision"]),
        max_block: params["max_block"].as_u64(),
        grad_accum: params["grad_accum"].as_u64(),
        eval_every: params["eval_every"].as_u64(),
        seed: stage["seed"].as_u64(),
    }
}

/// What the training stage `id` (its `stage.json`) continued: a candidate
/// of the run its `start` input names, or the champion adapter its
/// parameters pin (and the release of this run that made it the
/// champion, when one did).
fn parent_of(records: &RunRecords, id: &str, stage: &Value) -> Parent {
    if let Some(candidate) = records.upstream(id, "start").into_iter().next() {
        return Parent::Candidate(candidate);
    }
    let Some(adapter) = stage["parameters"]["start"].as_str() else {
        return Parent::Base;
    };
    let release = records
        .stages()
        .iter()
        .filter(|s| s.uses == super::PROMOTION)
        .find(|s| {
            records
                .product(&s.id)
                .and_then(|p| p.json::<Value>("release.json"))
                .and_then(|r| {
                    r["champion"]["adapter_digest"]
                        .as_str()
                        .map(|d| d.ends_with(adapter))
                })
                .unwrap_or(false)
        })
        .map(|s| s.id.clone());
    Parent::Champion {
        adapter: adapter.to_owned(),
        release,
    }
}

/// The training of the stage `id`.
pub(super) fn observe(records: &RunRecords, id: &str) -> Option<Training> {
    let product = records.product(id)?;
    let report: Value = product.json("report.json").unwrap_or(Value::Null);
    let stage: Value = product.json("stage.json").unwrap_or(Value::Null);
    let params = &stage["parameters"]["params"];
    let curve = &report["curve"];
    let configuration = configuration_of(&stage);
    let parent = parent_of(records, id, &stage);
    let dataset = records.upstream(id, "dataset").into_iter().next()?;
    let replay = records.upstream(id, "replay");
    let budget = &report["budget"];

    let points = curve["points"].as_array().map_or(&[][..], Vec::as_slice);
    let selected_step = curve["selected_step"].as_u64();
    let loss_at = |p: Option<&Value>| p.and_then(|p| p["monitor_loss"].as_f64());
    let selected_point =
        selected_step.and_then(|s| points.iter().find(|p| p["step"].as_u64() == Some(s)));
    let losses = Losses::from_report(
        &report,
        [
            loss_at(points.first()),
            loss_at(selected_point),
            loss_at(points.last()),
            report["base_score"]["loss"].as_f64(),
        ],
    );

    let world = curve["parallel"]["reported"]["world_size"]
        .as_u64()
        .unwrap_or(1);
    let derived = params["grad_accum"].as_u64().unwrap_or(1) * world;
    let recorded = budget["records_per_step"].as_u64();
    let records_per_step = recorded.or(Some(derived));
    let draws_per_epoch = budget["draws_per_epoch"].as_f64().or_else(|| {
        let dataset = train_records(records, &dataset)? as u64;
        let replay: Option<u64> = replay
            .iter()
            .map(|r| train_records(records, r).map(|n| n as u64))
            .sum();
        let share = stage["parameters"]["replay_share"].as_f64();
        Some(
            Draws {
                dataset,
                replay: replay?,
                replay_share: share,
            }
            .per_epoch(),
        )
    });
    let epochs = |step: Option<u64>| -> Option<f64> {
        let (step, per, draws) = (step?, records_per_step?, draws_per_epoch?);
        (draws > 0.0).then(|| (step * per) as f64 / draws)
    };
    let steps_completed = curve["steps_completed"].as_u64();
    Some(Training {
        stage: id.to_owned(),
        configuration,
        parent,
        dataset,
        replay,
        epochs_asked: budget["epochs"]
            .as_f64()
            .or_else(|| params["epochs"].as_f64()),
        steps: params["steps"].as_u64().or_else(|| curve["steps"].as_u64()),
        steps_completed,
        selected_step,
        stopped_early: curve["stopped_early"].as_bool(),
        records_per_step,
        records_per_step_recorded: recorded.is_some(),
        draws_per_epoch,
        epochs_at_selected: epochs(selected_step),
        epochs_completed: epochs(steps_completed),
        tokens: curve["speed"]["row_tokens"].as_u64(),
        tokens_per_second: curve["speed"]["tokens_per_second"].as_f64(),
        validation_loss_first: losses.validation[0],
        validation_loss_selected: losses.validation[1],
        validation_loss_last: losses.validation[2],
        validation_loss_base: losses.validation[3],
        train_fit_loss_selected: losses.train_fit_selected,
        train_fit_loss_base: losses.train_fit_base,
    })
}

#[cfg(test)]
mod tests {
    use super::Losses;
    use serde_json::json;

    /// A trainer that had no validation records scored its training records;
    /// those losses are the fit to what it trained on, never validation loss.
    #[test]
    fn a_loss_scored_on_the_training_records_is_a_fit_not_a_validation_loss() {
        let read = [Some(1.0), Some(0.5), Some(0.6), Some(1.2)];
        let fit = Losses::from_report(&json!({ "held_out": "train" }), read);
        assert_eq!(fit.validation, [None, None, None, None]);
        assert_eq!(
            (fit.train_fit_selected, fit.train_fit_base),
            (Some(0.5), Some(1.2))
        );

        for report in [json!({ "held_out": "validation" }), json!({})] {
            let held_out = Losses::from_report(&report, read);
            assert_eq!(held_out.validation, read, "{report}");
            assert_eq!(
                (held_out.train_fit_selected, held_out.train_fit_base),
                (None, None)
            );
        }
    }
}
