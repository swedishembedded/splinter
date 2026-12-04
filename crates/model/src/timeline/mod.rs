// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Subject timelines: brain's continuous-time time-to-event model, reached
//! through brain's API, and the evaluation arithmetic it is judged with, as
//! the rest of Splinter reaches them (this crate is the only one that touches
//! brain).
//!
//! The arithmetic ([`survival`]) is brain's dependency-free `brain-survival`
//! crate, the reviewed exception that stays linked: pure statistics, no model.
//! The model itself is never loaded in this process: it is trained
//! (`timeline_train`), calibrated (`timeline_calibrate`), installed
//! (`install_checkpoint`) and asked (`predict`, `eval`) as the jobs and the
//! served model of a brain server, and its subjects and checkpoints move by
//! digest through the artifact store the server shares with the caller.
//!
//! A campaign builds `timeline-v1` records from its sources, partitions them
//! (`splinter_data::partition`), trains [`ServedTimeline`]s on the folds and
//! scores them with [`survival`] on the outcomes [`observed`] extracts; the
//! decision about which model is better is the measurement crate's.
//!
//! * [`wire`] - the `timeline-v1` subject and the answer a served model gives,
//!   as serde types that mirror the JSON.
//! * [`served`] - the client: the synthetic population, installing a
//!   checkpoint, and a model's predictions, forecasts and evaluation.
//! * [`training`] - what a training run is told ([`TimelineTraining`]: the
//!   outcome codes, hazard knots derived from the training outcome times when
//!   none are given, the optional heads, the schedule and the seed), the run,
//!   and the digest of the resolved configuration.
//! * [`calibration`] - calibrating a trained model on held-out subjects.
//! * [`probe`] - the predictions a shipped file is held to, and their comparison.
//! * [`serving`] - serving correctness measured on held-out units: the shipped
//!   file against the model scored, batched against single forecasts, the
//!   share the support would withhold, and the validity of the curves.
//! * [`scoring`] - two models scored on the same held-out units: per outcome
//!   code and horizon discrimination, error and calibration, and the
//!   candidate-minus-champion differences with participant-clustered
//!   bootstrap intervals, as the named numbers the release gate reads.

pub mod calibration;
pub mod probe;
pub mod scoring;
pub mod serving;
pub mod training;

pub mod served;
pub mod wire;

pub use ::survival;
pub use calibration::{
    brain_revision, calibrate_timeline, CalibrationEvents, CalibrationOutcome, CalibrationPlan,
};
pub use served::{install_directory, synthesize, ModelShape, ServedTimeline, Shift};
pub use training::{
    derive_knots, train_timeline, Backbone, EncoderSize, Mixer, NextEvents, StackConfig,
    TimelineError, TimelineReport, TimelineTraining, TrainedTimeline,
};
pub use wire::{
    observed, parse_jsonl, read_jsonl, to_jsonl, AtRisk, CalibrationKind, Event, Gap, GapReason,
    Observation, Prediction, Subject, Support, Value,
};
