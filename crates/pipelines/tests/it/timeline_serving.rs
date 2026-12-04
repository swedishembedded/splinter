// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verification that a released risk model
// serves what was evaluated, and withholds an answer it has no support for.
// If your team needs expertise in serving correctness for prediction models,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: serving correctness is measured on held-out units. The file a model
//! is saved to reproduces its predictions; a batched forecast equals a single
//! one; units far outside the training support are counted as withheld; a
//! different model served in place of the evaluated one is caught; and an
//! unusable request is refused, not reported as zero. Trains small models on a
//! brain server on the CPU.
#![allow(clippy::unwrap_used)]

use crate::common;

use common::timeline::{context, synthetic};
use splinter_model::timeline::serving::{measure_serving, ServingSpec};
use splinter_model::timeline::{
    calibrate_timeline, install_directory, train_timeline, CalibrationPlan, ServedTimeline, Shift,
    Subject, TimelineTraining,
};
use splinter_orchestrator::Context;

const CODES: [&str; 3] = ["death:a", "death:b", "onset"];

struct Fixture {
    ctx: Context,
    model: ServedTimeline,
    other: ServedTimeline,
    served: ServedTimeline,
    test: Vec<Subject>,
}

fn train(
    ctx: &Context,
    seed: u64,
    steps: u32,
    train: &[Subject],
    early: &[Subject],
) -> ServedTimeline {
    let mut config = TimelineTraining::new(CODES, ["death:a", "death:b"], seed);
    config.steps = steps;
    config.batch = 64;
    config.max_tokens = Some(16);
    config.eval_interval = 25;
    train_timeline(&ctx.brain().unwrap(), train, early, &config)
        .unwrap()
        .model
}

fn fixture(name: &str) -> (common::Scratch, Fixture) {
    let (scratch, ctx) = context(name);
    let all = synthetic(&ctx, 1500, 9, Shift::default());
    let (fit, rest) = all.split_at(800);
    let (early, rest) = rest.split_at(100);
    let (calibration, test) = rest.split_at(300);
    let trained = train(&ctx, 1, 150, fit, early);
    let plan = CalibrationPlan {
        horizons: vec![3.0, 6.0],
        min_events: Some(5),
        kind: None,
    };
    let (model, _) = calibrate_timeline(&trained, calibration, &plan).unwrap();
    // The file the model is saved to, installed again as a consumer would.
    let dir = scratch.0.join("saved");
    model.fetch_files(&dir).unwrap();
    let served = install_directory(&ctx.brain().unwrap(), &dir, model.shape().clone()).unwrap();
    let other = train(&ctx, 2, 150, fit, early);
    let test = test.to_vec();
    (
        scratch,
        Fixture {
            ctx,
            model,
            other,
            served,
            test,
        },
    )
}

#[test]
fn a_saved_calibrated_model_serves_what_was_evaluated_and_nothing_is_withheld_in_distribution() {
    let (_scratch, f) = fixture("timeline-serving-identity");
    let spec = ServingSpec::new(vec![3.0, 6.0]);
    let m = measure_serving(&f.model, &f.served, &f.test, &spec).unwrap();
    assert_eq!(m.units, f.test.len());
    assert!(m.identity_max_abs_diff.unwrap() <= 1e-9, "{m:?}");
    assert_eq!(m.histories, spec.batch_sample);
    assert!(m.batch_max_abs_diff.unwrap() <= 1e-6, "{m:?}");
    assert!(m.abstention_rate.unwrap() < 0.1, "{m:?}");
    assert_eq!(m.invalid_probabilities, 0, "{m:?}");
    assert_eq!(m.non_monotone_curves, 0, "{m:?}");
}

#[test]
fn another_model_served_in_its_place_is_caught_by_identity() {
    let (_scratch, f) = fixture("timeline-serving-other");
    let spec = ServingSpec::new(vec![3.0, 6.0]);
    let m = measure_serving(&f.model, &f.other, &f.test, &spec).unwrap();
    // The other model has no calibration: a calibrated risk one load has and
    // the other lacks is a mismatch of shape, never a small difference.
    assert_eq!(m.identity_max_abs_diff, None, "{m:?}");
}

#[test]
fn units_far_outside_the_support_are_counted_as_withheld() {
    let (_scratch, f) = fixture("timeline-serving-ood");
    let shifted = synthetic(&f.ctx, 200, 10, Shift { age: 30.0, x1: 6.0 });
    let spec = ServingSpec::new(vec![3.0, 6.0]);
    let m = measure_serving(&f.model, &f.served, &shifted, &spec).unwrap();
    assert!(m.abstention_rate.unwrap() > 0.5, "{m:?}");
    assert!(
        m.identity_max_abs_diff.unwrap() <= 1e-9,
        "the file is still the model: {m:?}"
    );
}

#[test]
fn an_unusable_request_is_refused_not_reported_as_zero() {
    let (_scratch, f) = fixture("timeline-serving-refused");
    let spec = ServingSpec::new(vec![3.0]);
    assert!(measure_serving(&f.model, &f.served, &[], &spec).is_err());
    let past_the_knots = ServingSpec::new(vec![1.0e6]);
    assert!(measure_serving(&f.model, &f.served, &f.test, &past_the_knots).is_err());
}
