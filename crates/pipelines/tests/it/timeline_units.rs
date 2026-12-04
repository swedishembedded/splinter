// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions that stop a risk model from being
// fed a measurement in the wrong unit, for its clients. If your team needs
// expertise in unit-safe clinical prediction you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a model trained on records that state units records them in its
//! vocabulary, and a measurement stated in another unit is refused at
//! prediction (never converted), by brain itself. Trains a tiny model on a
//! brain server on the CPU.
#![allow(clippy::unwrap_used)]

use crate::common;

use common::timeline::{context, synthetic};
use splinter_model::timeline::{train_timeline, Shift, Subject, TimelineTraining};

fn with_unit(subjects: &mut [Subject], unit: &str) {
    for s in subjects {
        for o in s.observations.iter_mut().filter(|o| o.var == "x1") {
            o.unit = Some(unit.into());
        }
    }
}

#[test]
fn a_trained_model_records_the_unit_and_refuses_another() {
    let (scratch, ctx) = context("timeline-units");
    let mut all = synthetic(&ctx, 300, 5, Shift::default());
    with_unit(&mut all, "mmol/L");
    let (train, held) = all.split_at(220);
    // seed: the byte-level reload comparison needs the same model on every run
    let mut config =
        TimelineTraining::new(["death:a", "death:b", "onset"], ["death:a", "death:b"], 1);
    config.steps = 3;
    config.batch = 32;
    config.max_tokens = Some(16);
    let trained = train_timeline(&ctx.brain().unwrap(), train, held, &config).unwrap();
    let dir = scratch.0.join("saved");
    trained.model.fetch_files(&dir).unwrap();
    let vocab = std::fs::read_to_string(dir.join("vocab.json")).unwrap();
    assert!(vocab.contains("mmol/L"), "the unit is recorded: {vocab}");

    let horizon = [trained.model.last_knot() / 2.0];
    trained.model.predict(&held[..2], &horizon).unwrap();
    let mut wrong = held[..2].to_vec();
    with_unit(&mut wrong, "mg/dL");
    let why = trained
        .model
        .predict(&wrong, &horizon)
        .err()
        .unwrap()
        .to_string();
    assert!(
        why.contains("x1") && why.contains("mmol/L") && why.contains("mg/dL"),
        "{why}"
    );
}
