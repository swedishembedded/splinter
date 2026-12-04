// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-horizon risk prediction from cohort and
// survey data for its clients. If your team needs expertise in building,
// validating and proving time-to-event models on real health records, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Asking a served model for the times the metrics read.
//!
//! A served model answers at the times it is asked for, never between them,
//! so everything the scoring reads is asked for up front: the whole years up
//! to [`GRID_YEARS`] (every horizon, grid point and interval the scoring and
//! the baselines' file format use) and, for each subject, the time its own
//! follow-up ended (what the D-calibration reads). Subjects whose follow-up
//! ended at the same time are asked together, so a call is one per distinct
//! follow-up time and not one per subject.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use splinter_sdk::model::timeline::{observed, Prediction, ServedTimeline, Subject};

use crate::build::CODES;
use crate::metrics::all_cause;

/// The whole years every prediction is asked at, from 1.
pub const GRID_YEARS: u32 = 15;

/// What the model predicts for `subjects` at every whole year up to
/// [`GRID_YEARS`] and at the end of each one's follow-up, in the order of
/// `subjects`. A follow-up past the model's last knot is refused by the
/// service, as a prediction there never existed.
pub fn predict(model: &ServedTimeline, subjects: &[Subject]) -> Result<Vec<Prediction>> {
    let ends: Vec<f64> = all_cause(observed(subjects, &CODES))
        .iter()
        .map(|o| o.time)
        .collect();
    let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, end) in ends.iter().enumerate() {
        groups.entry(end.to_bits()).or_default().push(i);
    }
    let years = (1..=GRID_YEARS).map(f64::from);
    let mut out: Vec<Option<Prediction>> = vec![None; subjects.len()];
    for (end, members) in groups {
        let end = f64::from_bits(end);
        let mut times: Vec<f64> = years.clone().collect();
        if !times.contains(&end) {
            times.push(end);
        }
        let asked: Vec<Subject> = members.iter().map(|&i| subjects[i].clone()).collect();
        let answers = model.predict(&asked, &times).with_context(|| {
            format!(
                "predicting for {} subjects followed {end} years",
                asked.len()
            )
        })?;
        for (i, answer) in members.into_iter().zip(answers) {
            out[i] = Some(answer);
        }
    }
    out.into_iter()
        .map(|p| p.context("a subject was left without a prediction"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiment::KNOTS;
    use crate::intervals::INTERVAL_HORIZON;
    use crate::metrics::{evaluate, Horizons, Outlook};
    use splinter_sdk::model::timeline::{synthesize, train_timeline, Shift, TimelineTraining};
    use splinter_sdk::store::StateRoot;
    use splinter_sdk::{BrainDefaults, Config, Context};

    /// A context whose brain is a server on the CPU, from the first `brain` on
    /// `PATH`, stopped with the context.
    fn cpu_context(dir: &std::path::Path) -> Context {
        // The first statement of a process's brain settings stands: every
        // test of this binary asks for the CPU.
        let _ = splinter_sdk::set_brain_defaults(BrainDefaults {
            device: Some("cpu".into()),
            backend: Some("cpu".into()),
            ..BrainDefaults::default()
        });
        let mut config = Config::from_env();
        config.state_root = StateRoot::new(dir.join("state"));
        Context::new(config, false).unwrap()
    }

    #[test]
    fn a_served_model_answers_every_time_the_scoring_reads_and_the_scoring_runs_on_it() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = cpu_context(dir.path());
        let brain = ctx.brain().unwrap();
        let mut subjects = synthesize(&brain, 300, 5, Shift::default()).unwrap();
        // The synthetic outcomes under this sample's outcome codes.
        for e in subjects.iter_mut().flat_map(|s| s.events.iter_mut()) {
            e.code = match e.code.as_str() {
                "death:a" => CODES[0],
                "death:b" => CODES[1],
                _ => CODES[2],
            }
            .to_string();
        }
        let (train, held) = subjects.split_at(220);
        // seed: the fixture is one fixed small model
        let mut config = TimelineTraining::new(CODES, CODES, 1);
        config.knots = Some(KNOTS.to_vec());
        config.steps = 10;
        config.batch = 32;
        config.max_tokens = Some(16);
        config.eval_interval = 5;
        let model = train_timeline(&brain, train, held, &config).unwrap().model;

        let preds = predict(&model, held).unwrap();
        assert_eq!(preds.len(), held.len());
        for (p, s) in preds.iter().zip(held) {
            assert_eq!(p.subject_id, s.subject_id);
            for year in 1..=GRID_YEARS {
                assert!(
                    Prediction::survival(p, f64::from(year)).is_some(),
                    "year {year}"
                );
            }
        }
        // A subject asked at the end of its own follow-up gets the same answer
        // as when it is asked alone.
        let end = all_cause(observed(&held[..1], &CODES))[0].time;
        let alone = model.predict(&held[..1], &[end]).unwrap();
        assert_eq!(
            Prediction::survival(&preds[0], end),
            Prediction::survival(&alone[0], end)
        );
        let metrics = evaluate(held, &preds, &Horizons::of(held));
        assert!(metrics.d_calibration_p.is_some());
        assert_eq!(
            Outlook::survival(&preds[0], 5.0),
            Prediction::survival(&preds[0], 5.0).unwrap_or(f64::NAN)
        );
    }

    #[test]
    fn what_the_scoring_reads_at_a_fixed_time_is_a_whole_year_the_grid_asks_for() {
        let horizons = [
            f64::from(crate::metrics::PRIMARY_HORIZON),
            5.0,
            10.0,
            INTERVAL_HORIZON,
            crate::ensemble::SPREAD_HORIZON,
        ];
        for t in horizons {
            assert!(
                t.fract() == 0.0 && (1.0..=f64::from(GRID_YEARS)).contains(&t),
                "{t}"
            );
        }
        assert_eq!(GRID_YEARS as usize, crate::external::YEARS);
        assert!(
            f64::from(GRID_YEARS) <= f64::from(*KNOTS.last().unwrap_or(&0.0)),
            "the grid lies inside the model's range"
        );
    }
}
