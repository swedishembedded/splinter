// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on an
// independent, pre-registered verdict, for its clients. If your team needs
// expertise in safe model release processes, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The divergence alarm of a release's lineage: each generation's champion
//! as a point (its pass rate on what it was trained for and on what it was
//! not), and whether a target that climbs is followed by transfer.

use serde::{Deserialize, Serialize};
use splinter_core::verifiability::VerifierClass;
use splinter_knowledge::factory::alarm::{DivergenceAlarm, DivergencePolicy, Observation, Signal};

use super::super::{io, stage_error, RunError};
use super::RELEASE_FILE;
use crate::champion::Champion;
use crate::ops::Purpose;

/// One generation's point of the divergence alarm: its champion's pass rate
/// on what it was trained for (the reward a training run can push up) and
/// on tasks it was not trained on (what it cannot be trained to please).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point {
    /// The generation, from 0.
    pub generation: u64,
    /// The candidate that became the champion.
    pub candidate: String,
    /// Its target evaluations' candidate pass rate, averaged.
    pub target: f64,
    /// Its transfer evaluations' candidate pass rate, averaged; `None`
    /// without one.
    pub transfer: Option<f64>,
}

/// The lineage the release of the run's champion recorded; empty for a
/// base model. The champion's digest covers its release record, so the
/// stage depends on it.
pub(super) fn lineage_of(champion: Option<&Champion>) -> Result<Vec<Point>, RunError> {
    let Some(champion) = champion else {
        return Ok(Vec::new());
    };
    #[derive(Deserialize)]
    struct Recorded {
        #[serde(default)]
        lineage: Vec<Point>,
    }
    let path = champion.release.join(RELEASE_FILE);
    let bytes = std::fs::read(&path).map_err(io(&path))?;
    let recorded: Recorded = serde_json::from_slice(&bytes)
        .map_err(|e| stage_error("release", format!("{}: {e}", path.display())))?;
    Ok(recorded.lineage)
}

/// The point `candidate` adds at `generation`: the mean of its target and
/// of its transfer arms' pass rates; `None` without a target pass rate.
pub(super) fn point_of(
    candidate: &str,
    evaluated: &[(Purpose, splinter_core::factory::product::EvalResult)],
    generation: u64,
) -> Option<Point> {
    let rate = |purpose: Purpose| {
        let rates: Vec<f64> = evaluated
            .iter()
            .filter(|(p, r)| *p == purpose && r.name == candidate)
            .filter_map(|(_, r)| r.candidate.as_ref().and_then(|a| a.pass_rate))
            .collect();
        (!rates.is_empty()).then(|| rates.iter().sum::<f64>() / rates.len() as f64)
    };
    Some(Point {
        generation,
        candidate: candidate.to_owned(),
        target: rate(Purpose::Target)?,
        transfer: rate(Purpose::Transfer),
    })
}

/// What the divergence alarm says of `point` after `lineage`, over the
/// last `window` generations.
pub(crate) fn divergence(lineage: &[Point], point: &Point, window: usize) -> Signal {
    let mut alarm = DivergenceAlarm::new(
        DivergencePolicy {
            window,
            ..DivergencePolicy::default()
        },
        VerifierClass::Objective,
    );
    let mut signal = Signal::Steady;
    for p in lineage.iter().chain(std::iter::once(point)) {
        signal = alarm.observe(Observation {
            step: p.generation,
            reward: p.target,
            heldout: p.transfer,
        });
    }
    signal
}

pub(super) fn signal_name(signal: &Signal) -> &'static str {
    match signal {
        Signal::Steady => "steady",
        Signal::Diverging(_) => "diverging",
        Signal::Unconfirmed { .. } => "unconfirmed",
    }
}

#[cfg(test)]
mod divergence_spec {
    use super::*;

    fn point(generation: u64, target: f64, transfer: Option<f64>) -> Point {
        Point {
            generation,
            candidate: format!("g{generation}"),
            target,
            transfer,
        }
    }

    /// A target that climbs while transfer stays flat is the alarm; one that
    /// transfer follows is not; and a single generation reads no trend.
    #[test]
    fn a_target_climbing_alone_over_the_window_diverges() {
        let flat = [point(0, 0.4, Some(0.5)), point(1, 0.6, Some(0.5))];
        let next = point(2, 0.8, Some(0.5));
        assert!(matches!(divergence(&flat, &next, 3), Signal::Diverging(_)));
        let following = [point(0, 0.4, Some(0.4)), point(1, 0.6, Some(0.6))];
        let next = point(2, 0.8, Some(0.8));
        assert_eq!(divergence(&following, &next, 3), Signal::Steady);
        assert_eq!(
            divergence(&[], &point(0, 0.9, Some(0.1)), 3),
            Signal::Steady
        );
        let unmeasured = [point(0, 0.4, None), point(1, 0.6, None)];
        assert!(matches!(
            divergence(&unmeasured, &point(2, 0.8, None), 3),
            Signal::Unconfirmed { .. }
        ));
    }
}
