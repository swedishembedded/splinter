// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements calibrated model judges whose verdicts
// carry the precision they were measured at, for its clients. If your team
// needs expertise in LLM-as-judge evaluation or reward modelling, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A judge measured against labelled answers, and a judge that speaks only
//! where that measurement says it is precise enough.
//!
//! [`calibrate`] runs a judged verifier over experiences whose correct
//! outcome is known and records how often its passes and its fails were
//! right. [`CalibratedJudge`] wraps the same verifier: it passes on a
//! verdict only when the calibration's precision for that verdict reaches
//! its threshold (by default [`DEFAULT_MIN_PRECISION`]) and abstains
//! otherwise, and every verdict names the calibration it was gated by.

use serde::{Deserialize, Serialize};
use serde_json::json;
use splinter_core::annotation::{AnnotationBody, Outcome, Producer, Strength};
use splinter_core::concurrency::fan_out_blocking;
use splinter_core::digest::{canonical_json, Digest};
use splinter_core::experience::{Experience, ExperienceError, ExperienceId, Task};

use super::{annotation, Finding, Verifier, VerifyError};

/// The precision a calibrated judge needs by default for a verdict to
/// stand.
pub const DEFAULT_MIN_PRECISION: f64 = 0.9;

/// What a calibrated judge's producer name adds to the judge's own: how a
/// verdict is told to have been gated by a calibration.
pub const CALIBRATED_SUFFIX: &str = "+calibrated";

/// How a judge's verdicts compared with known outcomes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// The digest of what was measured: the judge's producer, and each
    /// labelled experience with its label and the judge's verdict.
    pub id: Digest,
    /// The judge measured.
    pub producer: Producer,
    /// The labelled experiences it was measured on.
    pub n: usize,
    /// Of the judge's passes, the share labelled pass; absent when it
    /// passed none.
    pub precision_pass: Option<f64>,
    /// Of the judge's fails, the share labelled fail; absent when it
    /// failed none.
    pub precision_fail: Option<f64>,
    /// The share of experiences it abstained on; absent when `n` is zero.
    pub abstain_rate: Option<f64>,
}

/// One labelled experience as the calibration's id covers it.
#[derive(Serialize)]
struct Measured {
    experience: ExperienceId,
    label: Outcome,
    judged: Outcome,
}

/// `numerator / denominator`, absent when the denominator is zero.
fn share(numerator: usize, denominator: usize) -> Option<f64> {
    (denominator > 0).then(|| numerator as f64 / denominator as f64)
}

/// One labelled experience and what the judge made of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    /// The outcome it should get.
    pub label: Outcome,
    /// The outcome the judge gave it.
    pub judged: Outcome,
    /// The evidence the judge's verdict carried (its reason, among it).
    pub evidence: serde_json::Value,
}

/// Measures `judge` on `labelled`: each experience of its task with the
/// outcome it should get, pass or fail.
pub fn calibrate(
    judge: &dyn Verifier,
    labelled: &[(Task, Experience, Outcome)],
) -> Result<Calibration, VerifyError> {
    measure(judge, labelled).map(|(calibration, _)| calibration)
}

/// [`calibrate`], with every verdict kept beside its label, in order: what
/// shows where a judge that is not precise enough goes wrong.
pub fn measure(
    judge: &dyn Verifier,
    labelled: &[(Task, Experience, Outcome)],
) -> Result<(Calibration, Vec<Measurement>), VerifyError> {
    let (calibration, measurements) = measure_tolerating(judge, labelled)?;
    let measurements = measurements.into_iter().collect::<Result<Vec<_>, _>>()?;
    Ok((calibration, measurements))
}

/// [`measure`] where a judge's failure on one experience (a request that
/// timed out, a reply that held no verdict) leaves that experience out of the
/// calibration instead of ending the measurement: the calibration is of the
/// experiences the judge answered, and each failure is returned in its place.
///
/// # Errors
/// A label that is no outcome, or a verdict that cannot be built.
pub fn measure_tolerating(
    judge: &dyn Verifier,
    labelled: &[(Task, Experience, Outcome)],
) -> Result<(Calibration, Vec<Result<Measurement, VerifyError>>), VerifyError> {
    if let Some(index) = labelled
        .iter()
        .position(|(_, _, label)| *label == Outcome::Abstain)
    {
        return Err(VerifyError::Label { index });
    }
    // The controls are independent: a judge that decodes several requests
    // together is asked as many at once as it has slots.
    let notes = fan_out_blocking(labelled, judge.concurrency(), |(task, exp, _)| {
        annotation(judge, task, exp)
    });
    let mut measured = Vec::with_capacity(labelled.len());
    let mut measurements = Vec::with_capacity(labelled.len());
    for ((_, _, label), note) in labelled.iter().zip(notes) {
        let note = match note {
            Ok(note) => note,
            Err(failure @ VerifyError::Failed { .. }) => {
                measurements.push(Err(failure));
                continue;
            }
            Err(other) => return Err(other),
        };
        let AnnotationBody::Verdict {
            outcome, evidence, ..
        } = note.body
        else {
            unreachable!("annotation() builds a verdict");
        };
        measured.push(Measured {
            experience: note.experience,
            label: *label,
            judged: outcome,
        });
        measurements.push(Ok(Measurement {
            label: *label,
            judged: outcome,
            evidence,
        }));
    }
    let count = |judged: Outcome, label: Option<Outcome>| {
        measured
            .iter()
            .filter(|m| m.judged == judged && label.is_none_or(|l| m.label == l))
            .count()
    };
    let producer = judge.producer();
    let id = Digest::of(
        &canonical_json(&json!({ "producer": producer, "measured": measured }))
            .map_err(ExperienceError::from)?,
    );
    let calibration = Calibration {
        id,
        producer,
        n: measured.len(),
        precision_pass: share(
            count(Outcome::Pass, Some(Outcome::Pass)),
            count(Outcome::Pass, None),
        ),
        precision_fail: share(
            count(Outcome::Fail, Some(Outcome::Fail)),
            count(Outcome::Fail, None),
        ),
        abstain_rate: share(count(Outcome::Abstain, None), measured.len()),
    };
    Ok((calibration, measurements))
}

/// A judged verifier gated by its calibration: a verdict whose measured
/// precision is below the threshold, or was not measured, becomes an
/// abstention. The evidence names the calibration, the precision it
/// applied, the judge's own verdict, and the judge's evidence.
#[derive(Debug)]
pub struct CalibratedJudge<V> {
    inner: V,
    calibration: Calibration,
    min_precision: f64,
    both_outcomes: bool,
}

impl<V: Verifier> CalibratedJudge<V> {
    /// `inner` gated by `calibration` at `min_precision` (in `[0, 1]`).
    /// Refused when the calibration measured a different producer.
    pub fn new(
        inner: V,
        calibration: Calibration,
        min_precision: f64,
    ) -> Result<Self, VerifyError> {
        let producer = inner.producer();
        if calibration.producer != producer {
            return Err(VerifyError::CalibrationMismatch {
                measured: format!(
                    "{}@{}",
                    calibration.producer.name, calibration.producer.version
                ),
                verifier: format!("{}@{}", producer.name, producer.version),
            });
        }
        if !(0.0..=1.0).contains(&min_precision) {
            return Err(VerifyError::Parameter {
                name: "min_precision",
                reason: format!("{min_precision} is not in [0, 1]"),
            });
        }
        Ok(Self {
            inner,
            calibration,
            min_precision,
            both_outcomes: false,
        })
    }

    /// The judge stands only when it is precise enough on passes and on
    /// fails, and abstains on everything otherwise. A judge that stands on
    /// its fails alone decides a comparison by what it can condemn: the
    /// answers it cannot credit are then left out and the rest favour
    /// whichever arm is the briefer.
    #[must_use]
    pub fn on_both_outcomes(mut self) -> Self {
        self.both_outcomes = true;
        self
    }

    /// The calibration verdicts are gated by.
    #[must_use]
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }
}

impl<V: Verifier> Verifier for CalibratedJudge<V> {
    fn producer(&self) -> Producer {
        let inner = self.inner.producer();
        Producer {
            name: format!("{}{CALIBRATED_SUFFIX}", inner.name),
            version: inner.version,
        }
    }

    fn strength(&self) -> Strength {
        self.inner.strength()
    }

    fn concurrency(&self) -> usize {
        self.inner.concurrency()
    }

    fn verify(&self, task: &Task, exp: &Experience) -> Result<Finding, VerifyError> {
        let precise = |measured: Option<f64>| measured.is_some_and(|p| p >= self.min_precision);
        let (on_pass, on_fail) = (
            precise(self.calibration.precision_pass),
            precise(self.calibration.precision_fail),
        );
        // A judge no outcome of which stands is not asked: whatever it said
        // would be dropped.
        if !(if self.both_outcomes {
            on_pass && on_fail
        } else {
            on_pass || on_fail
        }) {
            return Ok(Finding {
                outcome: Outcome::Abstain,
                evidence: json!({
                    "calibration": self.calibration.id,
                    "min_precision": self.min_precision,
                    "abstained": "the judge's measured precision is below the threshold, so it was not asked",
                }),
            });
        }
        let judged = self.inner.verify(task, exp)?;
        let precision = match judged.outcome {
            Outcome::Pass => self.calibration.precision_pass,
            Outcome::Fail => self.calibration.precision_fail,
            Outcome::Abstain => None,
        };
        let mut evidence = json!({
            "calibration": self.calibration.id,
            "min_precision": self.min_precision,
            "precision": precision,
            "judged": judged.outcome,
            "judge": judged.evidence,
        });
        let stands = if self.both_outcomes {
            on_pass && on_fail
        } else {
            precise(precision)
        };
        if judged.outcome != Outcome::Abstain && !stands {
            evidence["abstained"] = json!(if self.both_outcomes {
                "the judge's measured precision on passes or on fails is below the threshold"
            } else {
                "the judge's measured precision is below the threshold"
            });
        }
        Ok(Finding {
            outcome: if stands {
                judged.outcome
            } else {
                Outcome::Abstain
            },
            evidence,
        })
    }
}
