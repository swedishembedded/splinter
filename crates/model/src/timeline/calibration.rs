// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements calibration of time-to-event risk models on
// held-out records, so a stated risk can be trusted at the horizons that were
// judged, for its clients. If your team needs expertise in calibrating
// survival models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Calibrating a trained timeline model on brain's training service: which
//! risks, at which horizons, from which held-out subjects, and what came of it.

use serde::{Deserialize, Serialize};
use serde_json::json;
use splinter_core::digest::Digest;

use super::served::{fresh_name, publish_subjects, run_job, ServedTimeline};
use super::training::TimelineError;
use super::wire::{CalibrationKind, Gap, Subject};
use crate::endpoint::BrainEndpoints;

/// Which risks a trained model is calibrated for, on which events.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationPlan {
    /// The horizons after entry whose risk is calibrated, each inside the
    /// model's last knot.
    pub horizons: Vec<f64>,
    /// The fewest validation events a code needs by a horizon to be
    /// calibrated there (and as many still event-free); the kind's own
    /// minimum when `None`.
    pub min_events: Option<usize>,
    /// The kind of calibrator; brain's default (a logistic map, no interval)
    /// when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<CalibrationKind>,
}

impl CalibrationPlan {
    /// A plan calibrating at `horizons` with brain's defaults.
    #[must_use]
    pub fn at(horizons: Vec<f64>) -> Self {
        Self {
            horizons,
            min_events: None,
            kind: None,
        }
    }
}

/// How many validation events a (code, horizon) had, and whether a calibrator
/// was fitted on them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationEvents {
    /// The outcome code.
    pub code: String,
    /// The horizon.
    pub horizon: f64,
    /// Validation events of the code by the horizon.
    pub events: usize,
    /// Whether a calibrator was fitted (otherwise the pair is in
    /// [`CalibrationOutcome::uncalibrated`], with the reason).
    pub fitted: bool,
}

/// What fitting a calibration did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationOutcome {
    /// The plan it followed.
    pub plan: CalibrationPlan,
    /// Subjects the calibrators were fitted on.
    pub units: usize,
    /// The kind of calibrator fitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<CalibrationKind>,
    /// The event minimum that applied.
    pub min_events: usize,
    /// The validation events behind every (code, horizon) asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<CalibrationEvents>,
    /// The (code, horizon) pairs calibrated.
    pub calibrated: Vec<(String, f64)>,
    /// The pairs the validation data could not support: not calibrated, and
    /// not served as if they were.
    pub uncalibrated: Vec<Gap>,
}

/// What `calibration.json` of a calibrated checkpoint says of the fit.
#[derive(Deserialize)]
struct CalibrationFile {
    kind: CalibrationKind,
    validation_subjects: usize,
    min_events: usize,
    entries: Vec<FittedEntry>,
    uncalibrated: Vec<Gap>,
}

/// One calibrated (code, horizon) of `calibration.json`.
#[derive(Deserialize)]
struct FittedEntry {
    code: String,
    horizon: f64,
    events: usize,
}

/// The file brain writes a calibration to, beside the weights.
pub const CALIBRATION_FILE: &str = "calibration.json";

/// Calibrates `model` on `validation` - subjects it was neither trained nor
/// early-stopped on, and never the test units - on brain's training service,
/// which installs a calibrated copy and leaves `model` as it was. Returns the
/// copy and what the fit did. Refused when there are no validation subjects or
/// no horizon.
pub fn calibrate_timeline(
    model: &ServedTimeline,
    validation: &[Subject],
    plan: &CalibrationPlan,
) -> Result<(ServedTimeline, CalibrationOutcome), TimelineError> {
    if validation.is_empty() || plan.horizons.is_empty() {
        return Err(TimelineError::Request(
            "calibration needs validation subjects and at least one horizon".into(),
        ));
    }
    let brain = model.brain();
    let name = fresh_name("calibrated");
    let mut params = json!({
        "model": model.id(),
        "validation_digest": publish_subjects(brain, validation)?,
        "install_as": name,
        "horizons": plan.horizons.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
    });
    if let Some(kind) = plan.kind {
        params["kind"] = json!(kind.name());
    }
    if let Some(n) = plan.min_events {
        params["min_events"] = json!(n);
    }
    let report = run_job(brain, "timeline_calibrate", model.id().as_bytes(), &params)?;
    let checkpoint = report["checkpoint_digest"]
        .as_str()
        .ok_or_else(|| TimelineError::Brain("timeline_calibrate published no checkpoint".into()))?;
    let digest = report["files"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|f| f["name"] == CALIBRATION_FILE)
        .and_then(|f| f["digest"].as_str())
        .ok_or_else(|| {
            TimelineError::Brain("timeline_calibrate's checkpoint holds no calibration".into())
        })?;
    let digest =
        Digest::from_content_hex(digest).map_err(|e| TimelineError::Brain(e.to_string()))?;
    let bytes = brain.artifact_store()?.read(&digest)?;
    let fitted: CalibrationFile = serde_json::from_slice(&bytes)
        .map_err(|e| TimelineError::Brain(format!("{CALIBRATION_FILE}: {e}")))?;
    let calibrated = ServedTimeline::new(
        brain,
        format!("local/{name}"),
        model.shape().clone(),
        checkpoint.to_string(),
    )
    .with_calibrated(true);
    let outcome = CalibrationOutcome {
        plan: plan.clone(),
        units: fitted.validation_subjects,
        kind: Some(fitted.kind),
        min_events: fitted.min_events,
        events: fitted
            .entries
            .iter()
            .map(|e| CalibrationEvents {
                code: e.code.clone(),
                horizon: e.horizon,
                events: e.events,
                fitted: true,
            })
            .chain(fitted.uncalibrated.iter().map(|g| CalibrationEvents {
                code: g.code.clone(),
                horizon: g.horizon,
                events: g.events,
                fitted: false,
            }))
            .collect(),
        calibrated: fitted
            .entries
            .iter()
            .map(|e| (e.code.clone(), e.horizon))
            .collect(),
        uncalibrated: fitted.uncalibrated,
    };
    Ok((calibrated, outcome))
}

/// The commit of the brain server a model was trained on, as the server
/// reports its own build; `None` when it reports none.
#[must_use]
pub fn brain_revision(brain: &BrainEndpoints) -> Option<String> {
    crate::revision::served_revisions(brain)
        .ok()?
        .into_iter()
        .next()?
        .engine?
        .commit
}
