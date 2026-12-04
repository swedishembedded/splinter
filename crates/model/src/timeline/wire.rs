// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that exchange longitudinal subject
// records with a risk-model service in a published format, for its clients. If
// your team needs expertise in time-to-event data formats and the evaluation
// of competing-risk predictions, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The `timeline-v1` format and the answers brain's served timeline model
//! gives, as serde types that mirror the JSON.
//!
//! One subject per line goes to brain's training service and to a served
//! model's `predict` (`deny_unknown_fields`, so a field a record carries that
//! the format does not name is refused here as it is there). What comes back
//! per subject is a [`Prediction`]: the survival and each code's cumulative
//! incidence at the times that were asked for, never between them, because a
//! served model answers at the times of the request.
//!
//! [`observed`] is the arithmetic of what a subject's follow-up amounts to
//! for the evaluation in [`survival`]: the first event of the codes inside its
//! observation window, else censoring at the end of that window.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use survival::Obs;

use super::training::TimelineError;

/// One measured value: a number, a category, or a number known only to lie
/// below or above a detection limit (information about the value, not a
/// missing one).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    /// An exact numeric value, in the variable's canonical unit.
    Number(f64),
    /// The true value is at or below this limit.
    Below {
        /// The detection limit.
        below: f64,
    },
    /// The true value is at or above this limit.
    Above {
        /// The detection limit.
        above: f64,
    },
    /// A categorical level.
    Category(String),
}

/// A measurement of one variable at one time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// When it was measured, on the subject's clock.
    pub t: f64,
    /// The variable's name.
    pub var: String,
    /// The value.
    pub value: Value,
    /// The unit the value is stated in; absent when the record states none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// An event of one code at one time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    /// When it happened.
    pub t: f64,
    /// The event code.
    pub code: String,
}

/// The window in which an event of `code` would have been observed had it
/// happened; `code = "*"` covers every outcome code without a window of its
/// own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtRisk {
    /// The event code, or `*`.
    pub code: String,
    /// Start of observation, on the subject's clock.
    pub from: f64,
    /// End of observation, on the subject's clock.
    pub to: f64,
}

/// One subject: a `timeline-v1` line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subject {
    /// Unique within the dataset.
    pub subject_id: String,
    /// Records sharing a group are never split between a training and a test
    /// set.
    #[serde(default)]
    pub group_id: Option<String>,
    /// Sampling weight.
    #[serde(default = "one")]
    pub weight: f64,
    /// Where the record came from.
    pub source: String,
    /// Prediction time on the subject's clock.
    pub entry: f64,
    /// The calendar time at `entry`.
    pub calendar_at_entry: f64,
    /// Measurements, at or before `entry` (input) or after it.
    #[serde(default)]
    pub observations: Vec<Observation>,
    /// Events, before `entry` (history) or after it (outcomes).
    #[serde(default)]
    pub events: Vec<Event>,
    /// Observation windows for outcome codes.
    #[serde(default)]
    pub at_risk: Vec<AtRisk>,
}

fn one() -> f64 {
    1.0
}

impl Subject {
    /// The observation window for `code`: its own, else the `*` window.
    #[must_use]
    pub fn window(&self, code: &str) -> Option<&AtRisk> {
        self.at_risk
            .iter()
            .find(|w| w.code == code)
            .or_else(|| self.at_risk.iter().find(|w| w.code == "*"))
    }

    /// Parses one line and refuses what contradicts itself: a time that is not
    /// finite, a weight that is not positive, a window that ends before it
    /// starts or opens before entry. brain checks the rest (units, the
    /// vocabulary) where the record is used.
    pub fn from_json_line(line: &str) -> Result<Subject, String> {
        let subject: Subject =
            serde_json::from_str(line).map_err(|e| format!("timeline-v1: {e}"))?;
        subject.check()?;
        Ok(subject)
    }

    fn check(&self) -> Result<(), String> {
        let who = &self.subject_id;
        let finite = |what: &str, v: f64| {
            v.is_finite()
                .then_some(())
                .ok_or_else(|| format!("subject {who}: {what} is not finite ({v})"))
        };
        finite("entry", self.entry)?;
        finite("calendar_at_entry", self.calendar_at_entry)?;
        if !(self.weight.is_finite() && self.weight > 0.0) {
            return Err(format!(
                "subject {who}: weight must be positive and finite, got {}",
                self.weight
            ));
        }
        for o in &self.observations {
            finite(&format!("observation {} time", o.var), o.t)?;
            let v = match &o.value {
                Value::Number(v) | Value::Below { below: v } | Value::Above { above: v } => *v,
                Value::Category(_) => 0.0,
            };
            finite(&format!("observation {} value", o.var), v)?;
        }
        for e in &self.events {
            finite(&format!("event {} time", e.code), e.t)?;
        }
        for w in &self.at_risk {
            finite(&format!("at_risk {} from", w.code), w.from)?;
            finite(&format!("at_risk {} to", w.code), w.to)?;
            if w.to < w.from {
                return Err(format!(
                    "subject {who}: at_risk {} ends ({}) before it starts ({})",
                    w.code, w.to, w.from
                ));
            }
            if w.from < self.entry {
                return Err(format!(
                    "subject {who}: at_risk {} opens at {} before entry {}: an outcome window \
                     cannot start before the prediction time",
                    w.code, w.from, self.entry
                ));
            }
        }
        Ok(())
    }
}

/// The subjects of `text`, one per non-empty line; an error names the line.
pub fn parse_jsonl(text: &str) -> Result<Vec<Subject>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| Subject::from_json_line(line).map_err(|e| format!("line {}: {e}", i + 1)))
        .collect()
}

/// Reads a `timeline-v1` file: one subject per line, each checked.
pub fn read_jsonl(path: impl AsRef<Path>) -> Result<Vec<Subject>, TimelineError> {
    let path = path.as_ref();
    let io = |e: std::io::Error| TimelineError::Io {
        path: path.to_path_buf(),
        reason: e.to_string(),
    };
    let text = std::fs::read_to_string(path).map_err(io)?;
    parse_jsonl(&text).map_err(|e| TimelineError::Io {
        path: path.to_path_buf(),
        reason: e,
    })
}

/// The subjects as the `timeline-v1` text a service reads, one per line.
pub fn to_jsonl(subjects: &[Subject]) -> Result<String, TimelineError> {
    let mut text = String::new();
    for s in subjects {
        text.push_str(
            &serde_json::to_string(s)
                .map_err(|e| TimelineError::Request(format!("subject {}: {e}", s.subject_id)))?,
        );
        text.push('\n');
    }
    Ok(text)
}

/// Each subject's observed outcome among `codes`, for the metrics in
/// [`survival`]: the time from entry to its first event of any of the codes
/// inside that code's observation window (its cause is the code's index in
/// `codes`), else censored at the end of the window of `codes[0]`. Codes
/// listed together compete.
#[must_use]
pub fn observed(subjects: &[Subject], codes: &[&str]) -> Vec<Obs> {
    subjects
        .iter()
        .map(|s| {
            let mut first: Option<(f64, usize)> = None;
            for e in s.events.iter().filter(|e| e.t > s.entry) {
                let Some(k) = codes.iter().position(|c| *c == e.code) else {
                    continue;
                };
                let Some(w) = s.window(&e.code) else { continue };
                // Inside the window, with the slack the encoder allows for rounding.
                if e.t <= w.to + 1e-9 * w.to.abs().max(1.0) && first.is_none_or(|(t, _)| e.t < t) {
                    first = Some((e.t, k));
                }
            }
            match first {
                Some((t, k)) => Obs {
                    time: t - s.entry,
                    cause: Some(k),
                    weight: s.weight,
                },
                None => {
                    let end = codes
                        .first()
                        .and_then(|c| s.window(c))
                        .map_or(s.entry, |w| w.to);
                    Obs {
                        time: end - s.entry,
                        cause: None,
                        weight: s.weight,
                    }
                }
            }
        })
        .collect()
}

/// The kind of calibrator a calibration fits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationKind {
    /// Logistic recalibration, no interval.
    #[default]
    Logistic,
    /// Isotonic regression with its Venn-Abers interval.
    VennAbers,
}

impl CalibrationKind {
    /// The name the service's `kind` parameter and `calibration.json` use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Logistic => "logistic",
            Self::VennAbers => "venn_abers",
        }
    }
}

/// Why a (code, horizon) was not calibrated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GapReason {
    /// Fewer events (or event-free subjects) than the minimum.
    #[default]
    TooFewEvents,
    /// Enough events, but no usable map.
    NoFit,
}

/// A (code, horizon) the validation data could not support.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gap {
    /// The outcome code.
    pub code: String,
    /// The horizon.
    pub horizon: f64,
    /// Validation events of the code by the horizon.
    pub events: usize,
    /// Validation subjects still event-free at the horizon.
    pub event_free: usize,
    /// Why it was left out.
    #[serde(default)]
    pub reason: GapReason,
}

/// Where a subject stands against the training support.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Support {
    /// Inside the support, outside it, or unknown (the model records none).
    pub supported: Option<bool>,
    /// The largest component score, 1 at the edge of the support.
    #[serde(default)]
    pub ood_score: Option<f64>,
    /// Every component past the edge, as brain reports it.
    #[serde(default)]
    pub warnings: Vec<Json>,
}

/// One subject's answer from a served model, at the times asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    /// The subject.
    pub subject_id: String,
    /// The times after entry the answer is at.
    pub times: Vec<f64>,
    /// Where the subject stands against the training support.
    pub support: Support,
    survival: Vec<f64>,
    cif: BTreeMap<String, Vec<f64>>,
    calibrated: BTreeMap<String, Vec<Option<f64>>>,
    interval: BTreeMap<String, Vec<Option<(f64, f64)>>>,
    members: Option<Members>,
}

/// The spread of an ensemble's members the service reports beside its mean.
#[derive(Clone, Debug, PartialEq)]
struct Members {
    count: usize,
    cif_min: BTreeMap<String, Vec<f64>>,
    cif_max: BTreeMap<String, Vec<f64>>,
}

impl Prediction {
    /// Reads one line of a served model's `predictions` blob. A subject the
    /// service withheld for lack of support has no probabilities
    /// (`Ok(None)`); a line that is neither is an error naming what is wrong.
    pub fn from_line(line: &Json, times: &[f64]) -> Result<Option<Prediction>, TimelineError> {
        let bad = |why: String| TimelineError::Brain(format!("a served prediction: {why}"));
        let subject_id = line["subject_id"]
            .as_str()
            .ok_or_else(|| bad("no subject_id".into()))?
            .to_string();
        if line["risk"] == "unavailable" {
            return Ok(None);
        }
        let support: Support = serde_json::from_value(line["support"].clone())
            .map_err(|e| bad(format!("{subject_id}: support: {e}")))?;
        let series = |v: &Json, what: &str| -> Result<Vec<f64>, TimelineError> {
            let list: Option<Vec<f64>> = v
                .as_array()
                .and_then(|a| a.iter().map(Json::as_f64).collect());
            list.filter(|l| l.len() == times.len()).ok_or_else(|| {
                bad(format!(
                    "{subject_id}: {what} is not one number per time asked"
                ))
            })
        };
        let by_code = |v: &Json, what: &str| -> Result<BTreeMap<String, Vec<f64>>, TimelineError> {
            v.as_object()
                .ok_or_else(|| bad(format!("{subject_id}: no {what}")))?
                .iter()
                .map(|(code, series_json)| Ok((code.clone(), series(series_json, what)?)))
                .collect()
        };
        let optional_by_code =
            |v: &Json, what: &str| -> Result<BTreeMap<String, Vec<Option<Json>>>, TimelineError> {
                let Some(map) = v.as_object() else {
                    return Ok(BTreeMap::new());
                };
                map.iter()
                    .map(|(code, list)| {
                        let list = list
                            .as_array()
                            .filter(|l| l.len() == times.len())
                            .ok_or_else(|| {
                                bad(format!(
                                    "{subject_id}: {what} is not one entry per time asked"
                                ))
                            })?;
                        Ok((
                            code.clone(),
                            list.iter()
                                .map(|x| (!x.is_null()).then(|| x.clone()))
                                .collect(),
                        ))
                    })
                    .collect()
            };
        let calibrated = optional_by_code(&line["cif_calibrated"], "cif_calibrated")?
            .into_iter()
            .map(|(code, list)| {
                (
                    code,
                    list.into_iter()
                        .map(|x| x.and_then(|x| x.as_f64()))
                        .collect(),
                )
            })
            .collect();
        let interval = optional_by_code(&line["cif_interval"], "cif_interval")?
            .into_iter()
            .map(|(code, list)| {
                let pairs = list
                    .into_iter()
                    .map(|x| x.and_then(|x| Some((x[0].as_f64()?, x[1].as_f64()?))))
                    .collect();
                (code, pairs)
            })
            .collect();
        let members = match line.get("ensemble") {
            Some(e) => Some(Members {
                count: e["members"].as_u64().unwrap_or(0) as usize,
                cif_min: by_code(&e["cif_min"], "ensemble cif_min")?,
                cif_max: by_code(&e["cif_max"], "ensemble cif_max")?,
            }),
            None => None,
        };
        Ok(Some(Prediction {
            subject_id: subject_id.clone(),
            times: times.to_vec(),
            support,
            survival: series(&line["survival"], "survival")?,
            cif: by_code(&line["cif"], "cif")?,
            calibrated,
            interval,
            members,
        }))
    }

    /// Whether the prediction carries a cumulative incidence for `code`.
    #[must_use]
    pub fn has_cause(&self, code: &str) -> bool {
        self.cif.contains_key(code)
    }

    fn at(&self, t: f64) -> Option<usize> {
        self.times.iter().position(|x| *x == t)
    }

    /// The probability of no absorbing outcome within `t`; `None` when `t` is
    /// not one of the times asked for.
    #[must_use]
    pub fn survival(&self, t: f64) -> Option<f64> {
        self.survival.get(self.at(t)?).copied()
    }

    /// The raw probability that `code` happens within `t` of the prediction
    /// time; `None` for an unknown code or a time that was not asked for.
    #[must_use]
    pub fn cif(&self, code: &str, t: f64) -> Option<f64> {
        self.cif.get(code)?.get(self.at(t)?).copied()
    }

    /// The calibrated probability at `t`: only at a horizon the model was
    /// calibrated for, absent (never made up) elsewhere. For an ensemble, the
    /// mean of its members', and absent unless every member has one.
    #[must_use]
    pub fn calibrated_cif(&self, code: &str, t: f64) -> Option<f64> {
        self.calibrated
            .get(code)?
            .get(self.at(t)?)
            .copied()
            .flatten()
    }

    /// The Venn-Abers interval behind the calibrated risk; absent wherever
    /// the calibrated risk is, and for a logistic calibration, which has none.
    #[must_use]
    pub fn cif_interval(&self, code: &str, t: f64) -> Option<(f64, f64)> {
        self.interval.get(code)?.get(self.at(t)?).copied().flatten()
    }

    /// An ensemble's members' lowest and highest risk of `code` by `t`; `None`
    /// for a single model.
    #[must_use]
    pub fn cif_range(&self, code: &str, t: f64) -> Option<(f64, f64)> {
        let m = self.members.as_ref()?;
        let i = self.at(t)?;
        Some((*m.cif_min.get(code)?.get(i)?, *m.cif_max.get(code)?.get(i)?))
    }

    /// How many models answered: 1 for a single model.
    #[must_use]
    pub fn members(&self) -> usize {
        self.members.as_ref().map_or(1, |m| m.count)
    }

    /// The equal-weight mixture of one subject's predictions from models
    /// trained apart: every probability is the mean of the parts'. `None` for
    /// no parts, or parts that are for different subjects, times or codes.
    #[must_use]
    pub fn ensemble(parts: &[Prediction]) -> Option<Prediction> {
        let first = parts.first()?;
        let same = |p: &Prediction| {
            p.subject_id == first.subject_id
                && p.times == first.times
                && p.cif.keys().eq(first.cif.keys())
        };
        if !parts.iter().all(same) {
            return None;
        }
        let n = parts.len() as f64;
        let mean = |pick: &dyn Fn(&Prediction) -> &[f64]| -> Vec<f64> {
            (0..first.times.len())
                .map(|i| parts.iter().map(|p| pick(p)[i]).sum::<f64>() / n)
                .collect()
        };
        let cif = first
            .cif
            .keys()
            .map(|code| (code.clone(), mean(&|p| &p.cif[code])))
            .collect();
        // A calibrated risk the mixture reports only where every part has one.
        let all_calibrated = |code: &String, i: usize| -> Option<Vec<f64>> {
            parts
                .iter()
                .map(|p| p.calibrated.get(code)?.get(i).copied().flatten())
                .collect()
        };
        let calibrated = first
            .cif
            .keys()
            .filter(|code| parts.iter().all(|p| p.calibrated.contains_key(*code)))
            .map(|code| {
                let each = (0..first.times.len())
                    .map(|i| all_calibrated(code, i).map(|v| v.iter().sum::<f64>() / n))
                    .collect();
                (code.clone(), each)
            })
            .collect();
        Some(Prediction {
            subject_id: first.subject_id.clone(),
            times: first.times.clone(),
            support: first.support.clone(),
            survival: mean(&|p| &p.survival),
            cif,
            calibrated,
            interval: BTreeMap::new(),
            members: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const LINE: &str = r#"{"subject_id":"a","weight":2.5,"source":"s","entry":50.0,"calendar_at_entry":2000.5,
        "observations":[{"t":50.0,"var":"sbp","value":131.0},{"t":50.0,"var":"crp","value":{"below":0.2}},
                        {"t":50.0,"var":"smoking","value":"never"}],
        "events":[{"t":44.0,"code":"dx:hypertension"},{"t":62.5,"code":"death:heart"}],
        "at_risk":[{"code":"*","from":50.0,"to":62.5}]}"#;

    #[test]
    fn a_record_that_contradicts_itself_or_the_format_is_refused_by_line() {
        let line = LINE.replace('\n', " ");
        let s = Subject::from_json_line(&line).unwrap();
        assert_eq!(s.observations[1].value, Value::Below { below: 0.2 });
        assert_eq!(s.window("death:heart").unwrap().to, 62.5);
        for (what, bad) in [
            (
                "sourse",
                line.replace("\"source\"", "\"sourse\":1,\"source\""),
            ),
            ("ends", line.replace("\"to\":62.5", "\"to\":40.0")),
            (
                "before entry",
                line.replace("\"from\":50.0", "\"from\":49.0"),
            ),
            ("weight", line.replace("\"weight\":2.5", "\"weight\":0")),
        ] {
            let why = Subject::from_json_line(&bad).unwrap_err();
            assert!(why.contains(what), "{what}: {why}");
        }
        let why = parse_jsonl(&format!("{line}\n\n{{\"subject_id\":\"b\"}}\n")).unwrap_err();
        assert!(why.contains("line 3"), "{why}");
    }

    #[test]
    fn the_first_event_inside_the_window_is_the_outcome_and_the_window_end_censors() {
        let s = Subject::from_json_line(&LINE.replace('\n', " ")).unwrap();
        let hit = observed(std::slice::from_ref(&s), &["death:heart", "death:other"]);
        assert_eq!((hit[0].time, hit[0].cause), (12.5, Some(0)));
        let competing = observed(std::slice::from_ref(&s), &["death:other", "death:heart"]);
        assert_eq!(
            competing[0].cause,
            Some(1),
            "the code's place in the list is its cause"
        );
        let none = observed(std::slice::from_ref(&s), &["death:other"]);
        assert_eq!(
            (none[0].time, none[0].cause),
            (12.5, None),
            "censored at the window's end"
        );
    }

    #[test]
    fn a_served_line_is_read_at_the_times_asked_and_a_withheld_subject_has_none() {
        let times = [2.0, 5.0];
        let line = json!({
            "subject_id": "a", "times": times, "survival": [0.9, 0.7],
            "cif": {"x": [0.05, 0.2]}, "support": {"supported": true, "ood_score": 0.4, "warnings": []},
            "cif_calibrated": {"x": [null, 0.25]}, "cif_interval": {"x": [null, [0.2, 0.3]]},
        });
        let p = Prediction::from_line(&line, &times).unwrap().unwrap();
        assert_eq!((p.survival(5.0), p.cif("x", 2.0)), (Some(0.7), Some(0.05)));
        assert_eq!(
            (p.calibrated_cif("x", 2.0), p.calibrated_cif("x", 5.0)),
            (None, Some(0.25))
        );
        assert_eq!(p.cif_interval("x", 5.0), Some((0.2, 0.3)));
        assert_eq!(
            (p.cif("x", 3.0), p.cif("y", 2.0)),
            (None, None),
            "only the times asked for"
        );
        let withheld =
            json!({"subject_id": "b", "risk": "unavailable", "reason": "insufficient support"});
        assert!(Prediction::from_line(&withheld, &times).unwrap().is_none());
        let short = json!({"subject_id": "c", "survival": [0.9], "cif": {}, "support": {"supported": null}});
        assert!(
            Prediction::from_line(&short, &times).is_err(),
            "one number per time"
        );
    }

    #[test]
    fn an_ensemble_averages_its_parts_and_calibrates_only_where_all_do() {
        let times = [5.0];
        let part = |s: f64, c: f64, cal: Json| {
            let line = json!({
                "subject_id": "a", "survival": [s], "cif": {"x": [c]},
                "cif_calibrated": {"x": [cal]}, "support": {"supported": true},
            });
            Prediction::from_line(&line, &times).unwrap().unwrap()
        };
        let both = Prediction::ensemble(&[part(0.8, 0.1, json!(0.2)), part(0.6, 0.3, json!(0.4))])
            .unwrap();
        assert!((both.survival(5.0).unwrap() - 0.7).abs() < 1e-12);
        assert!((both.cif("x", 5.0).unwrap() - 0.2).abs() < 1e-12);
        assert!((both.calibrated_cif("x", 5.0).unwrap() - 0.3).abs() < 1e-12);
        let one = Prediction::ensemble(&[part(0.8, 0.1, json!(0.2)), part(0.6, 0.3, Json::Null)])
            .unwrap();
        assert_eq!(
            one.calibrated_cif("x", 5.0),
            None,
            "absent unless every part has one"
        );
        assert!(Prediction::ensemble(&[]).is_none());
    }
}
