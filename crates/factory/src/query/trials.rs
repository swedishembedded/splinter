// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent evaluations whose every trial can be
// found, filtered and opened down to the tool call, for its clients. If your
// team needs expertise in agent evaluation at scale, you can procure our
// services by sending an email to info@swedishembedded.com.

//! An attempt stage's trials, read a line at a time: by page under a small
//! typed filter, or one trial (its final attempt or any earlier one) with its
//! trace.
//!
//! **The filter** is terms separated by spaces, every one of which must
//! hold; a term is `FIELD OP VALUE` with no space inside:
//!
//! | field | ops | value |
//! |---|---|---|
//! | `grade` | `=` `!=` | `passed`, `failed` (counted, not passed) or `uncounted` |
//! | `status` | `=` `!=` | how the trial ended (`graded`, `timeout`, `model_error`, ...) |
//! | `task`, `model` | `=` `!=` `~` (contains) | text |
//! | `guided` | `=` `!=` | `true` or `false` |
//! | `duration` | `<` `<=` `>` `>=` `=` `!=` | seconds, or a number with `s`, `m` or `h` |
//! | `tokens` | `<` `<=` `>` `>=` `=` `!=` | prompt plus completion tokens |
//! | `interventions` | `<` `<=` `>` `>=` `=` `!=` | corrections a person sent through its live session |
//!
//! A trial whose duration, tokens or interventions were not recorded matches
//! no comparison on them: an unmeasured value is not 0.

use std::io::BufRead as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::clock::parse_utc;
use splinter_core::factory::product::TrialResult;
use splinter_store::factory::products::{ProductManifest, ProductStore};

use super::trace::{self, Trace};
use super::{sealed, Page, Paged, Pager, QueryError};
use crate::run::rollout::{AttemptEntry, ATTEMPTS_FILE};

/// A trial with what is derived from it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialRow {
    /// The trial, as the stage committed it.
    pub trial: TrialResult,
    /// Its wall-clock seconds, from its recorded start and finish.
    pub seconds: Option<f64>,
    /// Its prompt plus completion tokens, when both were recorded.
    pub tokens: Option<u64>,
}

impl TrialRow {
    pub(super) fn of(trial: TrialResult) -> Self {
        let seconds = trial
            .started_at
            .as_deref()
            .and_then(parse_utc)
            .zip(trial.finished_at.as_deref().and_then(parse_utc))
            .map(|(start, end)| end - start);
        let tokens = trial
            .usage
            .prompt_tokens
            .zip(trial.usage.completion_tokens)
            .map(|(p, c)| p + c);
        Self {
            trial,
            seconds,
            tokens,
        }
    }
}

/// One trial with its trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialDetail {
    /// The trial and what is derived from it.
    pub row: TrialRow,
    /// Every attempt number the stage kept for the slot, in order.
    pub attempts: Vec<u32>,
    /// Its trace, when it has one that reads.
    pub trace: Option<Trace>,
    /// Why its trace could not be read, when it has one that does not (a
    /// corrupt trace is kept as evidence and quarantined from training).
    pub trace_unreadable: Option<String>,
}

/// Why a filter does not parse.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("filter term {term:?}: {reason}")]
pub struct FilterError {
    /// The term.
    pub term: String,
    /// What is wrong with it.
    pub reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Contains,
}

impl Op {
    fn holds(self, ordering: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::{Equal, Greater, Less};
        match self {
            Self::Eq => ordering == Equal,
            Self::Ne => ordering != Equal,
            Self::Lt => ordering == Less,
            Self::Le => ordering != Greater,
            Self::Gt => ordering == Greater,
            Self::Ge => ordering != Less,
            Self::Contains => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Term {
    Grade(Op, String),
    Status(Op, String),
    Task(Op, String),
    Model(Op, String),
    Guided(Op, bool),
    Duration(Op, f64),
    Tokens(Op, u64),
    Interventions(Op, u32),
}

/// A parsed trial filter (see the module's grammar); the empty filter
/// matches every trial.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrialFilter {
    terms: Vec<Term>,
}

impl std::str::FromStr for TrialFilter {
    type Err = FilterError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        text.split_whitespace()
            .map(term)
            .collect::<Result<_, _>>()
            .map(|terms| Self { terms })
    }
}

fn term(text: &str) -> Result<Term, FilterError> {
    let refuse = |reason: &str| FilterError {
        term: text.to_owned(),
        reason: reason.to_owned(),
    };
    let at = text
        .find(['=', '!', '<', '>', '~'])
        .ok_or_else(|| refuse("no operator (= != < <= > >= ~)"))?;
    let (field, rest) = text.split_at(at);
    let (op, value) = [
        ("!=", Op::Ne),
        ("<=", Op::Le),
        (">=", Op::Ge),
        ("=", Op::Eq),
        ("<", Op::Lt),
        (">", Op::Gt),
        ("~", Op::Contains),
    ]
    .into_iter()
    .find_map(|(symbol, op)| rest.strip_prefix(symbol).map(|value| (op, value)))
    .ok_or_else(|| refuse("no operator (= != < <= > >= ~)"))?;
    if value.is_empty() {
        return Err(refuse("no value"));
    }
    let equality = |allowed: &[Op]| {
        if allowed.contains(&op) {
            Ok(())
        } else {
            Err(refuse(&format!("{field} does not take this operator")))
        }
    };
    let text_ops = [Op::Eq, Op::Ne, Op::Contains];
    let order_ops = [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge];
    match field {
        "grade" => {
            equality(&[Op::Eq, Op::Ne])?;
            if !matches!(value, "passed" | "failed" | "uncounted") {
                return Err(refuse("a grade is passed, failed or uncounted"));
            }
            Ok(Term::Grade(op, value.to_owned()))
        }
        "status" => {
            equality(&[Op::Eq, Op::Ne])?;
            Ok(Term::Status(op, value.to_owned()))
        }
        "task" => equality(&text_ops).map(|()| Term::Task(op, value.to_owned())),
        "model" => equality(&text_ops).map(|()| Term::Model(op, value.to_owned())),
        "guided" => {
            equality(&[Op::Eq, Op::Ne])?;
            let flag = value
                .parse()
                .map_err(|_| refuse("guided is true or false"))?;
            Ok(Term::Guided(op, flag))
        }
        "duration" => {
            equality(&order_ops)?;
            let (number, unit) = match value.char_indices().last() {
                Some((at, 's')) => (&value[..at], 1.0),
                Some((at, 'm')) => (&value[..at], 60.0),
                Some((at, 'h')) => (&value[..at], 3600.0),
                _ => (value, 1.0),
            };
            let seconds: f64 = number
                .parse()
                .map_err(|_| refuse("a duration is a number of s, m or h"))?;
            if !seconds.is_finite() || seconds < 0.0 {
                return Err(refuse("a duration is a number of s, m or h"));
            }
            Ok(Term::Duration(op, seconds * unit))
        }
        "tokens" => {
            equality(&order_ops)?;
            let tokens = value
                .parse()
                .map_err(|_| refuse("tokens is a whole number"))?;
            Ok(Term::Tokens(op, tokens))
        }
        "interventions" => {
            equality(&order_ops)?;
            let count = value
                .parse()
                .map_err(|_| refuse("interventions is a whole number"))?;
            Ok(Term::Interventions(op, count))
        }
        other => Err(refuse(&format!(
            "{other:?} is not a field (grade, status, task, model, guided, duration, tokens, interventions)"
        ))),
    }
}

fn text_holds(op: Op, actual: &str, wanted: &str) -> bool {
    match op {
        Op::Contains => actual.contains(wanted),
        _ => op.holds(actual.cmp(wanted)),
    }
}

impl TrialFilter {
    /// Whether `row` matches every term.
    #[must_use]
    pub fn matches(&self, row: &TrialRow) -> bool {
        let trial = &row.trial;
        self.terms.iter().all(|term| match term {
            Term::Grade(op, wanted) => {
                let grade = match (trial.grade.counted, trial.grade.passed) {
                    (false, _) => "uncounted",
                    (true, Some(true)) => "passed",
                    (true, _) => "failed",
                };
                op.holds(grade.cmp(wanted.as_str()))
            }
            Term::Status(op, wanted) => {
                let status = serde_json::to_value(trial.grade.status)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default();
                op.holds(status.as_str().cmp(wanted.as_str()))
            }
            Term::Task(op, wanted) => text_holds(*op, &trial.task, wanted),
            Term::Model(op, wanted) => trial
                .model
                .as_deref()
                .is_some_and(|model| text_holds(*op, model, wanted)),
            Term::Guided(op, wanted) => op.holds(trial.guided.cmp(wanted)),
            Term::Duration(op, wanted) => row
                .seconds
                .and_then(|s| s.partial_cmp(wanted))
                .is_some_and(|ordering| op.holds(ordering)),
            Term::Tokens(op, wanted) => row.tokens.is_some_and(|t| op.holds(t.cmp(wanted))),
            Term::Interventions(op, wanted) => trial
                .live
                .as_ref()
                .and_then(|live| live.interventions)
                .is_some_and(|n| op.holds(n.cmp(wanted))),
        })
    }
}

/// Where an attempt stage's files are read from: its view in the run, or
/// a product in the run's store (an evaluation arm, viewed nowhere).
pub(super) enum Source<'a> {
    /// The view of the stage `stage` of the run `run`.
    View {
        /// The run.
        run: &'a Path,
        /// The stage key.
        stage: &'a str,
    },
    /// The product `manifest` of `store`, shown as `shown`.
    Product {
        /// The run's store.
        store: &'a ProductStore,
        /// The product.
        manifest: ProductManifest,
        /// How its paths are shown.
        shown: String,
    },
}

impl Source<'_> {
    /// How the file `path` of the source is named in a message.
    fn shown(&self, path: &str) -> String {
        match self {
            Self::View { stage, .. } => format!("{stage}/{path}"),
            Self::Product { shown, .. } => format!("{shown}/{path}"),
        }
    }

    /// The file `path` of the source, `None` when it has none. A view's
    /// path is confined to the run.
    fn open(&self, path: &str) -> Result<Option<Box<dyn std::io::Read>>, QueryError> {
        let shown = self.shown(path);
        match self {
            Self::View { run, .. } => {
                let file = crate::view::confined(run, &shown)
                    .map_err(|e| QueryError::Refused(e.to_string()))?;
                match std::fs::File::open(&file) {
                    Ok(f) => Ok(Some(Box::new(f))),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(e) => Err(QueryError::read(&file, e)),
                }
            }
            Self::Product {
                store, manifest, ..
            } => {
                let Some(entry) = manifest.files.iter().find(|f| f.path == path) else {
                    return Ok(None);
                };
                store
                    .open(&entry.digest)
                    .map(|f| Some(Box::new(f) as Box<dyn std::io::Read>))
                    .map_err(|e| QueryError::read(Path::new(&shown), e))
            }
        }
    }

    /// The lines of the file `path` that are not blank, each parsed.
    fn lines<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
    ) -> Result<Option<impl Iterator<Item = Result<T, QueryError>>>, QueryError> {
        let shown = self.shown(path);
        Ok(self.open(path)?.map(move |file| {
            std::io::BufReader::new(file)
                .lines()
                .filter(|line| !line.as_ref().is_ok_and(|l| l.trim().is_empty()))
                .map(move |line| {
                    let line = line.map_err(|e| QueryError::read(Path::new(&shown), e))?;
                    serde_json::from_str(&line).map_err(|e| QueryError::read(Path::new(&shown), e))
                })
        }))
    }

    /// The source's trials, refused when it holds none.
    pub(super) fn trials(
        &self,
    ) -> Result<impl Iterator<Item = Result<TrialResult, QueryError>>, QueryError> {
        self.lines(crate::view::TRIALS_FILE)?.ok_or_else(|| {
            QueryError::NotFound(format!(
                "{} holds no trials (not a committed attempt stage)",
                self.shown("").trim_end_matches('/')
            ))
        })
    }
}

/// The trials of `source` that `filter` matches, by `page`, in slot order.
pub(super) fn trials_in(
    source: &Source<'_>,
    page: Page,
    filter: &TrialFilter,
) -> Result<Paged<TrialRow>, QueryError> {
    let mut pager = Pager::new(page);
    for trial in source.trials()? {
        let row = TrialRow::of(trial?);
        if filter.matches(&row) {
            pager.push_with(|| Ok(row))?;
        }
    }
    Ok(pager.finish())
}

/// The trial of the slot `slot` of `source`: its final attempt, or the
/// attempt `attempt` when given, with its trace's steps by `steps`.
pub(super) fn trial_in(
    source: &Source<'_>,
    slot: &str,
    attempt: Option<u32>,
    steps: Page,
) -> Result<TrialDetail, QueryError> {
    let mut finished = None;
    for trial in source.trials()? {
        let trial = trial?;
        if trial.slot.to_string() == slot {
            finished = Some(trial);
            break;
        }
    }
    let label = source.shown("");
    let label = label.trim_end_matches('/');
    let finished =
        finished.ok_or_else(|| QueryError::NotFound(format!("{label} has no slot {slot}")))?;
    let mut attempts = Vec::new();
    let mut chosen = None;
    if let Some(entries) = source.lines::<AttemptEntry>(ATTEMPTS_FILE)? {
        for entry in entries {
            let entry = entry?;
            if entry.trial.slot.to_string() != slot {
                continue;
            }
            attempts.push(entry.trial.attempt);
            if Some(entry.trial.attempt) == attempt {
                chosen = Some(entry.trial);
            }
        }
    }
    if attempts.is_empty() {
        attempts.push(finished.attempt);
    }
    let trial = match attempt {
        None => finished,
        Some(n) if n == finished.attempt => finished,
        Some(n) => chosen.ok_or_else(|| {
            QueryError::NotFound(format!("{label} kept no attempt {n} of slot {slot}"))
        })?,
    };
    let (trace, trace_unreadable) = match &trial.trace {
        None => (None, None),
        Some(file) => match source.open(&file.path) {
            Err(QueryError::Refused(why)) => return Err(QueryError::Refused(why)),
            Ok(Some(reader)) => match trace::read(reader, source.shown(&file.path), steps) {
                Ok(trace) => (Some(trace), None),
                Err(QueryError::Refused(why)) => return Err(QueryError::Refused(why)),
                Err(unreadable) => (None, Some(unreadable.to_string())),
            },
            Ok(None) => (
                None,
                Some(format!("{} is missing", source.shown(&file.path))),
            ),
            Err(unreadable) => (None, Some(unreadable.to_string())),
        },
    };
    Ok(TrialDetail {
        row: TrialRow::of(trial),
        attempts,
        trace,
        trace_unreadable,
    })
}

/// The attempt stage `stage` of `run` as a source, refused when sealed.
fn attempt_view<'a>(run: &'a Path, stage: &'a str) -> Result<Source<'a>, QueryError> {
    sealed::refuse(run, stage)?;
    super::stage_dir(run, stage)?;
    Ok(Source::View { run, stage })
}

/// The trials of the attempt stage `stage` of `run` that `filter` matches,
/// by `page`, in the stage's slot order.
///
/// # Errors
/// The stage is sealed, outside the run or holds no trials, or a line is not
/// a trial.
pub fn trials(
    run: &Path,
    stage: &str,
    page: Page,
    filter: &TrialFilter,
) -> Result<Paged<TrialRow>, QueryError> {
    trials_in(&attempt_view(run, stage)?, page, filter)
}

/// The trial of the slot `slot` (`pass/task/index`, as a trial names its
/// slot) of the attempt stage `stage` of `run`: its final attempt, or the
/// attempt `attempt` when given, with its trace's steps by `steps`.
///
/// # Errors
/// The stage is sealed, outside the run or holds no trials; the slot or the
/// attempt is not there; the trace path leads outside the run.
pub fn trial(
    run: &Path,
    stage: &str,
    slot: &str,
    attempt: Option<u32>,
    steps: Page,
) -> Result<TrialDetail, QueryError> {
    trial_in(&attempt_view(run, stage)?, slot, attempt, steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(live: serde_json::Value) -> TrialRow {
        let zero = format!("blake3:{}", "0".repeat(64));
        let mut trial = serde_json::json!({
            "schema": "splinter.trial/1",
            "slot": {"pass": "p", "task": "t", "slot": 0},
            "attempt": 0, "task": "t", "task_digest": zero,
            "agent": {"name": "sven", "version": null, "invocation": zero},
            "grade": {"status": "graded", "cause": null, "counted": true, "score": 1.0,
                      "passed": true, "metrics": {}, "vetoes": []},
            "native_dir": "x"
        });
        if !live.is_null() {
            trial["live"] = live;
        }
        TrialRow::of(serde_json::from_value(trial).unwrap())
    }

    #[test]
    fn trials_are_filtered_by_how_often_a_person_intervened_and_an_uncounted_trial_matches_no_comparison(
    ) {
        let corrected = row(serde_json::json!({"session_id": "s", "interventions": 2}));
        let autonomous = row(serde_json::json!({"session_id": "s", "interventions": 0}));
        let unknown = row(serde_json::json!({"unavailable": "no socket"}));
        let any: TrialFilter = "interventions>0".parse().unwrap();
        assert!(any.matches(&corrected));
        assert!(!any.matches(&autonomous));
        assert!(!any.matches(&unknown));
        let none: TrialFilter = "interventions=0".parse().unwrap();
        assert!(none.matches(&autonomous) && !none.matches(&unknown));
        assert!("interventions~2".parse::<TrialFilter>().is_err());
    }
}
