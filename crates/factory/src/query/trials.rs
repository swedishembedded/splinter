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
//!
//! A trial whose duration or tokens were not recorded matches no comparison
//! on them: an unmeasured value is not 0.

use std::io::BufRead as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::clock::parse_utc;
use splinter_core::factory::product::TrialResult;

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
    fn of(trial: TrialResult) -> Self {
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
        other => Err(refuse(&format!(
            "{other:?} is not a field (grade, status, task, model, guided, duration, tokens)"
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
        })
    }
}

/// The view of the attempt stage `stage` of `run`, refused when sealed.
fn attempt_view(run: &Path, stage: &str) -> Result<std::path::PathBuf, QueryError> {
    sealed::refuse(run, stage)?;
    let view = super::stage_dir(run, stage)?;
    if !view.join(crate::view::TRIALS_FILE).is_file() {
        return Err(QueryError::NotFound(format!(
            "{stage} holds no trials (not a committed attempt stage)"
        )));
    }
    Ok(view)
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
    let view = attempt_view(run, stage)?;
    let mut pager = Pager::new(page);
    for trial in crate::view::read_trials(&view)? {
        let row = TrialRow::of(trial?);
        if filter.matches(&row) {
            pager.push_with(|| Ok(row))?;
        }
    }
    Ok(pager.finish())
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
    let view = attempt_view(run, stage)?;
    let mut finished = None;
    for trial in crate::view::read_trials(&view)? {
        let trial = trial?;
        if trial.slot.to_string() == slot {
            finished = Some(trial);
            break;
        }
    }
    let finished =
        finished.ok_or_else(|| QueryError::NotFound(format!("{stage} has no slot {slot}")))?;
    let mut attempts = Vec::new();
    let mut chosen = None;
    let log = view.join(ATTEMPTS_FILE);
    if let Ok(file) = std::fs::File::open(&log) {
        for line in std::io::BufReader::new(file).lines() {
            let line = line.map_err(|e| QueryError::read(&log, e))?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: AttemptEntry =
                serde_json::from_str(&line).map_err(|e| QueryError::read(&log, e))?;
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
            QueryError::NotFound(format!("{stage} kept no attempt {n} of slot {slot}"))
        })?,
    };
    let (trace, trace_unreadable) = match &trial.trace {
        None => (None, None),
        Some(file) => {
            let shown = format!("{stage}/{}", file.path);
            let path = crate::view::confined(run, &shown)
                .map_err(|e| QueryError::Refused(e.to_string()))?;
            match trace::read(&path, shown, steps) {
                Ok(trace) => (Some(trace), None),
                Err(QueryError::Refused(why)) => return Err(QueryError::Refused(why)),
                Err(unreadable) => (None, Some(unreadable.to_string())),
            }
        }
    };
    Ok(TrialDetail {
        row: TrialRow::of(trial),
        attempts,
        trace,
        trace_unreadable,
    })
}
