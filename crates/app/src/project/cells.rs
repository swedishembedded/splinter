// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment tables that keep measured,
// missing and stale values apart, for its clients. If your team needs
// expertise in reporting machine-learning results, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Table cells: each value as text with a tone, and each row as the filter
//! language reads it.

use splinter_sdk::vocabulary::clock::civil_from_days;

use crate::filter::Filterable;
use crate::model::{
    standing, standing_word, Decision, EventRow, Origin, ReviewMark, Reviewed, RunProgress,
    RunSummary, Stage, StageState, TrialRow,
};
use crate::value::{Reading, Slot};

/// How a cell is drawn; the renderer maps a tone to a style.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    /// Ordinary text.
    Plain,
    /// Less important.
    Dim,
    /// A success.
    Good,
    /// A failure.
    Bad,
    /// Needs attention.
    Warn,
    /// A title or a role.
    Accent,
    /// A value that is not there: pending, unmeasured or unknown.
    Missing,
    /// A value whose last refresh failed.
    Stale,
    /// What a refinement leaves out: drawn struck through.
    Struck,
}

/// The marker of a value being read.
pub const PENDING: &str = "...";
/// The marker of a value nobody measured.
pub const UNMEASURED: &str = "n/m";
/// The marker of a value that cannot be known.
pub const UNKNOWN: &str = "?";
/// Appended to a value whose last refresh failed.
pub const STALE: &str = "~";

/// One cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    /// What it says.
    pub text: String,
    /// How it is drawn.
    pub tone: Tone,
}

impl Cell {
    /// A cell of `text` in `tone`.
    pub fn new(text: impl Into<String>, tone: Tone) -> Self {
        Self {
            text: text.into(),
            tone,
        }
    }
}

/// `reading` written by `show`, or its marker.
pub fn reading<T>(reading: &Reading<T>, show: impl Fn(&T) -> String) -> Cell {
    match reading {
        Reading::Measured(v) => Cell::new(show(v), Tone::Plain),
        Reading::Stale(v) => Cell::new(format!("{}{STALE}", show(v)), Tone::Stale),
        Reading::Pending => Cell::new(PENDING, Tone::Missing),
        Reading::Unmeasured => Cell::new(UNMEASURED, Tone::Missing),
        Reading::Unknown(_) => Cell::new(UNKNOWN, Tone::Missing),
    }
}

/// What a slot holds, as one line: its marker while pending or failed.
pub fn slot_marker<T>(slot: Option<&Slot<T>>) -> Option<Cell> {
    match slot {
        None | Some(Slot::Pending) => Some(Cell::new(format!("reading {PENDING}"), Tone::Missing)),
        Some(Slot::Failed(e)) => Some(Cell::new(format!("cannot be read: {e}"), Tone::Bad)),
        Some(Slot::Ready(_) | Slot::Stale(..)) => None,
    }
}

/// Seconds as `42.0s`, `3m05s` or `1h02m`.
#[must_use]
pub fn seconds(s: f64) -> String {
    if s < 60.0 {
        format!("{s:.1}s")
    } else if s < 3600.0 {
        let whole = s.round() as u64;
        format!("{}m{:02}s", whole / 60, whole % 60)
    } else {
        let whole = s.round() as u64;
        format!("{}h{:02}m", whole / 3600, (whole % 3600) / 60)
    }
}

/// A count as `950`, `1.2k` or `3.4M`.
#[must_use]
pub fn count(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else if n < 1_000_000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        format!("{:.1}M", n as f64 / 1e6)
    }
}

/// Seconds since the epoch as `YYYY-MM-DD HH:MM:SS` (UTC).
#[must_use]
pub fn utc(epoch: u64) -> String {
    let (year, month, day) = civil_from_days((epoch / 86_400) as i64);
    let rem = epoch % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// A trial's cell in `column`.
#[must_use]
pub fn trial_cell(row: &TrialRow, column: &str) -> Cell {
    match column {
        "task" => Cell::new(row.key.task.clone(), Tone::Plain),
        "slot" => Cell::new(format!("#{}.{}", row.key.slot, row.key.attempt), Tone::Dim),
        "status" => Cell::new(
            row.status.clone(),
            if row.status == "graded" {
                Tone::Plain
            } else {
                Tone::Warn
            },
        ),
        "passed" => match row.passed {
            Some(true) => Cell::new("yes", Tone::Good),
            Some(false) => Cell::new("no", Tone::Bad),
            None => Cell::new("n/c", Tone::Dim),
        },
        "reward" => reading(&row.score, |v| format!("{v:.2}")),
        "review" => review(&row.reviews),
        "time" => reading(&row.seconds, |v| seconds(*v)),
        "tokens" => reading(&row.tokens, |v| count(*v)),
        "model" => row.model.clone().map_or_else(
            || Cell::new(UNMEASURED, Tone::Missing),
            |m| Cell::new(m, Tone::Dim),
        ),
        "started" => row.started.clone().map_or_else(
            || Cell::new(UNMEASURED, Tone::Missing),
            |s| Cell::new(s, Tone::Dim),
        ),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The decision that stands among `marks`, with its tone: `none` (dim)
/// when nobody decided anything.
#[must_use]
pub fn review(marks: &[ReviewMark]) -> Cell {
    let tone = match standing(marks) {
        Some(Decision::Approved) => Tone::Good,
        Some(Decision::Rejected) => Tone::Bad,
        Some(Decision::Note) => Tone::Accent,
        None => Tone::Dim,
    };
    Cell::new(standing_word(marks), tone)
}

/// Each of `marks` in a line: the decision, what it was recorded about
/// when not the thing itself, the note and who decided.
#[must_use]
pub fn review_lines(marks: &[ReviewMark]) -> Vec<Cell> {
    marks
        .iter()
        .map(|m| {
            let about = match &m.about {
                Reviewed::Trial | Reviewed::Record => String::new(),
                Reviewed::Task => " (its task)".to_owned(),
                Reviewed::File(path) => format!(" ({path})"),
            };
            let note = if m.note.is_empty() {
                String::new()
            } else {
                format!(": {}", m.note)
            };
            let by = if m.reviewer.is_empty() {
                String::new()
            } else {
                format!(" - {}", m.reviewer)
            };
            let tone = match m.decision {
                Decision::Approved => Tone::Good,
                Decision::Rejected => Tone::Bad,
                Decision::Note => Tone::Accent,
            };
            Cell::new(format!("{}{about}{note}{by}", m.decision.as_str()), tone)
        })
        .collect()
}

/// A run's progress in words, with its tone.
#[must_use]
pub fn progress(p: &RunProgress) -> Cell {
    match p {
        RunProgress::Finished => Cell::new("finished", Tone::Good),
        RunProgress::Halted => Cell::new("halted", Tone::Warn),
        RunProgress::Failed => Cell::new("failed", Tone::Bad),
        RunProgress::Unfinished => Cell::new("unfinished", Tone::Warn),
        RunProgress::Unknown(_) => Cell::new(UNKNOWN, Tone::Missing),
    }
}

/// A run's cell in `column`.
#[must_use]
pub fn run_cell(run: &RunSummary, column: &str) -> Cell {
    match column {
        "run" => Cell::new(run.id.0.clone(), Tone::Plain),
        "recipe" => reading(&run.recipe, Clone::clone),
        "state" => progress(&run.progress),
        "stages" => Cell::new(
            format!("{}/{}", run.stages.completed, run.stages.total),
            Tone::Plain,
        ),
        "failed" => Cell::new(
            run.stages.failed.to_string(),
            if run.stages.failed > 0 {
                Tone::Bad
            } else {
                Tone::Dim
            },
        ),
        "from" => reading(&run.source, |source| source.name().to_owned()),
        _ => Cell::new("", Tone::Plain),
    }
}

/// An event's cell in `column`.
#[must_use]
pub fn event_cell(event: &EventRow, column: &str) -> Cell {
    match column {
        "time" => reading(&event.at, |at| utc(*at)),
        "kind" => Cell::new(event.kind.clone(), Tone::Accent),
        "subject" => Cell::new(event.subject.clone(), Tone::Plain),
        "detail" => Cell::new(event.detail.clone(), Tone::Dim),
        _ => Cell::new("", Tone::Plain),
    }
}

/// A stage's state in words, with its tone.
#[must_use]
pub fn stage_state(state: &StageState) -> Cell {
    match state {
        StageState::Waiting => Cell::new("waiting", Tone::Dim),
        StageState::Running => Cell::new("running", Tone::Warn),
        StageState::Completed => Cell::new("done", Tone::Good),
        StageState::Failed => Cell::new("failed", Tone::Bad),
        StageState::Other(s) => Cell::new(s.clone(), Tone::Warn),
    }
}

/// Where a stage's product came from, in words.
#[must_use]
pub fn origin(origin: &Origin) -> Cell {
    match origin {
        Origin::Computed => Cell::new("computed", Tone::Plain),
        Origin::Reused => Cell::new("reused", Tone::Dim),
        Origin::Forked(from) => Cell::new(format!("forked from {from}"), Tone::Accent),
        Origin::Halted(why) => Cell::new(format!("halted: {why}"), Tone::Warn),
        Origin::None => Cell::new("", Tone::Dim),
        Origin::Unknown => Cell::new(UNKNOWN, Tone::Missing),
    }
}

fn origin_word(origin: &Origin) -> &'static str {
    match origin {
        Origin::Computed => "computed",
        Origin::Reused => "reused",
        Origin::Forked(_) => "forked",
        Origin::Halted(_) => "halted",
        Origin::None => "none",
        Origin::Unknown => "unknown",
    }
}

impl Filterable for TrialRow {
    fn text(&self, field: &str) -> Option<String> {
        match field {
            "task" => Some(self.key.task.clone()),
            "status" => Some(self.status.clone()),
            "model" => self.model.clone(),
            "agent" => Some(self.agent.clone()),
            "review" => Some(standing_word(&self.reviews).to_owned()),
            _ => None,
        }
    }
    fn number(&self, field: &str) -> Option<f64> {
        match field {
            "reward" => self.score.value().copied(),
            "duration" => self.seconds.value().copied(),
            "tokens" => self.tokens.value().map(|t| *t as f64),
            "slot" => Some(f64::from(self.key.slot)),
            "attempt" => Some(f64::from(self.key.attempt)),
            _ => None,
        }
    }
    fn flag(&self, field: &str) -> Option<bool> {
        match field {
            "passed" => self.passed,
            "trace" => Some(self.has_trace),
            _ => None,
        }
    }
    fn haystack(&self) -> String {
        format!(
            "{} {} {} {}",
            self.key.task,
            self.status,
            self.model.as_deref().unwrap_or(""),
            self.agent
        )
    }
}

impl Filterable for RunSummary {
    fn text(&self, field: &str) -> Option<String> {
        match field {
            "run" => Some(self.id.0.clone()),
            "recipe" => self.recipe.value().cloned(),
            "state" => Some(progress(&self.progress).text),
            "from" => self.source.value().map(|source| source.name().to_owned()),
            _ => None,
        }
    }
    fn number(&self, field: &str) -> Option<f64> {
        match field {
            "failed" => Some(self.stages.failed as f64),
            "stages" => Some(self.stages.total as f64),
            _ => None,
        }
    }
    fn flag(&self, _: &str) -> Option<bool> {
        None
    }
    fn haystack(&self) -> String {
        format!(
            "{} {}",
            self.id.0,
            self.recipe.value().map_or("", String::as_str)
        )
    }
}

impl Filterable for EventRow {
    fn text(&self, field: &str) -> Option<String> {
        match field {
            "kind" => Some(self.kind.clone()),
            "subject" => Some(self.subject.clone()),
            "detail" => Some(self.detail.clone()),
            _ => None,
        }
    }
    fn number(&self, _: &str) -> Option<f64> {
        None
    }
    fn flag(&self, _: &str) -> Option<bool> {
        None
    }
    fn haystack(&self) -> String {
        format!("{} {} {}", self.kind, self.subject, self.detail)
    }
}

impl Filterable for Stage {
    fn text(&self, field: &str) -> Option<String> {
        match field {
            "key" => Some(self.key.clone()),
            "state" => Some(stage_state(&self.state).text),
            "origin" => Some(origin_word(&self.origin).to_owned()),
            "operation" => self.operation.clone(),
            _ => None,
        }
    }
    fn number(&self, _: &str) -> Option<f64> {
        None
    }
    fn flag(&self, field: &str) -> Option<bool> {
        (field == "trials").then_some(self.has_trials)
    }
    fn haystack(&self) -> String {
        format!(
            "{} {} {}",
            self.key,
            self.operation.as_deref().unwrap_or(""),
            self.error.as_deref().unwrap_or("")
        )
    }
}
