// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to the trial it came from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The datasets view's tables: a run's datasets, the selected one's
//! filtering waterfall with each exclusion reason unfolding into the trials
//! it excluded, and a page of its records with where each came from.

use super::cells::{Cell, Tone, UNMEASURED};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind, Unit};
use crate::ids::{Pane, RowId};
use crate::model::{DatasetSummary, ExcludedTrial, Model, RecordPage, RecordRow, RecordsAt, RunId};
use crate::state::{PaneState, State};
use crate::value::Slot;

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

const fn count(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Number(Unit::Count),
    }
}

fn optional(n: Option<u64>) -> Cell {
    n.map_or_else(
        || Cell::new(UNMEASURED, Tone::Missing),
        |n| Cell::new(n.to_string(), Tone::Plain),
    )
}

fn excluded_total(d: &DatasetSummary) -> u64 {
    d.exclusions.iter().map(|(_, n)| n).sum()
}

/// A run's datasets.
pub const DATASETS: Spec<DatasetSummary> = Spec {
    pane: Pane::Datasets,
    columns: &[
        flex("dataset", "dataset", 10),
        col("objective", "objective", 10, 1),
        col("train", "train", 7, 0),
        col("validation", "valid", 7, 2),
        col("excluded", "excluded", 8, 0),
        col("target", "target", 20, 3),
    ],
    fields: &[
        text("dataset"),
        text("objective"),
        text("target"),
        count("train"),
        count("excluded"),
    ],
    id: |d| RowId::Dataset(d.stage.clone()),
    cell: |d, c| match c {
        "dataset" => Cell::new(d.stage.clone(), Tone::Plain),
        "objective" => Cell::new(d.objective.clone(), Tone::Dim),
        "train" => optional(d.train),
        "validation" => optional(d.validation),
        "excluded" => {
            let n = excluded_total(d);
            Cell::new(n.to_string(), if n > 0 { Tone::Warn } else { Tone::Dim })
        }
        "target" => Cell::new(d.target.clone(), Tone::Dim),
        _ => Cell::new("", Tone::Plain),
    },
    number: |d, c| match c {
        "train" => d.train.map(|n| n as f64),
        "validation" => d.validation.map(|n| n as f64),
        "excluded" => Some(excluded_total(d) as f64),
        _ => None,
    },
};

/// One row of the filtering waterfall.
#[derive(Clone, Debug, PartialEq)]
pub enum Fall {
    /// A step of the waterfall: what it counts, how many remained.
    Step(usize, String, u64),
    /// An exclusion reason, how many it excluded, whether its trials show.
    Reason(String, u64, bool),
    /// A trial an expanded reason excluded.
    Trial(ExcludedTrial),
}

/// The filtering waterfall.
pub const WATERFALL: Spec<Fall> = Spec {
    pane: Pane::Waterfall,
    columns: &[flex("what", "what", 12), col("count", "count", 8, 0)],
    fields: &[text("what"), count("count")],
    id: |f| match f {
        Fall::Step(i, ..) => RowId::Line(*i),
        Fall::Reason(reason, ..) => RowId::Exclusion(reason.clone()),
        Fall::Trial(t) => RowId::Excluded(format!("{}/{}", t.pass, t.slot)),
    },
    cell: |f, c| match (f, c) {
        (Fall::Step(_, step, _), "what") => Cell::new(step.clone(), Tone::Plain),
        (Fall::Step(_, _, n), "count") => Cell::new(n.to_string(), Tone::Plain),
        (Fall::Reason(reason, _, open), "what") => Cell::new(
            format!("{} excluded: {reason}", if *open { "-" } else { "+" }),
            Tone::Warn,
        ),
        (Fall::Reason(_, n, _), "count") => Cell::new(n.to_string(), Tone::Warn),
        (Fall::Trial(t), "what") => Cell::new(
            format!("    {} {}: {}", t.pass, t.task, t.detail),
            Tone::Dim,
        ),
        _ => Cell::new("", Tone::Plain),
    },
    number: |f, c| match (f, c) {
        (Fall::Step(_, _, n) | Fall::Reason(_, n, _), "count") => Some(*n as f64),
        _ => None,
    },
};

fn supervised(r: &RecordRow) -> String {
    if r.supervised.is_empty() {
        return "none".into();
    }
    let shown: Vec<String> = r.supervised.iter().map(u64::to_string).collect();
    format!("msgs {}", shown.join(","))
}

/// A page of a dataset's records.
pub const RECORDS: Spec<RecordRow> = Spec {
    pane: Pane::Records,
    columns: &[
        col("line", "line", 6, 0),
        col("task", "task", 18, 0),
        col("pass", "pass", 10, 2),
        col("supervised", "supervised", 12, 1),
        col("review", "review", 8, 2),
        col("messages", "msgs", 4, 3),
        flex("request", "request", 10),
    ],
    fields: &[
        text("task"),
        text("pass"),
        text("request"),
        text("review"),
        count("line"),
        count("messages"),
    ],
    id: |r| RowId::Record(r.line),
    cell: |r, c| {
        let known = |v: &Option<String>| {
            v.clone().map_or_else(
                || Cell::new(UNMEASURED, Tone::Missing),
                |v| Cell::new(v, Tone::Plain),
            )
        };
        match c {
            "line" => Cell::new(r.line.to_string(), Tone::Dim),
            "task" => known(&r.task),
            "pass" => known(&r.pass),
            "supervised" => Cell::new(supervised(r), Tone::Accent),
            "messages" => Cell::new(r.messages.to_string(), Tone::Dim),
            "request" => Cell::new(r.request.clone(), Tone::Plain),
            "review" => super::cells::review(&r.reviews),
            _ => Cell::new("", Tone::Plain),
        }
    },
    number: |r, c| match c {
        "line" => Some(r.line as f64),
        "messages" => Some(r.messages as f64),
        _ => None,
    },
};

/// The datasets of the run in focus, as delivered.
#[must_use]
pub fn datasets<'a>(state: &State, model: &'a Model) -> Option<&'a Slot<Vec<DatasetSummary>>> {
    model.datasets.get(state.location.run.as_ref()?)
}

/// The dataset selected in the datasets table.
#[must_use]
pub fn selected<'a>(state: &State, model: &'a Model) -> Option<&'a DatasetSummary> {
    let all = datasets(state, model)?.value()?;
    super::selected_in(state, Pane::Datasets, &DATASETS, all)
}

/// The waterfall of `dataset`: its steps, then each exclusion reason with
/// its trials under it when `state` has it unfolded.
#[must_use]
pub fn waterfall(dataset: &DatasetSummary, state: &PaneState) -> Vec<Fall> {
    let mut rows: Vec<Fall> = dataset
        .waterfall
        .iter()
        .enumerate()
        .map(|(i, (step, n))| Fall::Step(i, step.clone(), *n))
        .collect();
    for (reason, n) in &dataset.exclusions {
        let open = state.expanded.contains(reason);
        rows.push(Fall::Reason(reason.clone(), *n, open));
        if open {
            rows.extend(
                dataset
                    .excluded
                    .iter()
                    .filter(|t| &t.reason == reason)
                    .cloned()
                    .map(Fall::Trial),
            );
        }
    }
    rows
}

/// Which page of records the view shows: the selected dataset's, at the
/// offset `state` keeps for it.
#[must_use]
pub fn records_at(state: &State, model: &Model) -> Option<RecordsAt> {
    let run: RunId = state.location.run.clone()?;
    let dataset = selected(state, model)?.stage.clone();
    let offset = state
        .record_offsets
        .get(&(run.clone(), dataset.clone()))
        .copied()
        .unwrap_or(0);
    Some(RecordsAt {
        run,
        dataset,
        split: state.record_split,
        offset,
    })
}

/// The page of records on screen, as delivered.
#[must_use]
pub fn page<'a>(state: &State, model: &'a Model) -> Option<&'a Slot<RecordPage>> {
    model.records.get(&records_at(state, model)?)
}

/// Which dataset records `trial` became, in a line: each record with the
/// messages of it that are supervised; `None` until it is read.
#[must_use]
pub fn became(model: &Model, trial: &crate::model::TrialKey) -> Option<String> {
    let found = model.trial_records.get(trial)?.value()?;
    if found.records.is_empty() {
        return Some("became no dataset record".into());
    }
    let each: Vec<String> = found
        .records
        .iter()
        .map(|r| {
            let supervised: Vec<String> = r.supervised.iter().map(u64::to_string).collect();
            format!(
                "{} {}#{} (supervised messages {})",
                r.dataset,
                r.split.as_str(),
                r.line,
                if supervised.is_empty() {
                    "none".to_owned()
                } else {
                    supervised.join(",")
                }
            )
        })
        .collect();
    Some(format!("became {}", each.join("; ")))
}
