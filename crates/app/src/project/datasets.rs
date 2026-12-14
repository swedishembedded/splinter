// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to the trial it came from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The datasets view's tables: a run's datasets beside the project's
//! snapshots, the selected dataset's filtering waterfall with each
//! exclusion reason unfolding into the trials it excluded (or the selected
//! snapshot's provenance), and a page of its records with where each came
//! from.

use super::cells::{Cell, Tone, UNMEASURED};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind, Unit};
use crate::ids::{Pane, RowId};
use crate::model::{
    DatasetSummary, ExcludedTrial, Model, RecordPage, RecordRow, RecordsAt, RunId,
    SnapshotRecordsAt, SnapshotSummary,
};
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

/// What a row of the datasets table is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetKind {
    /// A dataset stage of the run in focus.
    Stage,
    /// An immutable snapshot of the project.
    Snapshot,
}

/// One row of the datasets table: a dataset stage of the run in focus, or
/// a snapshot of the project, with only what the table shows.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetRow {
    /// Its identity.
    pub id: RowId,
    /// Which it is.
    pub kind: DatasetKind,
    /// A stage's key, a snapshot's name.
    pub name: String,
    /// What it trains.
    pub objective: String,
    /// Training records, when counted.
    pub train: Option<u64>,
    /// Validation records, when counted.
    pub validation: Option<u64>,
    /// Trials it excluded; absent for a snapshot, which keeps only what it
    /// admitted.
    pub excluded: Option<u64>,
    /// The model its records are rendered for.
    pub target: String,
    /// A snapshot's content address, shortened.
    pub digest: Option<String>,
    /// When a snapshot was committed, as a date.
    pub created: Option<String>,
    /// How many attempt stages a snapshot learned from.
    pub sources: Option<usize>,
}

/// The date of an RFC 3339 time.
fn date(time: &str) -> String {
    time.chars().take(10).collect()
}

fn row_of_stage(d: &DatasetSummary) -> DatasetRow {
    DatasetRow {
        id: RowId::Dataset(d.stage.clone()),
        kind: DatasetKind::Stage,
        name: d.stage.clone(),
        objective: d.objective.clone(),
        train: d.train,
        validation: d.validation,
        excluded: Some(excluded_total(d)),
        target: d.target.clone(),
        digest: None,
        created: None,
        sources: None,
    }
}

fn row_of_snapshot(s: &SnapshotSummary) -> DatasetRow {
    DatasetRow {
        id: RowId::Snapshot(s.id.clone()),
        kind: DatasetKind::Snapshot,
        name: s.name.clone(),
        objective: s.objective.clone(),
        train: Some(s.train),
        validation: Some(s.validation),
        excluded: None,
        target: s.target.clone(),
        digest: Some(s.short().to_owned()),
        created: Some(date(&s.created)),
        sources: Some(s.sources.len()),
    }
}

fn known(text: &Option<String>, tone: Tone) -> Cell {
    text.clone().map_or_else(
        || Cell::new(UNMEASURED, Tone::Missing),
        |text| Cell::new(text, tone),
    )
}

/// A run's datasets beside the project's snapshots.
pub const DATASETS: Spec<DatasetRow> = Spec {
    pane: Pane::Datasets,
    columns: &[
        flex("dataset", "dataset", 10),
        col("kind", "kind", 8, 1),
        col("objective", "objective", 10, 1),
        col("train", "train", 7, 0),
        col("validation", "valid", 7, 2),
        col("excluded", "excluded", 8, 0),
        col("digest", "digest", 12, 2),
        col("created", "created", 10, 3),
        col("sources", "sources", 7, 3),
        col("target", "target", 20, 3),
    ],
    fields: &[
        text("dataset"),
        text("kind"),
        text("objective"),
        text("target"),
        text("digest"),
        count("train"),
        count("excluded"),
        count("sources"),
    ],
    id: |d| d.id.clone(),
    cell: |d, c| match c {
        "dataset" => Cell::new(d.name.clone(), Tone::Plain),
        "kind" => match d.kind {
            DatasetKind::Stage => Cell::new("stage", Tone::Dim),
            DatasetKind::Snapshot => Cell::new("snapshot", Tone::Accent),
        },
        "objective" => Cell::new(d.objective.clone(), Tone::Dim),
        "train" => optional(d.train),
        "validation" => optional(d.validation),
        "excluded" => d.excluded.map_or_else(
            || Cell::new(UNMEASURED, Tone::Missing),
            |n| Cell::new(n.to_string(), if n > 0 { Tone::Warn } else { Tone::Dim }),
        ),
        "digest" => known(&d.digest, Tone::Dim),
        "created" => known(&d.created, Tone::Dim),
        "sources" => d.sources.map_or_else(
            || Cell::new(UNMEASURED, Tone::Missing),
            |n| Cell::new(n.to_string(), Tone::Plain),
        ),
        "target" => Cell::new(d.target.clone(), Tone::Dim),
        _ => Cell::new("", Tone::Plain),
    },
    number: |d, c| match c {
        "train" => d.train.map(|n| n as f64),
        "validation" => d.validation.map(|n| n as f64),
        "excluded" => d.excluded.map(|n| n as f64),
        "sources" => d.sources.map(|n| n as f64),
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
    /// One line of a snapshot's provenance, in a tone.
    Fact(usize, String, Tone),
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
        Fall::Fact(i, ..) => RowId::Line(*i),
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
        (Fall::Fact(_, text, tone), "what") => Cell::new(text.clone(), *tone),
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

/// The rows of the datasets table: the datasets of the run in focus, then
/// the project's snapshots, whichever are delivered.
#[must_use]
pub fn rows(state: &State, model: &Model) -> Vec<DatasetRow> {
    let stages = datasets(state, model)
        .and_then(Slot::value)
        .into_iter()
        .flatten()
        .map(row_of_stage);
    let snapshots = model
        .snapshots
        .value()
        .into_iter()
        .flatten()
        .map(row_of_snapshot);
    stages.chain(snapshots).collect()
}

/// The dataset stage selected in the datasets table.
#[must_use]
pub fn selected<'a>(state: &State, model: &'a Model) -> Option<&'a DatasetSummary> {
    let RowId::Dataset(stage) = state.pane(Pane::Datasets).selected? else {
        return None;
    };
    datasets(state, model)?
        .value()?
        .iter()
        .find(|d| d.stage == stage)
}

/// The snapshot selected in the datasets table.
#[must_use]
pub fn selected_snapshot<'a>(state: &State, model: &'a Model) -> Option<&'a SnapshotSummary> {
    let RowId::Snapshot(id) = state.pane(Pane::Datasets).selected? else {
        return None;
    };
    model.snapshots.value()?.iter().find(|s| s.id == id)
}

/// A snapshot's provenance as the lines of the detail pane: what it is,
/// what it was built from, and the checks it passed. What was not
/// recorded is said so, never left out.
#[must_use]
pub fn provenance(s: &SnapshotSummary) -> Vec<Fall> {
    let fact = |text: String| (text, Tone::Plain);
    let mut lines = vec![
        ("an immutable snapshot".to_owned(), Tone::Accent),
        fact(format!("snapshot {} ({})", s.short(), s.name)),
        fact(format!(
            "{} by {} for {}",
            s.objective, s.projection, s.target
        )),
        fact(format!(
            "{} training and {} validation records, committed {}",
            s.train, s.validation, s.created
        )),
    ];
    for source in &s.sources {
        let slots = if source.slots.is_empty() {
            "every trial".to_owned()
        } else {
            format!("{} trials", source.slots.len())
        };
        lines.push(fact(format!(
            "source {}/{} (product {}, {slots})",
            source.run.0, source.stage, source.product
        )));
    }
    lines.push(match &s.curation {
        Some(c) => fact(format!(
            "policy {} v{}: {} accepted traces",
            c.policy, c.version, c.accepted
        )),
        None => (
            "policy: none, no curation admitted by".to_owned(),
            Tone::Dim,
        ),
    });
    let revision = |what: &str, digest: &Option<String>| match digest {
        Some(d) => fact(format!("{what} revision {d}")),
        None => (format!("{what} revision: none honoured"), Tone::Dim),
    };
    lines.push(revision("annotation", &s.annotations));
    lines.push(revision("review", &s.reviews));
    lines.push(fact(format!("seed {}", s.seed)));
    lines.push(match &s.split {
        Some(split) => fact(format!("split: {split}")),
        None => ("split: no validation split".to_owned(), Tone::Dim),
    });
    if !s.held_out.is_empty() {
        lines.push(fact(format!("held out: {}", s.held_out.join(", "))));
    }
    if let Some(trainer) = &s.trainer {
        lines.push(fact(format!("records checked by {trainer}")));
    }
    let passed = s.checks.iter().filter(|c| c.passed).count();
    lines.push(fact(format!(
        "checks: {passed} of {} passed",
        s.checks.len()
    )));
    for c in &s.checks {
        let (verdict, tone) = if c.passed {
            ("passed", Tone::Good)
        } else {
            ("FAILED", Tone::Bad)
        };
        let note = c.note.as_ref().map_or(String::new(), |n| format!(" ({n})"));
        lines.push((format!("  {} {verdict}{note}", c.check), tone));
    }
    lines
        .into_iter()
        .enumerate()
        .map(|(i, (text, tone))| Fall::Fact(i, text, tone))
        .collect()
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

/// The key a dataset's or snapshot's records are paged under, with the
/// offset of the page shown.
fn paged_at(state: &State, key: String) -> Option<(RunId, String, u64)> {
    let run = state.location.run.clone()?;
    let offset = state
        .record_offsets
        .get(&(run.clone(), key.clone()))
        .copied()
        .unwrap_or(0);
    Some((run, key, offset))
}

/// Which page of records the view shows: the selected dataset's, at the
/// offset `state` keeps for it.
#[must_use]
pub fn records_at(state: &State, model: &Model) -> Option<RecordsAt> {
    let dataset = selected(state, model)?.stage.clone();
    let (run, dataset, offset) = paged_at(state, dataset)?;
    Some(RecordsAt {
        run,
        dataset,
        split: state.record_split,
        offset,
    })
}

/// Which page of a snapshot's records the view shows: the selected
/// snapshot's, at the offset `state` keeps for it.
#[must_use]
pub fn snapshot_records_at(state: &State, model: &Model) -> Option<SnapshotRecordsAt> {
    let id = selected_snapshot(state, model)?.id.clone();
    let (_, _, offset) = paged_at(state, RowId::Snapshot(id.clone()).dataset_key()?)?;
    Some(SnapshotRecordsAt {
        snapshot: id,
        split: state.record_split,
        offset,
    })
}

/// Where the records pane stands: the key it pages under, the offset of
/// the page shown and how many records the split holds, once known.
#[must_use]
pub fn paging(state: &State, model: &Model) -> Option<((RunId, String), u64, Option<u64>)> {
    let total = page(state, model).and_then(Slot::value).map(|p| p.total);
    let key = state.pane(Pane::Datasets).selected?.dataset_key()?;
    let (run, key, offset) = paged_at(state, key)?;
    Some(((run, key), offset, total))
}

/// The page of records on screen, as delivered: the selected dataset's or
/// the selected snapshot's.
#[must_use]
pub fn page<'a>(state: &State, model: &'a Model) -> Option<&'a Slot<RecordPage>> {
    if let Some(at) = snapshot_records_at(state, model) {
        return model.snapshot_records.get(&at);
    }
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
