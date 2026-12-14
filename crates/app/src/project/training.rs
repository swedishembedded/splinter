// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training dashboards that show a whole run
// at any width without hiding a spike or a gap, for its clients. If your
// team needs expertise in monitoring model training, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The training view's projections: a stage's series as table rows, each
//! series' trend at a width, and the selected series plotted: per column its
//! minimum, maximum and mean, the gaps, the selected step and the
//! checkpoints, all placed on the same columns.

use std::cmp::Ordering;

use super::cells::{Cell, Tone, UNMEASURED};
use super::{by, filter_of, kept, Column};
use crate::filter::{Field, FieldKind, Filterable, Unit};
use crate::history::{column_of, Bucket, XAxis};
use crate::ids::Pane;
use crate::model::{Model, RunId, Series, TrainingCurves};
use crate::state::{PaneState, State};
use crate::value::Slot;

/// The series table's columns.
pub const SERIES_COLUMNS: &[Column] = &[
    super::col("series", "series", 18, 0),
    super::col("last", "last", 10, 0),
    super::col("min", "min", 10, 2),
    super::col("max", "max", 10, 2),
    super::col("gaps", "gaps", 5, 1),
    super::flex("trend", "trend", 8),
];

/// What the series table filters by.
pub const SERIES_FIELDS: &[Field] = &[
    Field {
        name: "series",
        kind: FieldKind::Text,
    },
    Field {
        name: "last",
        kind: FieldKind::Number(Unit::Plain),
    },
    Field {
        name: "gaps",
        kind: FieldKind::Number(Unit::Count),
    },
];

/// The curves on screen: the training stage in focus, as delivered.
#[must_use]
pub fn curves<'a>(state: &State, model: &'a Model) -> Option<&'a Slot<TrainingCurves>> {
    let loc = &state.location;
    model.training_of(loc.run.as_ref()?, loc.training.as_ref()?)
}

/// The series of `stage` in `run`, filtered and sorted.
#[must_use]
pub fn series<'a>(
    model: &'a Model,
    run: &RunId,
    stage: &str,
    state: &PaneState,
) -> Vec<&'a Series> {
    let Some(curves) = model.training_of(run, stage).and_then(Slot::value) else {
        return Vec::new();
    };
    let mut rows = kept(
        curves.series.iter(),
        filter_of(Pane::Series, state).as_ref(),
    );
    if let Some(sort) = state.sort {
        let d = sort.descending;
        rows.sort_by(|a, b| match sort.column {
            "series" => by(Some(&a.name), Some(&b.name), d),
            "last" => by(last(a), last(b), d),
            "min" => by(summary(a).map(|s| s.min), summary(b).map(|s| s.min), d),
            "max" => by(summary(a).map(|s| s.max), summary(b).map(|s| s.max), d),
            "gaps" => by(gaps(a), gaps(b), d),
            _ => Ordering::Equal,
        });
    }
    rows
}

/// The series selected in the series table.
#[must_use]
pub fn selected_series<'a>(state: &State, model: &'a Model) -> Option<&'a Series> {
    let crate::ids::RowId::Series(name) = state.pane(Pane::Series).selected? else {
        return None;
    };
    curves(state, model)?
        .value()?
        .series
        .iter()
        .find(|s| s.name == name)
}

fn last(series: &Series) -> Option<f64> {
    series.history.last().and_then(|s| s.value)
}

fn summary(series: &Series) -> Option<Bucket> {
    series.history.summary().filter(|b| b.count > 0)
}

fn gaps(series: &Series) -> Option<u32> {
    series.history.summary().map(|b| b.gaps)
}

/// A value as the training view shows it.
#[must_use]
pub fn number(v: f64) -> String {
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e5).contains(&a) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

/// A series' cell in a column other than its trend.
#[must_use]
pub fn series_cell(series: &Series, column: &str) -> Cell {
    let value = |v: Option<f64>| match v {
        Some(v) => Cell::new(number(v), Tone::Plain),
        None => Cell::new(UNMEASURED, Tone::Missing),
    };
    match column {
        "series" => Cell::new(series.name.clone(), Tone::Accent),
        "last" => value(last(series)),
        "min" => value(summary(series).map(|s| s.min)),
        "max" => value(summary(series).map(|s| s.max)),
        "gaps" => match gaps(series) {
            Some(0) | None => Cell::new("0", Tone::Dim),
            Some(n) => Cell::new(n.to_string(), Tone::Warn),
        },
        _ => Cell::new("", Tone::Plain),
    }
}

impl Filterable for Series {
    fn text(&self, field: &str) -> Option<String> {
        (field == "series").then(|| self.name.clone())
    }
    fn number(&self, field: &str) -> Option<f64> {
        match field {
            "last" => last(self),
            "gaps" => gaps(self).map(f64::from),
            _ => None,
        }
    }
    fn flag(&self, _: &str) -> Option<bool> {
        None
    }
    fn haystack(&self) -> String {
        self.name.clone()
    }
}

/// One column of a drawn series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    /// Nothing falls in the column.
    Empty,
    /// Every sample in it was a gap.
    Gap,
    /// Its values: smallest, mean, largest; and whether it also held gaps.
    Values {
        /// The smallest value.
        min: f64,
        /// The mean.
        mean: f64,
        /// The largest.
        max: f64,
        /// Some samples in it were gaps.
        gaps: bool,
    },
}

/// A series laid out on columns.
#[derive(Clone, Debug, PartialEq)]
pub struct Plot {
    /// One mark per column.
    pub marks: Vec<Mark>,
    /// The x range, along the axis asked for.
    pub x: (f64, f64),
    /// The y range of every value drawn; `None` when nothing has a value.
    pub y: Option<(f64, f64)>,
    /// The column of the selected step, when the curve reaches it.
    pub selected: Option<usize>,
    /// The columns of the evaluated checkpoints.
    pub checkpoints: Vec<usize>,
}

/// `series` of `curves` laid out on `width` columns along `axis`; `None`
/// when nothing in it has a place on that axis (no wall-clock time
/// reported, say).
#[must_use]
pub fn plot(curves: &TrainingCurves, series: &Series, axis: XAxis, width: usize) -> Option<Plot> {
    let x = series.history.x_range(axis)?;
    let columns = series.history.columns(axis, x, width);
    let marks: Vec<Mark> = columns
        .iter()
        .map(|c| match c {
            None => Mark::Empty,
            Some(b) => match b.mean() {
                None => Mark::Gap,
                Some(mean) => Mark::Values {
                    min: b.min,
                    mean,
                    max: b.max,
                    gaps: b.gaps > 0,
                },
            },
        })
        .collect();
    let y = marks
        .iter()
        .fold(None, |acc: Option<(f64, f64)>, m| match m {
            Mark::Values { min, max, .. } => {
                Some(acc.map_or((*min, *max), |(lo, hi)| (lo.min(*min), hi.max(*max))))
            }
            _ => acc,
        });
    // A step is placed by the first sample at or after it, so a mark lands
    // where the curve shows that step on either axis.
    let place = |step: u64| -> Option<usize> {
        let at = match axis {
            XAxis::Step => step as f64,
            XAxis::Clock => {
                series
                    .history
                    .buckets()
                    .find(|b| b.last_step >= step)?
                    .first_elapsed?
            }
        };
        column_of(at, x, width)
    };
    let mut checkpoints: Vec<usize> = curves
        .checkpoints
        .iter()
        .filter_map(|s| place(*s))
        .collect();
    checkpoints.dedup();
    Some(Plot {
        marks,
        x,
        y,
        selected: curves.selected_step.and_then(place),
        checkpoints,
    })
}

/// How full each column of a trend is, in eighths (0 to 8), from its
/// largest value so a spike shows; `None` for a gap, `Some(0)` for nothing.
#[must_use]
pub fn trend(series: &Series, axis: XAxis, width: usize) -> Vec<Option<u8>> {
    let Some(x) = series.history.x_range(axis) else {
        return vec![Some(0); width];
    };
    let columns = series.history.columns(axis, x, width);
    let range = columns.iter().flatten().filter(|b| b.count > 0).fold(
        None,
        |acc: Option<(f64, f64)>, b| {
            Some(acc.map_or((b.min, b.max), |(lo, hi)| (lo.min(b.min), hi.max(b.max))))
        },
    );
    columns
        .iter()
        .map(|c| match c {
            None => Some(0),
            Some(b) if b.count == 0 => None,
            Some(b) => {
                let (lo, hi) = range.unwrap_or((b.max, b.max));
                let share = if hi > lo {
                    (b.max - lo) / (hi - lo)
                } else {
                    0.5
                };
                Some(1 + (share * 7.0).round() as u8)
            }
        })
        .collect()
}
