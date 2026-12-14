// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data-heavy terminal tools whose every table
// filters and sorts the same way, for its clients. If your team needs
// expertise in interfaces over experiment records, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A table described once: its columns, what it filters by, a row's
//! identity, cells and numbers. Filtering reads the cells a person sees and
//! sorting the numbers behind them (the cell's text where a column has no
//! number), so what is drawn is what is matched.

use super::cells::Cell;
use super::{by, filter_of, Column};
use crate::filter::{Field, Filterable};
use crate::ids::{Pane, RowId};
use crate::state::PaneState;

/// One table's description.
pub struct Spec<T: 'static> {
    /// The pane it fills.
    pub pane: Pane,
    /// Its columns.
    pub columns: &'static [Column],
    /// What it filters by.
    pub fields: &'static [Field],
    /// A row's identity.
    pub id: fn(&T) -> RowId,
    /// A row's cell in a column.
    pub cell: fn(&T, &str) -> Cell,
    /// A row's number in a column, for comparing and sorting.
    pub number: fn(&T, &str) -> Option<f64>,
}

struct Row<'a, T: 'static> {
    item: &'a T,
    spec: &'a Spec<T>,
}

impl<T> Filterable for Row<'_, T> {
    fn text(&self, field: &str) -> Option<String> {
        Some((self.spec.cell)(self.item, field).text)
    }
    fn number(&self, field: &str) -> Option<f64> {
        (self.spec.number)(self.item, field)
    }
    fn flag(&self, _: &str) -> Option<bool> {
        None
    }
    fn haystack(&self) -> String {
        self.spec
            .columns
            .iter()
            .map(|c| (self.spec.cell)(self.item, c.id).text)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The rows of `items` the pane's filter keeps, in its order.
#[must_use]
pub fn rows<'a, T>(spec: &Spec<T>, items: &'a [T], state: &PaneState) -> Vec<&'a T> {
    let filter = filter_of(spec.pane, state);
    let mut kept: Vec<&T> = items
        .iter()
        .filter(|item| {
            filter
                .as_ref()
                .is_none_or(|f| f.matches(&Row { item: *item, spec }))
        })
        .collect();
    if let Some(sort) = state.sort {
        let numeric = |item: &T| (spec.number)(item, sort.column);
        kept.sort_by(|a, b| match (numeric(a), numeric(b)) {
            (None, None) => by(
                Some((spec.cell)(a, sort.column).text),
                Some((spec.cell)(b, sort.column).text),
                sort.descending,
            ),
            (x, y) => by(x, y, sort.descending),
        });
    }
    kept
}

/// The identities of [`rows`].
#[must_use]
pub fn ids<T>(spec: &Spec<T>, items: &[T], state: &PaneState) -> Vec<RowId> {
    rows(spec, items, state)
        .into_iter()
        .map(|item| (spec.id)(item))
        .collect()
}

/// The text `/` searches in the row `id` of `items`.
#[must_use]
pub fn text_of<T>(spec: &Spec<T>, items: &[T], id: &RowId) -> String {
    items
        .iter()
        .find(|item| &(spec.id)(item) == id)
        .map(|item| Row { item, spec }.haystack())
        .unwrap_or_default()
}
