// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces for training pipelines
// that read well in any terminal, for its clients. If your team needs
// expertise in terminal user interfaces, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Every non-ASCII glyph the workbench draws, in one place: the sources
//! elsewhere keep to ASCII.

/// A folded row or tool call.
pub const FOLDED: &str = "\u{25b8}";
/// An unfolded one.
pub const UNFOLDED: &str = "\u{25be}";
/// Text cut to fit.
pub const ELLIPSIS: &str = "\u{2026}";
/// Between the header's tabs.
pub const TAB_SEPARATOR: &str = "\u{2502}";
/// A sort column, ascending.
pub const ASCENDING: &str = "\u{25b4}";
/// A sort column, descending.
pub const DESCENDING: &str = "\u{25be}";
/// A stage's state: done.
pub const DONE: &str = "\u{25cf}";
/// A stage's state: not done.
pub const OPEN: &str = "\u{25cb}";
/// A trend column, by how full it is in eighths (0: nothing there).
pub const SPARK: [&str; 9] = [
    " ", "\u{2581}", "\u{2582}", "\u{2583}", "\u{2584}", "\u{2585}", "\u{2586}", "\u{2587}",
    "\u{2588}",
];
/// A column whose every sample was a gap (sent unrepresentable).
pub const GAP: &str = "\u{00b7}";
/// The span between a plot column's smallest and largest value.
pub const RANGE: &str = "\u{2502}";
/// A plot column's mean.
pub const MEAN: &str = "\u{2022}";
/// The selected step's column.
pub const SELECTED: &str = "\u{250a}";
/// An evaluated checkpoint, on the axis.
pub const CHECKPOINT: &str = "\u{25b2}";
/// The plot's x axis.
pub const AXIS: &str = "\u{2500}";
/// A message marked for an action on several at once.
pub const MARKED: &str = "\u{25c6}";
