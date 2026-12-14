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
