// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where a working's quotes stand in the text they quote, over the numbers
//! as [`splinter_core::numbers`] reads them.

use std::ops::Range;

use splinter_core::numbers::{sole_number, written_numbers};

/// The numbers `text` states, in order.
#[must_use]
pub fn operands(text: &str) -> Vec<f64> {
    splinter_core::numbers::numbers(text)
}

/// The number a reference states and the decimals it writes.
pub(super) fn reference_number(reference: &str) -> Option<(f64, usize)> {
    sole_number(reference)
}

/// Where the number of `quote` is written in `text`, at each place the quote
/// occurs word for word as that number: neither it nor a number or word of
/// `text` is cut short (`5` is not in `250` or `UART-2`, `40 m` is not in
/// `40 mA`).
pub(super) fn quote_sites(text: &str, quote: &str, value: f64) -> Vec<Range<usize>> {
    let numbers = written_numbers(text);
    let first = quote.chars().next();
    let last = quote.chars().next_back();
    text.match_indices(quote)
        .filter_map(|(at, _)| {
            let span = at..at + quote.len();
            let cuts_word = (first.is_some_and(char::is_alphanumeric)
                && text[..span.start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric))
                || (last.is_some_and(char::is_alphanumeric)
                    && text[span.end..]
                        .chars()
                        .next()
                        .is_some_and(char::is_alphanumeric));
            if cuts_word {
                return None;
            }
            let mut touching = numbers
                .iter()
                .filter(|n| n.bytes.start < span.end && span.start < n.bytes.end);
            match (touching.next(), touching.next()) {
                (Some(n), None)
                    if span.start <= n.bytes.start
                        && n.bytes.end <= span.end
                        && (n.value - value).abs() <= 1e-9 * value.abs().max(1.0) =>
                {
                    Some(n.bytes.clone())
                }
                _ => None,
            }
        })
        .collect()
}

/// Whether `quote`, which holds one number, occurs in `text` as that number.
pub(super) fn quotes_number_of(text: &str, quote: &str, value: f64) -> bool {
    !quote_sites(text, quote, value).is_empty()
}
