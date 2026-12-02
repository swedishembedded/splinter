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

use splinter_core::numbers::{sole_number, Written};

/// The numbers `text` states, in order.
#[must_use]
pub fn operands(text: &str) -> Vec<f64> {
    splinter_core::numbers::numbers(text)
}

/// The number a reference states and the decimals it writes. A reference
/// written with an exponent or a scale word is refused: its decimals are those
/// of its mantissa, which say nothing of the precision of its value.
pub(super) fn reference_number(reference: &str) -> Result<(f64, usize), String> {
    let (value, decimals) =
        sole_number(reference).ok_or_else(|| format!("{reference:?} is not a number"))?;
    if reference.chars().any(char::is_alphabetic) {
        return Err(format!(
            "the reference {reference:?} is written with an exponent or a scale word: write it \
             out in digits"
        ));
    }
    Ok((value, decimals))
}

/// Whether `c` is a dash or a minus sign. A number that follows one the
/// reader takes no sign from is the other end of a range or part of a name,
/// and no quote can say which.
fn is_dash(c: char) -> bool {
    matches!(c, '-' | '\u{2010}'..='\u{2015}' | '\u{2212}')
}

/// Where the number of `quote` is written in `text`, at each place the quote
/// occurs word for word as that number: neither it nor a number or word of
/// `text` is cut short (`5` is not in `250` or `UART-2`, `40 m` is not in
/// `40 mA`). `numbers` are those `text` states, read once by the caller.
pub(super) fn quote_sites(
    text: &str,
    numbers: &[Written],
    quote: &str,
    value: f64,
) -> Vec<Range<usize>> {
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
            let after_a_dash = text[..span.start].chars().next_back().is_some_and(is_dash);
            if cuts_word {
                return None;
            }
            let first_touching = numbers.partition_point(|n| n.bytes.end <= span.start);
            let mut touching = numbers[first_touching..]
                .iter()
                .take_while(|n| n.bytes.start < span.end);
            match (touching.next(), touching.next()) {
                (Some(n), None)
                    if span.start <= n.bytes.start
                        && !after_a_dash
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
