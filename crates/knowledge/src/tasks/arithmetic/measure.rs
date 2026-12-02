// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The unit of a quoted number and of each step of a working.
//!
//! The gate is conservative: a refused good task costs little and an
//! admitted wrong label costs much, so no unit is converted. A unit is the
//! token written beside the number in the source, as written; two units are
//! the same only when the tokens are the same string.

use std::ops::Range;

/// The unit a value is stated in.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Unit {
    /// A pure number: a count, a constant, a quote with no unit beside it,
    /// or the quotient of one unit by itself.
    Pure,
    /// The token beside the number in the source (`mA`, `mA·h`, `m/s`, `m2`).
    Token(String),
    /// The unit of a product or quotient of different units, which no rule
    /// here names.
    Unknown,
}

/// The unit of `a op b`, or why the two cannot be joined.
///
/// A sum or difference needs the identical token on both sides (or none on
/// either: a bare number does not join a united one, and a result of no known
/// unit joins nothing); there is no scaling, so `mA` and `A` are refused. A
/// product or quotient takes any units: the result is the united operand when
/// the other is a pure number (a count scaling a quantity, an average's
/// divisor), a pure number for a quotient of identical units, and otherwise
/// of no known unit.
pub(super) fn join(op: char, a: &Unit, b: &Unit) -> Result<Unit, String> {
    use Unit::{Pure, Token, Unknown};
    if matches!(op, '+' | '-') {
        return match (a, b) {
            (Pure, Pure) => Ok(Pure),
            (Token(x), Token(y)) if x == y => Ok(a.clone()),
            _ => Err(format!(
                "the units of a sum or difference must be the identical token or none at all, \
                 not {} and {}: quote both numbers in the same unit",
                describe(a),
                describe(b)
            )),
        };
    }
    Ok(match (op, a, b) {
        (_, Pure, Pure) => Pure,
        ('*', Token(_), Pure) | ('*', Pure, Token(_)) | ('/', Token(_), Pure) => {
            if *a == Pure {
                b.clone()
            } else {
                a.clone()
            }
        }
        ('/', Token(x), Token(y)) if x == y => Pure,
        _ => Unknown,
    })
}

/// The unit token beside the number written at `number` in `text`: the word
/// after it (past one space), kept whole (`mA·h`, `m/s`, `V/m`, `m2`), or the
/// currency symbol before it. `None` where nothing stands beside it.
pub(super) fn beside(text: &str, number: &Range<usize>) -> Unit {
    let starts_token = |c: char| c.is_alphabetic() || matches!(c, '%' | '\u{b0}');
    let in_token = |c: char| {
        c.is_alphanumeric() || matches!(c, '/' | '\u{b7}' | '\u{22c5}' | '^' | '%' | '\u{b0}')
    };
    let rest = &text[number.end..];
    let rest = rest
        .strip_prefix([' ', '\u{a0}', '\u{2009}', '\u{202f}'])
        .unwrap_or(rest);
    if rest.chars().next().is_some_and(starts_token) {
        let token: String = rest.chars().take_while(|c| in_token(*c)).collect();
        return Unit::Token(token.trim_end_matches('/').to_string());
    }
    text[..number.start]
        .chars()
        .next_back()
        .filter(|c| matches!(c, '$' | '\u{20ac}' | '\u{a3}' | '\u{a5}'))
        .map_or(Unit::Pure, |symbol| Unit::Token(symbol.to_string()))
}

/// Whether `unit` is what a question asks the answer in: a percentage is a
/// pure number, any other asked unit is the identical token.
pub(super) fn is_asked(unit: &Unit, asked: &str) -> bool {
    match unit {
        Unit::Pure => matches!(asked, "%" | "percent" | "percentage"),
        Unit::Token(token) => token == asked,
        Unit::Unknown => false,
    }
}

/// How a refusal names `unit`: the token, no unit, or no known unit.
pub(super) fn describe(unit: &Unit) -> String {
    match unit {
        Unit::Pure => "no unit".into(),
        Unit::Token(token) => format!("{token:?}"),
        Unit::Unknown => "no known unit".into(),
    }
}
