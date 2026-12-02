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

use splinter_core::numbers::written_numbers;

/// The unit a value is stated in.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Unit {
    /// A pure number: a count, a constant, a quote with no unit beside it in
    /// plain prose with none in its sentence, or the quotient of one unit by
    /// itself.
    Pure,
    /// The token beside the number in the source (`mA`, `mA·h`, `m/s`, `m2`).
    Token(String),
    /// The unit of a product or quotient of different units, which no rule
    /// here names, and of a quote whose unit the text writes elsewhere than
    /// beside it (a table's column, a header, a bracket).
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

/// Words written beside a number that qualify it and are no unit: `40 typ`.
const QUALIFIERS: [&str; 9] = [
    "typ", "typical", "max", "maximum", "min", "minimum", "nom", "nominal", "approx",
];

/// The characters a unit token starts with and continues with.
fn starts_token(c: char) -> bool {
    c.is_alphabetic() || matches!(c, '%' | '\u{b0}')
}

fn in_token(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '/' | '\u{b7}' | '\u{22c5}' | '^' | '%' | '\u{b0}')
}

/// The unit written beside the number at `number` in `text`: the word after
/// it (past one space), kept whole (`mA\u{b7}h`, `m/s`, `V/m`, `m2`), or a
/// currency symbol before it. A qualifier (`typ`, `max`) is no unit.
fn written_beside(text: &str, number: &Range<usize>) -> Option<String> {
    let rest = &text[number.end..];
    let rest = rest
        .strip_prefix([' ', '\u{a0}', '\u{2009}', '\u{202f}'])
        .unwrap_or(rest);
    if rest.chars().next().is_some_and(starts_token) {
        let token: String = rest.chars().take_while(|c| in_token(*c)).collect();
        let token = token.trim_end_matches('/');
        let qualifier = QUALIFIERS.contains(&token.to_lowercase().as_str());
        return (!qualifier).then(|| token.to_string());
    }
    text[..number.start]
        .chars()
        .next_back()
        .filter(|c| matches!(c, '$' | '\u{20ac}' | '\u{a3}' | '\u{a5}'))
        .map(|symbol| symbol.to_string())
}

/// The unit tokens `text` writes beside its numbers.
pub(super) fn units_written_in(text: &str) -> Vec<String> {
    written_numbers(text)
        .iter()
        .filter_map(|number| written_beside(text, &number.bytes))
        .collect()
}

/// The bytes of the sentence of `text` that holds `at`: a line, cut at a
/// `.`, `?`, `!` or `;` that whitespace or the end follows.
fn sentence_around(text: &str, at: usize) -> Range<usize> {
    let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
    let line_end = text[at..].find('\n').map_or(text.len(), |i| at + i);
    let ends = |i: usize, c: char| {
        matches!(c, '.' | '?' | '!' | ';')
            && text[i + 1..line_end]
                .chars()
                .next()
                .is_none_or(char::is_whitespace)
    };
    let start = text[line_start..at]
        .char_indices()
        .rfind(|(i, c)| ends(line_start + i, *c))
        .map_or(line_start, |(i, _)| line_start + i + 1);
    let end = text[at..line_end]
        .char_indices()
        .find(|(i, c)| ends(at + i, *c))
        .map_or(line_end, |(i, _)| at + i + 1);
    start..end
}

/// Whether the number at `number` stands where its unit is written
/// elsewhere: in a table row (a line with `|` or a tab), after a bracketed
/// unit or a label ending in a colon, or in a sentence that has a unit
/// beside another number or in brackets.
fn unit_is_written_elsewhere(text: &str, number: &Range<usize>) -> bool {
    let sentence = sentence_around(text, number.start);
    let line_start = text[..number.start].rfind('\n').map_or(0, |i| i + 1);
    let line_end = text[number.end..]
        .find('\n')
        .map_or(text.len(), |i| number.end + i);
    if text[line_start..line_end].contains(['|', '\t']) {
        return true;
    }
    if text[sentence.clone()].contains(['(', ')', '[', ']'])
        || text[sentence.start..number.start].contains(':')
    {
        return true;
    }
    written_numbers(text).iter().any(|other| {
        other.bytes != *number
            && sentence.start <= other.bytes.start
            && other.bytes.end <= sentence.end
            && written_beside(text, &other.bytes).is_some()
    })
}

/// The unit of the number written at `number` in `text`: the token beside it
/// ([`written_beside`]); where none is, no unit when the number stands in
/// plain prose with no unit in its sentence (a count), and otherwise an
/// unknown one: a table's column, a header or a bracket holds it, and which
/// one is not read.
pub(super) fn beside(text: &str, number: &Range<usize>) -> Unit {
    match written_beside(text, number) {
        Some(token) => Unit::Token(token),
        None if unit_is_written_elsewhere(text, number) => Unit::Unknown,
        None => Unit::Pure,
    }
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
