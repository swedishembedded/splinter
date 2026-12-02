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

use splinter_core::numbers::{written_numbers, Written};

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

/// What a text says around its numbers, read once: the numbers, and for each
/// line and each sentence the facts that decide whether a number in it has its
/// unit written elsewhere. A site is then looked up by position, so a section
/// of any size is read in linear time whatever its number of quote sites.
pub(super) struct Layout<'a> {
    text: &'a str,
    numbers: Vec<Written>,
    lines: Vec<Line>,
    sentences: Vec<Sentence>,
}

/// A line, and whether it is a table row (it has a `|` or a tab).
struct Line {
    start: usize,
    is_row: bool,
}

/// A sentence of a line: a cut at a `.`, `?`, `!` or `;` that whitespace or the
/// end of the line follows.
struct Sentence {
    start: usize,
    /// Whether it has a bracket.
    bracketed: bool,
    /// Where its first colon is.
    first_colon: Option<usize>,
    /// Whether a number inside it has a unit written beside it.
    has_united_number: bool,
}

impl<'a> Layout<'a> {
    pub(super) fn of(text: &'a str) -> Self {
        let numbers = written_numbers(text);
        let mut lines = Vec::new();
        let mut sentences = Vec::new();
        let mut line_start = 0;
        for line in text.split('\n') {
            let line_end = line_start + line.len();
            lines.push(Line {
                start: line_start,
                is_row: line.contains(['|', '\t']),
            });
            let mut begin = line_start;
            let mut chars = line.char_indices().peekable();
            while begin <= line_end {
                let mut end = line_end;
                while let Some((i, c)) = chars.next() {
                    let ends = matches!(c, '.' | '?' | '!' | ';')
                        && chars.peek().is_none_or(|(_, next)| next.is_whitespace());
                    if ends {
                        end = line_start + i + c.len_utf8();
                        break;
                    }
                }
                sentences.push(Sentence::over(text, &numbers, begin..end));
                if end == line_end {
                    break;
                }
                begin = end;
            }
            line_start = line_end + 1;
        }
        Self {
            text,
            numbers,
            lines,
            sentences,
        }
    }

    /// The numbers the text states, in order.
    pub(super) fn numbers(&self) -> &[Written] {
        &self.numbers
    }

    /// The text.
    pub(super) fn text(&self) -> &'a str {
        self.text
    }

    /// The unit tokens the text writes beside its numbers.
    pub(super) fn units_written(&self) -> Vec<String> {
        self.numbers
            .iter()
            .filter_map(|number| written_beside(self.text, &number.bytes))
            .collect()
    }

    /// Whether the number at `number` stands where its unit is written
    /// elsewhere: in a table row (a line with `|` or a tab), after a bracketed
    /// unit or a label ending in a colon, or in a sentence that has a unit
    /// beside another number or in brackets.
    fn unit_is_written_elsewhere(&self, number: &Range<usize>) -> bool {
        let line = &self.lines[self.lines.partition_point(|l| l.start <= number.start) - 1];
        if line.is_row {
            return true;
        }
        let at = self.sentences.partition_point(|s| s.start <= number.start);
        let sentence = &self.sentences[at - 1];
        sentence.bracketed
            || sentence
                .first_colon
                .is_some_and(|colon| colon < number.start)
            || sentence.has_united_number
    }

    /// The unit of the number written at `number`: the token beside it
    /// ([`written_beside`]); where none is, no unit when the number stands in
    /// plain prose with no unit in its sentence (a count), and otherwise an
    /// unknown one: a table's column, a header or a bracket holds it, and which
    /// one is not read.
    pub(super) fn beside(&self, number: &Range<usize>) -> Unit {
        match written_beside(self.text, number) {
            Some(token) => Unit::Token(token),
            None if self.unit_is_written_elsewhere(number) => Unit::Unknown,
            None => Unit::Pure,
        }
    }
}

impl Sentence {
    /// The facts of the sentence at `span` of `text`, whose numbers are
    /// `numbers`.
    fn over(text: &str, numbers: &[Written], span: Range<usize>) -> Self {
        let body = &text[span.clone()];
        let first = numbers.partition_point(|n| n.bytes.start < span.start);
        Self {
            start: span.start,
            bracketed: body.contains(['(', ')', '[', ']']),
            first_colon: body.find(':').map(|at| span.start + at),
            has_united_number: numbers[first..]
                .iter()
                .take_while(|n| n.bytes.end <= span.end)
                .any(|n| written_beside(text, &n.bytes).is_some()),
        }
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
