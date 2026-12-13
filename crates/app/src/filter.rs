// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements query languages that let researchers slice
// thousands of trials by outcome, cost and time, for its clients. If your
// team needs expertise in data exploration tools, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The filter language.
//!
//! A filter is terms separated by spaces; a row is kept when every term
//! holds. A term is a word (the row's text contains it), or
//! `field OP value` with `OP` one of `:` (contains, or equals for numbers
//! and flags), `=`, `!=`, `>`, `>=`, `<`, `<=`; a leading `!` negates it.
//! A value may be quoted (`task:"two words"`). Numbers take their field's
//! units: a duration in `ms`, `s`, `m` or `h` (`2m`, `1.5h`); a count with `k` or
//! `M` (`1.2k`).
//! A value the row does not have (unmeasured, not counted) satisfies no
//! comparison, so `reward<0.5` never keeps a trial nobody graded.
//!
//! [`parse`] reports the first error with the character position it is at,
//! so a prompt can show it while the filter is typed.

use std::fmt;

/// What a field holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    /// Text, compared without case.
    Text,
    /// A number in a unit.
    Number(Unit),
    /// Yes or no.
    Flag,
}

/// The unit of a numeric field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A bare number.
    Plain,
    /// Seconds; a value may be written in ms, s, m or h.
    Seconds,
    /// A count; a value may be written with k or M.
    Count,
}

/// One field a pane's rows can be filtered by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    /// Its name in the language.
    pub name: &'static str,
    /// What it holds.
    pub kind: FieldKind,
}

/// A row the filter reads.
pub trait Filterable {
    /// The text of a text field, when the row has it.
    fn text(&self, field: &str) -> Option<String>;
    /// The value of a numeric field, in its unit, when the row has it.
    fn number(&self, field: &str) -> Option<f64>;
    /// The value of a flag, when the row has it.
    fn flag(&self, field: &str) -> Option<bool>;
    /// Everything a bare word is searched in.
    fn haystack(&self) -> String;
}

/// A comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `:`.
    Contains,
    /// `=`.
    Eq,
    /// `!=`.
    Ne,
    /// `>`.
    Gt,
    /// `>=`.
    Ge,
    /// `<`.
    Lt,
    /// `<=`.
    Le,
}

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Text(String),
    Number(f64),
    Flag(bool),
}

#[derive(Clone, Debug, PartialEq)]
enum Term {
    Word(String),
    Compare {
        field: &'static str,
        op: Op,
        value: Value,
    },
}

/// A parsed filter.
#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    terms: Vec<(bool, Term)>,
}

/// Why a filter does not parse, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilterError {
    /// The character position, from 0.
    pub at: usize,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "at {}: {}", self.at + 1, self.message)
    }
}

const OPS: &[(&str, Op)] = &[
    (">=", Op::Ge),
    ("<=", Op::Le),
    ("!=", Op::Ne),
    (":", Op::Contains),
    ("=", Op::Eq),
    (">", Op::Gt),
    ("<", Op::Lt),
];

/// `source` parsed against the fields a pane offers.
///
/// # Errors
/// The first problem, with its position.
pub fn parse(source: &str, fields: &[Field]) -> Result<Filter, FilterError> {
    let mut terms = Vec::new();
    for (at, token) in tokens(source)? {
        let (negate, at, token) = match token.strip_prefix('!') {
            Some(rest) if !rest.is_empty() && !rest.starts_with('=') => {
                (true, at + 1, rest.to_owned())
            }
            _ => (false, at, token),
        };
        terms.push((negate, term(at, &token, fields)?));
    }
    Ok(Filter { terms })
}

/// Whitespace-separated tokens with their positions; a double-quoted run
/// keeps its spaces (the quotes are dropped).
fn tokens(source: &str) -> Result<Vec<(usize, String)>, FilterError> {
    let mut out = Vec::new();
    let mut current: Option<(usize, String)> = None;
    let mut quoted: Option<usize> = None;
    for (i, c) in source.chars().enumerate() {
        match c {
            '"' if quoted.is_some() => quoted = None,
            '"' => {
                quoted = Some(i);
                current.get_or_insert((i, String::new()));
            }
            c if c.is_whitespace() && quoted.is_none() => {
                if let Some(token) = current.take() {
                    out.push(token);
                }
            }
            c => current.get_or_insert((i, String::new())).1.push(c),
        }
    }
    if let Some(at) = quoted {
        return Err(FilterError {
            at,
            message: "unclosed quote".into(),
        });
    }
    out.extend(current);
    Ok(out)
}

fn term(at: usize, token: &str, fields: &[Field]) -> Result<Term, FilterError> {
    let split = token.char_indices().find_map(|(i, _)| {
        OPS.iter()
            .find(|(text, _)| token[i..].starts_with(text))
            .map(|o| (i, *o))
    });
    let Some((index, (op_text, op))) = split else {
        return Ok(Term::Word(token.to_lowercase()));
    };
    let name = &token[..index];
    let value = &token[index + op_text.len()..];
    let op_at = at + token[..index].chars().count();
    let value_at = op_at + op_text.chars().count();
    if name.is_empty() {
        return Err(FilterError {
            at,
            message: format!("a field name comes before `{op_text}`"),
        });
    }
    let Some(field) = fields.iter().find(|f| f.name == name) else {
        let known: Vec<&str> = fields.iter().map(|f| f.name).collect();
        return Err(FilterError {
            at,
            message: format!("unknown field `{name}` (fields: {})", known.join(", ")),
        });
    };
    if value.is_empty() {
        return Err(FilterError {
            at: value_at,
            message: format!("a value comes after `{op_text}`"),
        });
    }
    let value = match field.kind {
        FieldKind::Text => {
            if matches!(op, Op::Gt | Op::Ge | Op::Lt | Op::Le) {
                return Err(FilterError {
                    at: op_at,
                    message: format!("`{name}` is text: use `:`, `=` or `!=`"),
                });
            }
            Value::Text(value.to_lowercase())
        }
        FieldKind::Number(unit) => {
            Value::Number(number(value, unit).ok_or_else(|| FilterError {
                at: value_at,
                message: format!("`{value}` is not {}", unit_words(unit)),
            })?)
        }
        FieldKind::Flag => {
            if !matches!(op, Op::Contains | Op::Eq | Op::Ne) {
                return Err(FilterError {
                    at: op_at,
                    message: format!("`{name}` is yes or no: use `:`, `=` or `!=`"),
                });
            }
            Value::Flag(flag(value).ok_or_else(|| FilterError {
                at: value_at,
                message: format!("`{value}` is not yes or no"),
            })?)
        }
    };
    Ok(Term::Compare {
        field: field.name,
        op,
        value,
    })
}

fn unit_words(unit: Unit) -> &'static str {
    match unit {
        Unit::Plain => "a number",
        Unit::Seconds => "a duration (500ms, 90s, 2m, 1.5h)",
        Unit::Count => "a count (1200, 1.2k, 3M)",
    }
}

fn flag(text: &str) -> Option<bool> {
    match text.to_lowercase().as_str() {
        "yes" | "y" | "true" | "1" => Some(true),
        "no" | "n" | "false" | "0" => Some(false),
        _ => None,
    }
}

/// `text` as a number of `unit`.
fn number(text: &str, unit: Unit) -> Option<f64> {
    let suffixes: &[(&str, f64)] = match unit {
        Unit::Plain => &[],
        Unit::Seconds => &[("ms", 0.001), ("s", 1.0), ("m", 60.0), ("h", 3600.0)],
        Unit::Count => &[("k", 1e3), ("K", 1e3), ("M", 1e6)],
    };
    let (digits, scale) = suffixes
        .iter()
        .find_map(|(s, scale)| text.strip_suffix(s).map(|d| (d, *scale)))
        .unwrap_or((text, 1.0));
    let value: f64 = digits.parse().ok()?;
    value.is_finite().then_some(value * scale)
}

impl Filter {
    /// Whether `row` satisfies every term.
    pub fn matches(&self, row: &dyn Filterable) -> bool {
        self.terms
            .iter()
            .all(|(negate, term)| holds(term, row) != *negate)
    }

    /// Whether the filter keeps everything.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }
}

fn holds(term: &Term, row: &dyn Filterable) -> bool {
    match term {
        Term::Word(word) => row.haystack().to_lowercase().contains(word.as_str()),
        Term::Compare { field, op, value } => match value {
            Value::Text(want) => row.text(field).is_some_and(|have| {
                let have = have.to_lowercase();
                match op {
                    Op::Contains => have.contains(want.as_str()),
                    Op::Eq => &have == want,
                    Op::Ne => &have != want,
                    _ => false,
                }
            }),
            Value::Number(want) => row.number(field).is_some_and(|have| match op {
                Op::Contains | Op::Eq => (have - want).abs() < f64::EPSILON * want.abs().max(1.0),
                Op::Ne => (have - want).abs() >= f64::EPSILON * want.abs().max(1.0),
                Op::Gt => have > *want,
                Op::Ge => have >= *want,
                Op::Lt => have < *want,
                Op::Le => have <= *want,
            }),
            Value::Flag(want) => row.flag(field).is_some_and(|have| match op {
                Op::Ne => have != *want,
                _ => have == *want,
            }),
        },
    }
}
