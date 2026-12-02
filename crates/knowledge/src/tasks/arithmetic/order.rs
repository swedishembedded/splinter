// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The order of the operands a question names, and whether a working takes
//! them in that order.
//!
//! A percentage, a ratio and a "how many more" are not symmetric: `a / b *
//! 100` is no answer to "b as a percent of a". The question names its two
//! operands by phrases ("the idle draw", "the full-load draw"); a quote is
//! read as the one it stands beside in the source, by the words that
//! distinguish the phrases. Where that cannot be established the working is
//! refused.

use std::collections::BTreeSet;
use std::ops::Range;

use splinter_core::numbers::written_numbers;

use super::measure::Layout;
use super::numbers::quote_sites;
use super::parse::Expr;
use super::question::COMPARATIVES;

/// The shape a question asks its answer in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shape {
    /// `x / y * 100`: x as a percent of y.
    PercentOf,
    /// `(b - a) / a * 100`: the percent change or increase from a to b.
    PercentChange,
    /// `(a - b) / a * 100`: the percent decrease from a to b, a positive
    /// number.
    PercentDecrease,
    /// `minuend - subtrahend`: how many more is b than a.
    Difference,
    /// `numerator / denominator`: the ratio of a to b, how many times larger.
    Ratio,
}

/// The two operands a question names, in the order the working takes them:
/// the words of the one it takes first (x, a, the minuend, the numerator)
/// and of the other.
#[derive(Clone, Debug)]
pub(super) struct Order {
    pub(super) shape: Shape,
    first: Vec<String>,
    second: Vec<String>,
}

/// Words that name no operand.
const STOPWORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "of",
    "to",
    "in",
    "on",
    "at",
    "as",
    "by",
    "for",
    "and",
    "or",
    "what",
    "how",
    "much",
    "many",
    "does",
    "do",
    "did",
    "has",
    "have",
    "than",
    "from",
    "percent",
    "percentage",
    "%",
    "change",
    "increase",
    "decrease",
    "ratio",
    "times",
    "it",
    "its",
    "this",
    "that",
    "value",
    "number",
    "amount",
];

/// The comparatives that put the larger first in "how many more is b than a".
const BIGGER: &[&str] = &["more", "larger", "greater", "higher", "bigger"];

/// The words around the operands of a clause, where the shape asks for any.
fn is_percent(word: &str) -> bool {
    matches!(word, "%" | "percent" | "percentage")
}

fn position_from(words: &[String], from: usize, word: &str) -> Option<usize> {
    words
        .get(from..)?
        .iter()
        .position(|w| w == word)
        .map(|offset| from + offset)
}

/// The words of an operand's phrase up to its "of": "the full-load draw of
/// the Frobnicator" is a full-load draw, and what it is of is no word that
/// tells it from the other operand.
fn head_of(phrase: &[String]) -> Vec<String> {
    phrase
        .iter()
        .take_while(|word| *word != "of")
        .cloned()
        .collect()
}

/// The operands the clause `words` names, for a percentage, a ratio or a
/// comparison with "than"; `None` for a question that names no such shape.
///
/// # Errors
/// That a percentage names its operands in no form this reads.
pub(super) fn from_clause(
    words: &[String],
    name: &str,
    word: &str,
) -> Result<Option<Order>, String> {
    let order = |shape, first: &[String], second: &[String]| {
        Some(Order {
            shape,
            first: head_of(first),
            second: head_of(second),
        })
    };
    if name == "percentage" {
        return percentage_order(words).map(Some).ok_or_else(|| {
            "the percentage's two numbers cannot be told apart in the question".to_string()
        });
    }
    let comparison = |after: usize| -> Option<(bool, &[String], &[String])> {
        let at = (after..words.len().min(after + 3))
            .find(|i| COMPARATIVES.contains(&words[*i].as_str()))?;
        let than = position_from(words, at + 1, "than")?;
        let bigger = BIGGER.contains(&words[at].as_str());
        Some((bigger, &words[at + 1..than], &words[than + 1..]))
    };
    // A ratio or "how many times" that names no order ("the ratio of the two
    // draws") has none to hold the working to.
    if word == "how many times" {
        let at = (0..words.len().saturating_sub(2))
            .find(|i| words[*i] == "how" && words[i + 1] == "many" && words[i + 2] == "times");
        return Ok(at.and_then(|at| match comparison(at + 3)? {
            (true, b, a) => order(Shape::Ratio, b, a),
            (false, b, a) => order(Shape::Ratio, a, b),
        }));
    }
    if word == "ratio" {
        let of = words.iter().position(|w| w == "of");
        let to = of.and_then(|of| position_from(words, of, "to").map(|to| (of, to)));
        return Ok(
            to.and_then(|(of, to)| order(Shape::Ratio, &words[of + 1..to], &words[to + 1..]))
        );
    }
    // "how many mA more is b than a"; without "than" the working's result
    // is held positive only.
    if name != "difference" || !word.starts_with("how") {
        return Ok(None);
    }
    let at = (0..words.len().saturating_sub(1))
        .find(|i| words[*i] == "how" && matches!(words[i + 1].as_str(), "many" | "much"));
    Ok(at.and_then(|at| {
        let (bigger, b, a) = comparison(at + 2)?;
        if bigger {
            order(Shape::Difference, b, a)
        } else {
            order(Shape::Difference, a, b)
        }
    }))
}

/// The operands of "x as a percent of y" and "percent change, increase or
/// decrease from a to b".
fn percentage_order(words: &[String]) -> Option<Order> {
    let order = |shape, first: &[String], second: &[String]| {
        Some(Order {
            shape,
            first: head_of(first),
            second: head_of(second),
        })
    };
    // "x as a percent of y"
    if let Some(at) = (0..words.len().saturating_sub(2))
        .find(|i| words[*i] == "as" && words[i + 1] == "a" && is_percent(&words[i + 2]))
    {
        let of = position_from(words, at + 3, "of");
        return of.and_then(|of| order(Shape::PercentOf, &words[..at], &words[of + 1..]));
    }
    // "percent change from a to b"
    if let Some(at) = words.iter().position(|w| is_percent(w)) {
        let shape = match words.get(at + 1).map(String::as_str) {
            Some("decrease") => Shape::PercentDecrease,
            _ => Shape::PercentChange,
        };
        let from = position_from(words, at + 1, "from");
        let to = from.and_then(|from| position_from(words, from, "to").map(|to| (from, to)));
        return to.and_then(|(from, to)| order(shape, &words[from + 1..to], &words[to + 1..]));
    }
    None
}

/// A word reduced to what names an operand: lower case, the plural dropped.
fn stem(word: &str) -> Option<String> {
    let word = word.to_lowercase();
    if STOPWORDS.contains(&word.as_str()) || word.is_empty() {
        return None;
    }
    Some(match word.strip_suffix('s') {
        Some(stem) if stem.len() > 2 && !stem.ends_with('s') => stem.to_string(),
        _ => word,
    })
}

fn stems(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter_map(stem)
        .collect()
}

fn stems_of(words: &[String]) -> BTreeSet<String> {
    words.iter().filter_map(|w| stem(w)).collect()
}

/// Where a clause of a sentence ends, between two numbers.
const BREAKS: [&str; 9] = [
    "\n",
    ",",
    ";",
    ".",
    " and ",
    " or ",
    " but ",
    " while ",
    " whereas ",
];

fn after_last_break(text: &str) -> &str {
    BREAKS
        .iter()
        .filter_map(|b| text.rfind(b).map(|at| &text[at + b.len()..]))
        .min_by_key(|rest| rest.len())
        .unwrap_or(text)
}

fn before_first_break(text: &str) -> &str {
    BREAKS
        .iter()
        .filter_map(|b| text.find(b).map(|at| &text[..at]))
        .min_by_key(|rest| rest.len())
        .unwrap_or(text)
}

/// The words a number is described by: the clause before it back to the
/// previous number, and the clause after it up to the next.
fn clauses_around<'a>(reading: &Layout<'a>, site: &Range<usize>) -> (&'a str, &'a str) {
    let (text, numbers) = (reading.text(), reading.numbers());
    let before = numbers.partition_point(|n| n.bytes.end <= site.start);
    let after = numbers.partition_point(|n| n.bytes.start < site.end);
    let start = before.checked_sub(1).map_or(0, |i| numbers[i].bytes.end);
    let end = numbers.get(after).map_or(text.len(), |n| n.bytes.start);
    (
        after_last_break(&text[start..site.start]),
        before_first_break(&text[site.end..end]),
    )
}

/// What the source and the question say around their numbers, read once.
struct Texts<'a> {
    sections: Vec<Layout<'a>>,
    question: Layout<'a>,
}

/// Whether the number `quote` states stands where the source describes it by
/// the words of `mine` and not by those of `other`: there is, whether the
/// source describes a number by the clause before it or by the one after it,
/// no more evidence for `other` than for `mine`, and for `mine` in at least
/// one of the two readings.
fn has_role(
    quote: &str,
    texts: &Texts<'_>,
    mine: &BTreeSet<String>,
    other: &BTreeSet<String>,
) -> bool {
    let Some(number) = written_numbers(quote).first().cloned() else {
        return false;
    };
    // A phrase that states the number (`4 mA to 10 mA`) names it outright.
    let stated = &quote[number.bytes.clone()];
    if mine.contains(stated) != other.contains(stated) {
        return mine.contains(stated);
    }
    let sites_in =
        |reading: &Layout<'_>| quote_sites(reading.text(), reading.numbers(), quote, number.value);
    let from_sections: Vec<(&Layout<'_>, Vec<Range<usize>>)> = texts
        .sections
        .iter()
        .map(|reading| (reading, sites_in(reading)))
        .filter(|(_, sites)| !sites.is_empty())
        .collect();
    // evidence[reading][0 for mine, 1 for other]
    let mut evidence = [[0usize; 2]; 2];
    if from_sections.is_empty() {
        for site in sites_in(&texts.question) {
            let digits = &texts.question.text()[site];
            for reading in &mut evidence {
                reading[0] += usize::from(mine.contains(digits));
                reading[1] += usize::from(other.contains(digits));
            }
        }
    }
    for (reading, sites) in &from_sections {
        for site in sites {
            let (before, after) = clauses_around(reading, site);
            for (reading, clause) in evidence.iter_mut().zip([before, after]) {
                let words = stems(clause);
                reading[0] += mine.intersection(&words).count();
                reading[1] += other.intersection(&words).count();
            }
        }
    }
    let contradicted = evidence
        .iter()
        .any(|[mine, other]| *other > 0 && mine <= other);
    !contradicted && evidence.iter().any(|[mine, _]| *mine > 0)
}

/// Appends the quotes of `expr` to `found`.
fn quotes_of<'a>(expr: &'a Expr, found: &mut Vec<&'a str>) {
    match expr {
        Expr::Quote(quote) => found.push(quote),
        Expr::Constant(_) => {}
        Expr::Apply(_, left, right) => {
            quotes_of(left, found);
            quotes_of(right, found);
        }
    }
}

fn is_hundred(expr: &Expr) -> bool {
    matches!(expr, Expr::Constant(c) if (c - 100.0).abs() < 1e-9)
}

/// The two operands of `expr` in the shape `order` asks, each an expression
/// whose quotes are to be read as its operand.
fn operands(expr: &Expr, shape: Shape) -> Option<(&Expr, &Expr)> {
    use Expr::Apply;
    match (shape, expr) {
        (Shape::PercentOf, Apply('*', ratio, hundred)) if is_hundred(hundred) => quotient(ratio),
        (Shape::PercentOf, Apply('*', hundred, ratio)) if is_hundred(hundred) => quotient(ratio),
        (Shape::PercentOf, Apply('/', scaled, y)) => match &**scaled {
            Apply('*', x, hundred) if is_hundred(hundred) => Some((x, y)),
            Apply('*', hundred, x) if is_hundred(hundred) => Some((x, y)),
            _ => None,
        },
        (Shape::PercentChange, Apply('*', change, hundred)) if is_hundred(hundred) => {
            relative_change(change)
        }
        (Shape::PercentChange, Apply('*', hundred, change)) if is_hundred(hundred) => {
            relative_change(change)
        }
        (Shape::PercentDecrease, Apply('*', change, hundred)) if is_hundred(hundred) => {
            relative_decrease(change)
        }
        (Shape::PercentDecrease, Apply('*', hundred, change)) if is_hundred(hundred) => {
            relative_decrease(change)
        }
        (Shape::Difference, Apply('-', minuend, subtrahend))
        | (Shape::Ratio, Apply('/', minuend, subtrahend)) => Some((minuend, subtrahend)),
        _ => None,
    }
}

fn quotient(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match expr {
        Expr::Apply('/', x, y) => Some((x, y)),
        _ => None,
    }
}

/// `(b - a) / a`: the operands are a (the base) and b.
fn relative_change(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match quotient(expr)? {
        (Expr::Apply('-', b, taken), base) if **taken == *base => Some((taken, b)),
        _ => None,
    }
}

/// `(a - b) / a`: the operands are a (the base) and b.
fn relative_decrease(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match quotient(expr)? {
        (Expr::Apply('-', taken, b), base) if **taken == *base => Some((taken, b)),
        _ => None,
    }
}

/// Why `expr` does not take the operands `order` names in its order, or `Ok`.
///
/// # Errors
/// That the working is not the tree the shape asks, or that a quote of an
/// operand is not the one the question names there.
pub(super) fn check(
    expr: &Expr,
    order: &Order,
    sections: &[String],
    question: &str,
) -> Result<(), String> {
    let wrong_shape = || {
        match order.shape {
        Shape::PercentOf => "a percent of is worked as `x / y * 100`, x the number the question names first",
        Shape::PercentChange => "a percent change or increase from a to b is worked as `(b - a) / a * 100`, a the number the question starts from",
        Shape::PercentDecrease => "a percent decrease from a to b is worked as `(a - b) / a * 100`, a the number the question starts from",
        Shape::Difference => "a comparison is worked as `larger - smaller`, taking the one the question compares first",
        Shape::Ratio => "a ratio is worked as `a / b`, taking the first number the question names first",
    }
    };
    let (first, second) = operands(expr, order.shape)
        .ok_or_else(|| format!("the working is not {}", wrong_shape()))?;
    let (mine, other) = (stems_of(&order.first), stems_of(&order.second));
    let (first_only, second_only): (BTreeSet<_>, BTreeSet<_>) = (
        mine.difference(&other).cloned().collect(),
        other.difference(&mine).cloned().collect(),
    );
    if first_only.is_empty() || second_only.is_empty() {
        return Err(
            "the question names its two operands by no words that tell them apart, so the order of the working cannot be established"
                .into(),
        );
    }
    let texts = Texts {
        sections: sections.iter().map(|text| Layout::of(text)).collect(),
        question: Layout::of(question),
    };
    for (operand, role, opposite) in [
        (first, &first_only, &second_only),
        (second, &second_only, &first_only),
    ] {
        let mut quotes = Vec::new();
        quotes_of(operand, &mut quotes);
        if quotes.is_empty()
            || !quotes
                .iter()
                .all(|quote| has_role(quote, &texts, role, opposite))
        {
            return Err(format!(
                "the working does not take the operands in the order the question names them \
                 ({}): {}",
                role.iter().cloned().collect::<Vec<_>>().join(" "),
                wrong_shape()
            ));
        }
    }
    Ok(())
}
