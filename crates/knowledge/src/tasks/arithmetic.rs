// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Whether a number reference is worked out from the numbers a task states.
//!
//! The model that proposes an arithmetic task states its working: a short
//! expression of `+`, `-`, `*` and `/` over quoted numbers and small
//! constants, `('40 mA' + '900 mA') / 2`. The working is admitted when it can
//! be checked end to end ([`check`]). The gate is conservative: a refused good
//! task costs little, an admitted wrong label costs much, so no unit is
//! converted and nothing ambiguous is guessed.
//!
//! * the working is at most [`MAX_WORKING_BYTES`] long and holds at most
//!   [`MAX_OPERATIONS`] operations, and no step is not a finite number;
//! * every quote occurs word for word in the cited sections or the question,
//!   holds one number as that text states it, and cuts no number short; at
//!   least one occurs in the cited sections;
//! * a quote's unit is the token beside its number where the quote occurs in
//!   the source, as written (`mA`, `mA·h`, `m/s`, `m2`; `5 MW` is no `5 mW`).
//!   A number with no token beside it has no known unit in a table row, after
//!   a bracketed unit or a label with a colon, or in a sentence with a unit
//!   elsewhere, and is a bare count only in plain prose with no unit in its
//!   sentence (a qualifier such as `typ` or `max` is no unit). A number
//!   that follows a dash the reader takes no sign from (`5-12 V`) is no
//!   quote. A sum or difference needs the identical token on every operand
//!   or none on any: `40 mA` and `2 A` are refused, with no scaling, and a bare number
//!   does not join a united one. A product or quotient takes any units; its
//!   result has a unit only as a count times one united operand, a united
//!   operand over a count, or a quotient of identical units (a pure number);
//! * where the asking clause names a unit (after "in" or "as", beside "how
//!   many", or alone in brackets), and the word is a unit the text writes
//!   beside a number, a standard symbol or a unit name read as its symbol
//!   (`in milliamps` is `mA`; `in spring`, `in current` name none), the
//!   result's unit is exactly it, and a result of no known
//!   unit is refused; a ratio, "how many times" and a percentage are pure
//!   numbers;
//! * a constant is a count the question names, 100 where it asks for a
//!   percentage, or, where it asks for an average, the number of quotes the
//!   pure sum it divides holds;
//! * no operation is trivial on the values evaluated (`a - a`, `a / a`, a
//!   product with 0 or with a pure 1, a sum with 0) and the working combines
//!   at least two quoted numbers, so a number that is only looked up or
//!   rescaled is no derivation;
//! * the question's asking clause is its last sentence ending in `?`, and a
//!   question that asks nothing is refused; the working's last operation is
//!   the one the clause names first ([`question`]);
//! * a percentage, a ratio and a comparison take their operands in the order
//!   the question names them ([`order`]): `x / y * 100` for "x as a percent of
//!   y", `(b - a) / a * 100` for "percent change from a to b", `b / a` for
//!   "how many times larger is b than a", and `larger - smaller`, a positive
//!   number, for "how many more is b than a". A quote is read as the operand
//!   whose distinguishing words describe it in the source; where none does,
//!   the working is refused;
//! * the result equals the reference at the precision the reference states:
//!   `0.333` is `1/3`; a reference written with an exponent or a scale word
//!   (`1.0e-6`, `2 million`) is refused, since its decimals are its mantissa's.
//!
//! Numbers are read as a table writes them by the one reader every grader
//! shares ([`splinter_core::numbers`]): a dot is a decimal point, a comma
//! before exactly three digits groups thousands, a comma before one or two
//! is a decimal outside a list of integers. A reference may write its
//! decimals with a comma.
//!
//! Nothing is searched for: a reference some combination of the task's
//! numbers happens to equal is admitted only when the working says which.

mod measure;
mod numbers;
mod order;
mod parse;
mod question;

use measure::{Layout, Unit};
pub use numbers::operands;
use numbers::{quote_sites, reference_number};
use parse::{parse, Expr};
use question::{named_operation, Named};
use splinter_core::numbers::written_numbers;

/// The most quotes a working holds, and the longest quote in bytes.
const MAX_QUOTES: usize = 8;
const MAX_QUOTE_BYTES: usize = 80;

/// The longest working in bytes and the most operations it holds, checked
/// before and while it is read: a working is a short expression, and a tree
/// as deep as its operations is evaluated by recursion.
const MAX_WORKING_BYTES: usize = 512;
const MAX_OPERATIONS: usize = 16;

/// Where a count a question names in words is a constant of the working.
const NUMBER_WORDS: [(&str, f64); 16] = [
    ("one", 1.0),
    ("two", 2.0),
    ("three", 3.0),
    ("four", 4.0),
    ("five", 5.0),
    ("six", 6.0),
    ("seven", 7.0),
    ("eight", 8.0),
    ("nine", 9.0),
    ("ten", 10.0),
    ("eleven", 11.0),
    ("twelve", 12.0),
    ("twice", 2.0),
    ("double", 2.0),
    ("triple", 3.0),
    ("dozen", 12.0),
];

/// The constants the question allows its working: counts it states in
/// digits or words, and 100 where its asking clause is for a percentage (an
/// average's divisor, the number of quotes summed, is admitted where the
/// working divides, [`evaluate`]).
fn allowed_constants(question: &str, percentage: bool) -> Vec<f64> {
    let mut allowed = operands(question);
    let lowered = question.to_lowercase();
    allowed.extend(
        lowered
            .split(|c: char| !c.is_alphabetic())
            .filter_map(|word| NUMBER_WORDS.iter().find(|(name, _)| *name == word))
            .map(|(_, value)| *value),
    );
    if percentage {
        allowed.push(100.0);
    }
    allowed
}

/// What evaluating a working found beside its value.
#[derive(Default)]
struct Tally {
    quotes: usize,
    /// How many of the quotes occur in the cited sections.
    from_sections: usize,
}

/// A value and the unit it is stated in.
struct Measured {
    value: f64,
    unit: Unit,
}

/// What a working is read against.
struct Reading<'a> {
    constants: Vec<f64>,
    sections: &'a [String],
    question: &'a str,
    /// Whether the question asks for an average, whose divisor may be the
    /// number of quotes it sums.
    average: bool,
}

/// The quotes of `expr`.
fn quote_count(expr: &Expr) -> usize {
    match expr {
        Expr::Quote(_) => 1,
        Expr::Constant(_) => 0,
        Expr::Apply(_, left, right) => quote_count(left) + quote_count(right),
    }
}

/// Whether `expr` is only quotes added together: the dividend of an average.
fn is_sum_of_quotes(expr: &Expr) -> bool {
    match expr {
        Expr::Quote(_) => true,
        Expr::Constant(_) => false,
        Expr::Apply(op, left, right) => {
            *op == '+' && is_sum_of_quotes(left) && is_sum_of_quotes(right)
        }
    }
}

/// The value of `expr`, or why it is no working: a quote the sections do not
/// hold, a constant the question does not allow, a step that adds nothing,
/// scales by one, takes a quantity from or divides it by itself, joins
/// quantities of different units or is not finite. The recursion is as deep
/// as the working's operations, which [`MAX_OPERATIONS`] bounds.
fn evaluate(expr: &Expr, tally: &mut Tally, reading: &Reading<'_>) -> Result<Measured, String> {
    match expr {
        Expr::Quote(quote) => {
            tally.quotes += 1;
            if tally.quotes > MAX_QUOTES {
                return Err(format!("the working quotes more than {MAX_QUOTES} numbers"));
            }
            let quoted = quoted(quote, reading.sections, reading.question)?;
            tally.from_sections += usize::from(quoted.in_sections);
            Ok(Measured {
                value: quoted.value,
                unit: quoted.unit,
            })
        }
        Expr::Constant(value) => {
            if reading.constants.iter().any(|c| (c - value).abs() < 1e-9) {
                Ok(Measured {
                    value: *value,
                    unit: Unit::Pure,
                })
            } else {
                Err(format!(
                    "the constant {value} is neither a count the question names, 100 for a \
                     percentage, nor, for an average, the number of quotes it sums"
                ))
            }
        }
        Expr::Apply(op, left, right) => {
            let a = evaluate(left, tally, reading)?;
            let b = match &**right {
                Expr::Constant(count)
                    if *op == '/'
                        && reading.average
                        && is_sum_of_quotes(left)
                        && (count - quote_count(left) as f64).abs() < 1e-9 =>
                {
                    Measured {
                        value: *count,
                        unit: Unit::Pure,
                    }
                }
                other => evaluate(other, tally, reading)?,
            };
            apply(*op, &a, &b)
        }
    }
}

/// `a op b`, the units joined ([`measure::join`]). A step is trivial when it
/// adds 0, multiplies by 0 or by a pure 1, takes a quantity from itself or
/// divides it by itself or by a pure 1; a quantity of a unit times 1 is no
/// scaling (`1 kΩ * 5 mA` is a product), and a quotient of two quantities of
/// different units is no quantity divided by itself.
fn apply(op: char, a: &Measured, b: &Measured) -> Result<Measured, String> {
    let unit = measure::join(op, &a.unit, &b.unit)?;
    let (x, y) = (a.value, b.value);
    let trivial = |why: &str| Err(format!("a trivial step ({x} {op} {y}): {why}"));
    let same = (x - y).abs() < 1e-9 && a.unit == b.unit;
    let pure_one = |m: &Measured| m.unit == Unit::Pure && m.value == 1.0;
    let value = match op {
        '+' if x == 0.0 || y == 0.0 => return trivial("a sum with 0"),
        '+' => x + y,
        '*' if x == 0.0 || y == 0.0 || pure_one(a) || pure_one(b) => {
            return trivial("a product with 0 or 1");
        }
        '*' => x * y,
        '-' if same => return trivial("a quantity taken from itself"),
        '-' if y == 0.0 => return trivial("a difference with 0"),
        '-' => x - y,
        '/' if y == 0.0 => return Err("a division by 0".into()),
        '/' if same => return trivial("a quantity divided by itself"),
        '/' if pure_one(b) => return trivial("a division by 1"),
        _ => x / y,
    };
    if value.is_finite() {
        Ok(Measured { value, unit })
    } else {
        Err(format!("the step {x} {op} {y} is not a finite number"))
    }
}

/// How closely a result must equal a reference: the decimals it states.
fn tolerance(value: f64, decimals: usize) -> f64 {
    if decimals > 0 {
        0.5 * 10f64.powi(-(decimals as i32)) + 1e-9
    } else {
        1e-9 * value.abs().max(1.0)
    }
}

/// Why the unit of the working's result is not the one the question asks
/// for, or `Ok`.
fn check_unit(unit: &Unit, named: &Named) -> Result<(), String> {
    if named.pure_number && *unit != Unit::Pure {
        return Err(format!(
            "the question asks for a pure number ({:?}) but the working's result has {}: both \
             quotes of a ratio or a percentage are in one unit",
            named.word,
            measure::describe(unit)
        ));
    }
    for asked in &named.asked {
        if !measure::is_asked(unit, asked) {
            return Err(format!(
                "the question names the unit {asked:?} but the working's result has {}: quote the \
                 numbers in {asked:?}, or ask in the unit they are quoted in",
                measure::describe(unit)
            ));
        }
    }
    Ok(())
}

/// Why `working` does not give `reference`, or `Ok` when it does: the checks
/// the module states, over the cited `sections` and the `question`.
///
/// # Errors
/// The first check the working fails, in the words a refusal reports.
pub fn check(
    working: Option<&str>,
    reference: &str,
    sections: &[String],
    question: &str,
) -> Result<(), String> {
    let (wanted, decimals) = reference_number(reference)?;
    let reference = reference.trim();
    let Some(working) = working.map(str::trim).filter(|w| !w.is_empty()) else {
        return Err(format!(
            "{reference} comes with no working: state in `working` the expression over quoted \
             numbers of the cited sections or the question that gives it"
        ));
    };
    if working.len() > MAX_WORKING_BYTES {
        return Err(format!(
            "the working is longer than {MAX_WORKING_BYTES} bytes: a short expression over \
             at most {MAX_QUOTES} quotes gives the number"
        ));
    }
    let named = named_operation(question, sections)?;
    let expr = parse(working)?;
    let Expr::Apply(top, ..) = &expr else {
        return Err("the working is a single number, which is a lookup".into());
    };
    let mut tally = Tally::default();
    let reading = Reading {
        constants: allowed_constants(question, named.percentage),
        sections,
        question,
        average: named.average,
    };
    let result = evaluate(&expr, &mut tally, &reading)?;
    if tally.quotes < 2 {
        return Err(
            "the working combines fewer than two quoted numbers: a number looked up or only \
             rescaled is no derivation"
                .into(),
        );
    }
    if tally.from_sections == 0 {
        return Err(
            "no quote of the working is in the cited sections: quote at least one number they \
             state, not only the question's"
                .into(),
        );
    }
    if !named.accepts(*top) {
        return Err(format!(
            "the working ends in `{top}`, not the {} the question asks for ({:?})",
            named.name, named.word
        ));
    }
    if let Some(order) = &named.order {
        order::check(&expr, order, sections, question)?;
    }
    if named.positive && result.value <= 0.0 {
        return Err(format!(
            "the question asks how many more, and the working gives {}: a comparison is a \
             positive number, larger minus smaller",
            result.value
        ));
    }
    check_unit(&result.unit, &named)?;
    if (result.value - wanted).abs() > tolerance(wanted, decimals) {
        return Err(format!(
            "the working gives {}, not {reference}",
            result.value
        ));
    }
    Ok(())
}

/// A quote's number, its unit, and whether the cited sections hold it.
struct Quoted {
    value: f64,
    unit: Unit,
    in_sections: bool,
}

/// The number `quote` holds, when it is word for word in a section or the
/// question and cuts no number there short, and the unit beside it where it
/// is written (the sections' wording first, the question's where no section
/// holds it); a quote that stands beside two units is refused.
fn quoted(quote: &str, sections: &[String], question: &str) -> Result<Quoted, String> {
    if quote.len() > MAX_QUOTE_BYTES {
        return Err(format!(
            "the quote {quote:?} is longer than {MAX_QUOTE_BYTES} bytes"
        ));
    }
    let written = written_numbers(quote);
    let [number] = &written[..] else {
        return Err(format!(
            "the quote {quote:?} holds {} numbers: quote one",
            written.len()
        ));
    };
    let units_in = |texts: &[&str]| -> Vec<Unit> {
        let mut units: Vec<Unit> = Vec::new();
        for text in texts {
            let layout = Layout::of(text);
            for site in quote_sites(text, layout.numbers(), quote, number.value) {
                let unit = layout.beside(&site);
                if !units.contains(&unit) {
                    units.push(unit);
                }
            }
        }
        units
    };
    let from_sections = units_in(&sections.iter().map(String::as_str).collect::<Vec<_>>());
    let in_sections = !from_sections.is_empty();
    let units = if in_sections {
        from_sections
    } else {
        units_in(&[question])
    };
    match &units[..] {
        [] => Err(format!(
            "the quote {quote:?} is not that number word for word in the cited sections or the \
             question"
        )),
        [unit] => Ok(Quoted {
            value: number.value,
            unit: unit.clone(),
            in_sections,
        }),
        _ => Err(format!(
            "the quote {quote:?} stands beside different units in the text: quote the unit too"
        )),
    }
}

#[cfg(test)]
mod context_tests;
#[cfg(test)]
mod order_tests;
#[cfg(test)]
mod question_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod unit_tests;
