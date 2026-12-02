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
//! be checked end to end ([`check`]):
//!
//! * the working is at most [`MAX_WORKING_BYTES`] long and holds at most
//!   [`MAX_OPERATIONS`] operations, and no step is not a finite number;
//! * every quote occurs word for word in the cited sections or the question,
//!   holds one number as that text states it, and cuts no number short; at
//!   least one occurs in the cited sections;
//! * a sum or difference is over quotes of one unit (`mA` and `A` are scaled
//!   to the first quote's, `mA` and `V` refused); a product or quotient may
//!   relate different units;
//! * a constant is a count the question names, 100 where it asks for a
//!   percentage, a unit factor ([`FACTORS`]), or, where it asks for an average,
//!   the number of quotes the sum it divides holds;
//! * no operation is trivial (`a - a`, `a / a`, a product with 0 or 1, a sum with 0)
//!   and the working combines at least two quoted numbers, so a number that is
//!   only looked up or rescaled is no derivation;
//! * the working's last operation is the one the question's interrogative
//!   clause names first ([`named_operation`]), and a question naming none is
//!   refused;
//! * the result equals the reference at the precision the reference states:
//!   `0.333` is `1/3`.
//!
//! Nothing is searched for: a reference some combination of the task's
//! numbers happens to equal is admitted only when the working says which.

mod numbers;
mod parse;

pub use numbers::operands;
use numbers::{quotes_number_of, written_numbers};
use parse::{parse, Expr};

/// Unit factors a working may scale by, up or down: thousands and millions
/// (milli, kilo), minutes, hours and days.
const FACTORS: [f64; 5] = [1e3, 1e6, 60.0, 3600.0, 24.0];

/// The most quotes a working holds, and the longest quote in bytes.
const MAX_QUOTES: usize = 8;
const MAX_QUOTE_BYTES: usize = 80;

/// The longest working in bytes and the most operations it holds, checked
/// before and while it is read: a working is a short expression, and a tree
/// as deep as its operations is evaluated by recursion.
const MAX_WORKING_BYTES: usize = 512;
const MAX_OPERATIONS: usize = 16;

const ADD: u8 = 1;
const SUB: u8 = 2;
const MUL: u8 = 4;
const DIV: u8 = 8;

/// The operations a question may name, by the words that name them: the
/// operations a working may end in for each, and the name given in a refusal.
/// A total of repeated quantities is a product, an average and a "how many
/// times" are quotients, a percentage is a product with 100 or a quotient.
/// Words that also describe a scene ("at all times", "more than 1 A") are
/// absent: they name an operation only as the phrase that asks for one.
const OPERATION_WORDS: [(u8, &str, &[&str]); 6] = [
    (ADD, "sum", &["sum", "add", "plus"]),
    (
        ADD | MUL,
        "sum or product",
        &["total", "combined", "altogether", "together"],
    ),
    (
        SUB,
        "difference",
        &[
            "difference",
            "exceed",
            "exceeds",
            "minus",
            "subtract",
            "fewer",
            "how many more",
            "how many fewer",
            "how much more",
            "how much less",
        ],
    ),
    (MUL, "product", &["product", "multiplied", "multiply"]),
    (
        DIV,
        "quotient",
        &[
            "per",
            "ratio",
            "average",
            "divided",
            "divide",
            "quotient",
            "how many times",
        ],
    ),
    (MUL | DIV, "percentage", &["percent", "percentage", "%"]),
];

/// Words that open the clause of a question that asks.
const INTERROGATIVES: [&str; 10] = [
    "what",
    "how",
    "which",
    "calculate",
    "compute",
    "find",
    "determine",
    "give",
    "state",
    "work",
];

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

/// The operation a question asks for.
struct Named {
    /// The operations a working may end in for it.
    accepted: u8,
    /// What it is called, and the word of the question that names it.
    name: &'static str,
    word: &'static str,
    /// Whether the question asks for an average.
    average: bool,
}

/// The sentences of `text`: a `?` or `!` ends one, a `.` or `;` only where
/// whitespace or the end follows, so `1.5 A` is one number.
fn sentences(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut start = 0;
    let mut following = text.char_indices().peekable();
    while let Some((at, c)) = following.next() {
        let ends = match c {
            '?' | '!' => true,
            '.' | ';' => following
                .peek()
                .is_none_or(|(_, next)| next.is_whitespace()),
            _ => false,
        };
        if ends {
            found.push(&text[start..at]);
            start = at + c.len_utf8();
        }
    }
    found.push(&text[start..]);
    found
}

/// The words of `text`, lowercased, in `%`-aware form.
fn question_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '%'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// The operation the question's interrogative clause asks for: the clause is
/// the last sentence that asks (a scene before it names nothing), and of the
/// operation words in it the first from the head of the question counts, so
/// "the sum of ..., per hour" asks for a sum.
fn named_operation(question: &str) -> Option<Named> {
    let sentences = sentences(question);
    let clause = sentences
        .iter()
        .rev()
        .find(|s| {
            question_words(s)
                .iter()
                .any(|w| INTERROGATIVES.contains(&w.as_str()))
        })
        .or(sentences.last())?;
    let padded = format!(" {} ", question_words(clause).join(" "));
    OPERATION_WORDS
        .iter()
        .flat_map(|(accepted, name, spellings)| {
            spellings.iter().map(move |word| (*accepted, *name, *word))
        })
        .filter_map(|(accepted, name, word)| {
            padded
                .find(&format!(" {word} "))
                .map(|at| (at, accepted, name, word))
        })
        .min_by_key(|(at, ..)| *at)
        .map(|(_, accepted, name, word)| Named {
            accepted,
            name,
            word,
            average: padded.contains(" average "),
        })
}

/// Whether the question asks for a percentage.
fn names_percentage(question: &str) -> bool {
    let lowered = question.to_lowercase();
    lowered.contains('%') || lowered.contains("percent")
}

/// The constants the question allows its working: counts it states in
/// digits or words, 100 where it asks for a percentage, and the unit factors
/// (an average's divisor, the number of quotes summed, is admitted where the
/// working divides, [`evaluate`]).
fn allowed_constants(question: &str) -> Vec<f64> {
    let mut allowed = operands(question);
    let lowered = question.to_lowercase();
    allowed.extend(
        lowered
            .split(|c: char| !c.is_alphabetic())
            .filter_map(|word| NUMBER_WORDS.iter().find(|(name, _)| *name == word))
            .map(|(_, value)| *value),
    );
    if names_percentage(question) {
        allowed.push(100.0);
    }
    allowed.extend(FACTORS);
    allowed
}

/// How closely a result must equal `reference`: the decimals it states.
fn tolerance(reference: &str) -> f64 {
    match reference.trim().split_once('.') {
        Some((_, fraction)) if !fraction.is_empty() => {
            0.5 * 10f64.powi(-(fraction.len() as i32)) + 1e-9
        }
        _ => {
            1e-9 * reference
                .trim()
                .parse::<f64>()
                .map_or(1.0, f64::abs)
                .max(1.0)
        }
    }
}

/// What evaluating a working found beside its value.
#[derive(Default)]
struct Tally {
    quotes: usize,
    /// How many of the quotes occur in the cited sections.
    from_sections: usize,
}

/// The unit a value is stated in.
#[derive(Clone, Debug, PartialEq)]
enum Unit {
    /// A constant: a count or a factor, which takes the unit of what it scales.
    Constant,
    /// A quoted unit: its base (`A`) and the factor to it (`mA` is 1e-3).
    Of { base: String, scale: f64 },
    /// Whatever a product or quotient of units is.
    Derived,
}

/// Units whose scale prefixes are read: `mA` is milli-ampere, `min` is not.
const BASE_UNITS: [&str; 13] = [
    "A", "V", "W", "Hz", "s", "B", "g", "m", "J", "F", "H", "Wh", "\u{3a9}",
];
const SCALE_PREFIXES: [(char, f64); 8] = [
    ('p', 1e-12),
    ('n', 1e-9),
    ('u', 1e-6),
    ('\u{b5}', 1e-6),
    ('m', 1e-3),
    ('k', 1e3),
    ('M', 1e6),
    ('G', 1e9),
];

/// The unit a quote's text states beside its number: a known unit with a
/// scale prefix is read as that scale of its base, any other text (`EUR`, a
/// bare number's none) is a base of its own, compared without case.
fn quoted_unit(quote: &str, number: &std::ops::Range<usize>) -> Unit {
    let beside = format!("{} {}", &quote[..number.start], &quote[number.end..]);
    let words: Vec<&str> = beside.split_whitespace().collect();
    let text = words
        .join(" ")
        .trim_matches(['.', ',', ';', ':', '(', ')'])
        .to_string();
    if BASE_UNITS.contains(&text.as_str()) {
        return Unit::Of {
            base: text,
            scale: 1.0,
        };
    }
    let mut chars = text.chars();
    if let Some(first) = chars.next() {
        let rest = chars.as_str();
        if let Some((_, scale)) = SCALE_PREFIXES.iter().find(|(prefix, _)| *prefix == first) {
            if BASE_UNITS.contains(&rest) {
                return Unit::Of {
                    base: rest.to_string(),
                    scale: *scale,
                };
            }
        }
    }
    Unit::Of {
        base: text.to_lowercase(),
        scale: 1.0,
    }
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
                    unit: Unit::Constant,
                })
            } else {
                Err(format!(
                    "the constant {value} is neither a count the question names, 100 for a \
                     percentage, a unit factor ({FACTORS:?}), nor, for an average, the number of \
                     quotes it sums"
                ))
            }
        }
        Expr::Apply(op, left, right) => {
            let a = evaluate(left, tally, reading)?;
            let b = match &**right {
                Expr::Constant(count)
                    if *op == '/'
                        && reading.average
                        && (count - quote_count(left) as f64).abs() < 1e-9 =>
                {
                    Measured {
                        value: *count,
                        unit: Unit::Constant,
                    }
                }
                other => evaluate(other, tally, reading)?,
            };
            apply(*op, &a, &b)
        }
    }
}

/// `a op b`, the units joined: a sum or difference takes the second quantity
/// in the first's unit (`40 mA + 2 A` is 2040 mA) and refuses units of
/// different bases; a product or quotient relates any.
fn apply(op: char, a: &Measured, b: &Measured) -> Result<Measured, String> {
    let (b_value, unit) = match (op, &a.unit, &b.unit) {
        ('+' | '-', Unit::Of { base: x, scale: sx }, Unit::Of { base: y, scale: sy }) => {
            if x != y {
                return Err(format!(
                    "the units {x:?} and {y:?} differ: only quantities of one unit are summed or \
                     taken from one another"
                ));
            }
            (b.value * sy / sx, a.unit.clone())
        }
        (_, Unit::Derived, _) | (_, _, Unit::Derived) => (b.value, Unit::Derived),
        ('+' | '-' | '*' | '/', Unit::Of { .. }, Unit::Constant) => (b.value, a.unit.clone()),
        ('+' | '-' | '*', Unit::Constant, Unit::Of { .. }) => (b.value, b.unit.clone()),
        (_, Unit::Constant, Unit::Constant) => (b.value, Unit::Constant),
        _ => (b.value, Unit::Derived),
    };
    let a = a.value;
    let b = b_value;
    let trivial = |why: &str| Err(format!("a trivial step ({a} {op} {b}): {why}"));
    let same = (a - b).abs() < 1e-9;
    let value = match op {
        '+' if a == 0.0 || b == 0.0 => return trivial("a sum with 0"),
        '+' => a + b,
        '*' if [a, b].iter().any(|x| *x == 0.0 || *x == 1.0) => {
            return trivial("a product with 0 or 1");
        }
        '*' => a * b,
        '-' if same => return trivial("a quantity taken from itself"),
        '-' if b == 0.0 => return trivial("a difference with 0"),
        '-' => a - b,
        '/' if b == 0.0 => return Err("a division by 0".into()),
        '/' if same => return trivial("a quantity divided by itself"),
        '/' if b == 1.0 => return trivial("a division by 1"),
        _ => a / b,
    };
    if value.is_finite() {
        Ok(Measured { value, unit })
    } else {
        Err(format!("the step {a} {op} {b} is not a finite number"))
    }
}

/// The bit of a working's last operation among the operations a question names.
fn top_bit(op: char) -> u8 {
    match op {
        '+' => ADD,
        '-' => SUB,
        '*' => MUL,
        _ => DIV,
    }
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
    let wanted = reference
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("{reference:?} is not a number"))?;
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
    let Some(named) = named_operation(question) else {
        return Err(
            "the question names no operation (sum, difference, product, ratio, average, \
             percent): without one any working would do"
                .into(),
        );
    };
    let expr = parse(working)?;
    let Expr::Apply(top, ..) = &expr else {
        return Err("the working is a single number, which is a lookup".into());
    };
    let mut tally = Tally::default();
    let reading = Reading {
        constants: allowed_constants(question),
        sections,
        question,
        average: named.average,
    };
    let result = evaluate(&expr, &mut tally, &reading)?.value;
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
    if top_bit(*top) & named.accepted == 0 {
        return Err(format!(
            "the working ends in `{top}`, not the {} the question asks for ({:?})",
            named.name, named.word
        ));
    }
    let close = (result - wanted).abs() <= tolerance(reference);
    if !close {
        return Err(format!("the working gives {result}, not {reference}"));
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
/// question and cuts no number there short.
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
    let value = number.value;
    let in_sections = sections
        .iter()
        .any(|text| quotes_number_of(text, quote, value));
    if in_sections || quotes_number_of(question, quote, value) {
        Ok(Quoted {
            value,
            unit: quoted_unit(quote, &number.bytes),
            in_sections,
        })
    } else {
        Err(format!(
            "the quote {quote:?} is not that number word for word in the cited sections or the \
             question"
        ))
    }
}

#[cfg(test)]
mod tests;
