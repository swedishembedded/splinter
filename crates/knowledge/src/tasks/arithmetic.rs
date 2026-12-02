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
//! * a quote's unit is the word beside its number, as written (`mA`, not
//!   `mW`, and `5 MW` is no `5 mW`); a unit follows every step: a sum or
//!   difference is over one unit (`mA` and `A` are scaled to the first
//!   quote's, `mA` and `V` refused), a product or quotient of units is
//!   their product or quotient (`A` over `mA` is a number), and a count
//!   scales a quantity without changing its unit;
//! * a constant is a count the question names, 100 where it asks for a
//!   percentage, a unit factor ([`FACTORS`]), or, where it asks for an average,
//!   the number of quotes the sum it divides holds;
//! * no operation is trivial (`a - a`, `a / a`, a product with 0 or 1, a sum with 0)
//!   and the working combines at least two quoted numbers, so a number that is
//!   only looked up or rescaled is no derivation;
//! * the working's last operation is the one the question's asking clause
//!   names first ([`named_operation`]), and a question naming none is
//!   refused;
//! * the result equals the reference at the precision the reference states:
//!   `0.333` is `1/3`.
//!
//! Numbers are read as a table writes them (`numbers`): a comma between
//! digits is a decimal separator only before one or two digits and outside a
//! list of integers (`1,5` is 1.5, `1,2 and 10,11` is four pins, `1,500` is
//! 1500); a dot is always a decimal point (`1.500` is 1.5; European
//! thousands dots are not read). A reference may write its decimals with a
//! comma.
//!
//! Nothing is searched for: a reference some combination of the task's
//! numbers happens to equal is admitted only when the working says which.

mod numbers;
mod parse;

pub use numbers::operands;
use numbers::{quotes_number_of, written_numbers};
use parse::{parse, Expr};
use std::collections::BTreeMap;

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

/// The comparatives that end "how many amperes more", "how much larger": a
/// difference, unless `times` comes first ("how many times larger").
const COMPARATIVES: [&str; 9] = [
    "more", "less", "fewer", "larger", "smaller", "greater", "higher", "lower", "bigger",
];

/// The words, after "how many" or "how much", a comparative may follow
/// ("how many amperes more").
const COMPARED_WITHIN: usize = 2;

/// Words that open a sentence that says how to write the answer, whatever
/// follows ("Work it out, then end ...", "Round to 2 decimals"), and the ones
/// that do so only where the sentence speaks of the answer ("Give the answer
/// in mA", but "Give the sum of ...").
const INSTRUCTION_OPENERS: [&str; 4] = ["work", "end", "round", "answer"];
const INSTRUCTION_WHEN_ABOUT_THE_ANSWER: [&str; 3] = ["give", "state", "report"];
const ANSWER_WORDS: [&str; 4] = ["answer", "reply", "result", "it"];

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
    /// What it is called, and the words of the question that name it.
    name: &'static str,
    word: String,
    /// Whether the question asks for an average, or for a percentage.
    average: bool,
    percentage: bool,
}

/// A sentence of a question, and whether it ends in `?`.
struct Sentence<'a> {
    text: &'a str,
    asks: bool,
}

/// The sentences of `text`: a `?` or `!` ends one, a `.` or `;` only where
/// whitespace or the end follows, so `1.5 A` is one number.
fn sentences(text: &str) -> Vec<Sentence<'_>> {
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
            found.push(Sentence {
                text: &text[start..at],
                asks: c == '?',
            });
            start = at + c.len_utf8();
        }
    }
    found.push(Sentence {
        text: &text[start..],
        asks: false,
    });
    found
}

/// The words of `text`, lowercased; a `%` is a word of its own (`20%`).
fn question_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('%', " % ")
        .split(|c: char| !(c.is_alphanumeric() || c == '%'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Whether `words` say how to write the answer rather than what to find.
fn instructs(words: &[String]) -> bool {
    let Some(first) = words.first().map(String::as_str) else {
        return false;
    };
    INSTRUCTION_OPENERS.contains(&first)
        || (INSTRUCTION_WHEN_ABOUT_THE_ANSWER.contains(&first)
            && words.iter().any(|w| ANSWER_WORDS.contains(&w.as_str())))
}

/// Where `phrase` (words joined by spaces) starts in `words`.
fn find_phrase(words: &[String], phrase: &str) -> Option<usize> {
    let wanted: Vec<&str> = phrase.split(' ').collect();
    words
        .windows(wanted.len())
        .position(|window| window.iter().zip(&wanted).all(|(w, p)| w == p))
}

/// Where a "how many ... more" or "how much larger" starts in `words`, and
/// the words it spans.
fn find_comparison(words: &[String]) -> Option<(usize, String)> {
    (0..words.len().saturating_sub(2)).find_map(|at| {
        if words[at] != "how" || !matches!(words[at + 1].as_str(), "many" | "much") {
            return None;
        }
        let tail = &words[at + 2..];
        let within = tail.iter().take(COMPARED_WITHIN + 1);
        for (offset, word) in within.enumerate() {
            if word == "times" {
                return None;
            }
            if COMPARATIVES.contains(&word.as_str()) {
                return Some((at, words[at..at + 3 + offset].join(" ")));
            }
        }
        None
    })
}

/// The operation the words of one clause ask for: of the operation words in
/// it the first from the head counts, so "the sum of ..., per hour" asks for
/// a sum.
fn operation_in(words: &[String]) -> Option<Named> {
    OPERATION_WORDS
        .iter()
        .flat_map(|(accepted, name, spellings)| {
            spellings.iter().map(move |word| (*accepted, *name, *word))
        })
        .filter_map(|(accepted, name, word)| {
            find_phrase(words, word).map(|at| (at, accepted, name, word.to_string()))
        })
        .chain(find_comparison(words).map(|(at, phrase)| (at, SUB, "difference", phrase)))
        .min_by_key(|(at, ..)| *at)
        .map(|(_, accepted, name, word)| Named {
            accepted,
            name,
            word,
            average: words.iter().any(|w| w == "average"),
            percentage: words
                .iter()
                .any(|w| matches!(w.as_str(), "%" | "percent" | "percentage")),
        })
}

/// The operation a question asks for. The asking clause is the last
/// sentence that ends in `?`, or, where none does, the last that names an
/// operation; a sentence that says how to write the answer ("Work it out,
/// then end your reply with 'The answer is' and the number") is never the
/// clause, and a scene before the clause names nothing.
fn named_operation(question: &str) -> Option<Named> {
    let sentences = sentences(question);
    let asked: Vec<(&Sentence<'_>, Vec<String>)> = sentences
        .iter()
        .map(|s| (s, question_words(s.text)))
        .filter(|(_, words)| !instructs(words))
        .collect();
    if let Some((_, words)) = asked.iter().rev().find(|(s, _)| s.asks) {
        return operation_in(words);
    }
    asked
        .iter()
        .rev()
        .find_map(|(_, words)| operation_in(words))
}

/// The constants the question allows its working: counts it states in
/// digits or words, 100 where its asking clause is for a percentage, and the
/// unit factors (an average's divisor, the number of quotes summed, is
/// admitted where the working divides, [`evaluate`]).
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
    allowed.extend(FACTORS);
    allowed
}

/// The number a reference states and its text with a dot for the decimal
/// point: a reference may write its decimals with a comma (`3,0`), as a
/// table does ([`operands`]).
fn reference_number(reference: &str) -> Option<(f64, String)> {
    let text = reference.trim();
    let decimal_comma = text.split_once(',').is_some_and(|(whole, fraction)| {
        !whole.is_empty()
            && whole
                .trim_start_matches(['-', '\u{2212}'])
                .chars()
                .all(|c| c.is_ascii_digit())
            && (1..=2).contains(&fraction.len())
            && fraction.chars().all(|c| c.is_ascii_digit())
    });
    let text = if decimal_comma {
        text.replace(',', ".")
    } else {
        text.to_string()
    };
    let value = text.parse::<f64>().ok().filter(|n| n.is_finite())?;
    Some((value, text))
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
    /// A count or a pure number, which takes the unit of what it scales.
    Constant,
    /// Units to a power each (`A` is `{A: 1}`, a rate `{V: 1, A: -1}`), and
    /// the factor from the value's scale to them (`mA` is 1e-3).
    Of { powers: Powers, scale: f64 },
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

impl Unit {
    fn base(name: &str, scale: f64) -> Self {
        Self::Of {
            powers: BTreeMap::from([(name.to_string(), 1)]),
            scale,
        }
    }
}

/// The unit a quote states beside its number: the word after it, or the
/// symbol attached before it (`$5`), as written. A known unit with a scale
/// prefix is that scale of its base (`mW` is not `MW`); any other text
/// (`EUR`, `sensors`) is a unit of its own, a label, and a quote with none
/// is a count.
fn quoted_unit(quote: &str, number: &std::ops::Range<usize>) -> Unit {
    let is_unit_char = |c: char| !c.is_whitespace() && !c.is_ascii_digit();
    let trim = |word: &str| {
        word.trim_matches(['.', ',', ';', ':', '(', ')', '\'', '"'])
            .to_string()
    };
    let after = trim(
        quote[number.end..]
            .trim_start()
            .split(|c: char| !is_unit_char(c))
            .next()
            .unwrap_or_default(),
    );
    let text = if after.is_empty() {
        let before = &quote[..number.start];
        trim(
            &before[before.rfind(|c: char| !is_unit_char(c)).map_or(0, |at| {
                at + before[at..].chars().next().map_or(0, char::len_utf8)
            })..],
        )
    } else {
        after
    };
    if text.is_empty() {
        return Unit::Constant;
    }
    if BASE_UNITS.contains(&text.as_str()) {
        return Unit::base(&text, 1.0);
    }
    let mut chars = text.chars();
    if let Some(first) = chars.next() {
        let rest = chars.as_str();
        if let Some((_, scale)) = SCALE_PREFIXES.iter().find(|(prefix, _)| *prefix == first) {
            if BASE_UNITS.contains(&rest) {
                return Unit::base(rest, *scale);
            }
        }
    }
    Unit::base(&text, 1.0)
}

/// Whether `unit` is a known quantity (`A`), not a label (`sensors`).
fn is_physical(name: &str) -> bool {
    BASE_UNITS.contains(&name)
}

/// The unit as a refusal names it: `A`, `A*V`, `V/A`.
fn describe(powers: &Powers) -> String {
    let side = |sign: i32| {
        powers
            .iter()
            .filter(|(_, p)| p.signum() == sign)
            .map(|(name, p)| match p.abs() {
                1 => name.clone(),
                n => format!("{name}^{n}"),
            })
            .collect::<Vec<_>>()
            .join("*")
    };
    match (side(1), side(-1)) {
        (up, down) if down.is_empty() => up,
        (up, down) if up.is_empty() => format!("1/{down}"),
        (up, down) => format!("{up}/{down}"),
    }
}

/// Units to a power each, by name.
type Powers = BTreeMap<String, i32>;

/// A unit's powers and the scale of the value stated in it.
type Quantity<'a> = (&'a Powers, f64);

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
                        && is_sum_of_quotes(left)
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

/// The powers of a product or quotient of units, and the factor of their
/// scale. A label (`sensors`) beside a known unit is a count of it and drops
/// out, so `3 sensors * 40 mA` is milliamperes.
fn combine(op: char, (a, scale_a): Quantity<'_>, (b, scale_b): Quantity<'_>) -> Unit {
    let sign = if op == '*' { 1 } else { -1 };
    let physical = |powers: &Powers| powers.keys().any(|name| is_physical(name));
    let mut powers = Powers::new();
    if physical(a) || !physical(b) {
        for (name, power) in a {
            *powers.entry(name.clone()).or_insert(0) += power;
        }
    }
    if physical(b) || !physical(a) {
        for (name, power) in b {
            *powers.entry(name.clone()).or_insert(0) += sign * power;
        }
    }
    powers.retain(|_, power| *power != 0);
    let scale = if op == '*' {
        scale_a * scale_b
    } else {
        scale_a / scale_b
    };
    Unit::Of { powers, scale }
}

/// The two values of `a op b` on one footing, and the unit of the result: a
/// sum or difference takes the second quantity in the first's unit (`40 mA +
/// 2 A` is 2040 mA) and refuses units that differ; a product or quotient
/// carries the units of both, a count scaling a quantity without changing its
/// unit, and units that cancel leave the pure number they are (`2 A / 40 mA`
/// is 50).
fn join(op: char, a: &Measured, b: &Measured) -> Result<(f64, f64, Unit), String> {
    let (powers_a, scale_a, powers_b, scale_b) = match (&a.unit, &b.unit) {
        (Unit::Constant, Unit::Constant) => return Ok((a.value, b.value, Unit::Constant)),
        (Unit::Of { .. }, Unit::Constant) => return Ok((a.value, b.value, a.unit.clone())),
        (Unit::Constant, Unit::Of { powers, scale }) if op != '/' => {
            return Ok((
                a.value,
                b.value,
                Unit::Of {
                    powers: powers.clone(),
                    scale: *scale,
                },
            ));
        }
        (Unit::Constant, Unit::Of { powers, scale }) => (&Powers::new(), 1.0, powers, *scale),
        (
            Unit::Of {
                powers: powers_a,
                scale: scale_a,
            },
            Unit::Of {
                powers: powers_b,
                scale: scale_b,
            },
        ) => (powers_a, *scale_a, powers_b, *scale_b),
    };
    if matches!(op, '+' | '-') {
        if powers_a != powers_b {
            return Err(format!(
                "the units {:?} and {:?} differ: only quantities of one unit are summed or taken \
                 from one another",
                describe(powers_a),
                describe(powers_b)
            ));
        }
        return Ok((a.value, b.value * scale_b / scale_a, a.unit.clone()));
    }
    match combine(op, (powers_a, scale_a), (powers_b, scale_b)) {
        Unit::Of { powers, .. } if powers.is_empty() => {
            Ok((a.value * scale_a, b.value * scale_b, Unit::Constant))
        }
        unit => Ok((a.value, b.value, unit)),
    }
}

/// `a op b`, the units joined ([`join`]).
fn apply(op: char, a: &Measured, b: &Measured) -> Result<Measured, String> {
    let (a, b, unit) = join(op, a, b)?;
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
    let (wanted, reference) =
        reference_number(reference).ok_or_else(|| format!("{reference:?} is not a number"))?;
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
        constants: allowed_constants(question, named.percentage),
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
    if (result - wanted).abs() > tolerance(&reference) {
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
