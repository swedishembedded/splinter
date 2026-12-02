// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What an arithmetic question asks: its asking clause, the operation the
//! clause names, and the unit it asks the answer in.

use super::measure;
use super::order::{self, Order};

const ADD: u8 = 1;
const SUB: u8 = 2;
const MUL: u8 = 4;
const DIV: u8 = 8;

/// The operations a question may name, by the words that name them: the
/// operations a working may end in for each, and the name given in a refusal.
/// A total of repeated quantities is a product, an average and a "how many
/// times" are quotients. Percentages are read by their two shapes
/// ([`percentage`]), not by a word. Words that also describe a scene ("at all
/// times", "more than 1 A") are absent: they name an operation only as the
/// phrase that asks for one.
const OPERATION_WORDS: [(u8, &str, &[&str]); 5] = [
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
];

/// The comparatives that end "how many amperes more", "how much larger": a
/// difference, unless `times` comes first ("how many times larger").
pub(super) const COMPARATIVES: &[&str] = &[
    "more", "less", "fewer", "larger", "smaller", "greater", "higher", "lower", "bigger",
];

/// The words, after "how many" or "how much", a comparative may follow
/// ("how many amperes more").
const COMPARED_WITHIN: usize = 2;

/// Words that open a sentence that says how to write the answer, whatever
/// follows ("Work it out, then end ...", "Round to 2 decimals"), and the ones
/// that do so only where the sentence speaks of the answer ("Give the answer
/// in mA", but "Give the sum of ...").
const INSTRUCTION_OPENERS: &[&str] = &["work", "end", "round", "answer"];
const INSTRUCTION_WHEN_ABOUT_THE_ANSWER: &[&str] =
    &["give", "state", "report", "express", "provide"];
const ANSWER_WORDS: &[&str] = &["answer", "reply", "result", "it"];

/// Abbreviations whose dot does not end a sentence (`typ.`, `max.`),
/// besides any word with a dot inside (`e.g.`, `i.e.`) and an initial.
const ABBREVIATIONS: &[&str] = &[
    "typ", "max", "min", "approx", "etc", "vs", "nom", "fig", "eq", "no", "cf", "incl", "excl",
    "avg", "ca", "resp", "ref", "sec",
];

/// Words after "in", "as" or "how many" that are not a unit.
const NOT_UNITS: &[&str] = &[
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "each",
    "every",
    "all",
    "total",
    "whole",
    "exact",
    "exactly",
    "terms",
    "order",
    "other",
    "such",
    "which",
    "what",
    "how",
    "any",
    "both",
    "either",
    "fact",
    "general",
    "addition",
    "particular",
    "one",
    "words",
    "figures",
    "numbers",
    "decimals",
    "decimal",
    "integers",
    "integer",
    "times",
    "much",
];

/// The operation a question asks for.
pub(super) struct Named {
    /// The operations a working may end in for it.
    pub(super) accepted: u8,
    /// What it is called, and the words of the question that name it.
    pub(super) name: &'static str,
    pub(super) word: String,
    /// Whether the question asks for an average, whose divisor may be the
    /// number of quotes it sums.
    pub(super) average: bool,
    /// Whether it asks for a percentage, whose 100 the working may state.
    pub(super) percentage: bool,
    /// Whether the answer is a pure number (a ratio, "how many times", a
    /// percentage): the working's result must then have no unit.
    pub(super) pure_number: bool,
    /// The units the question asks the answer in, as written: after "in" or
    /// "as", beside "how many" or alone in brackets, in its asking clause and
    /// what follows it, where the word is a unit ([`asked_symbol`]), a name read as its symbol.
    pub(super) asked: Vec<String>,
    /// The two operands the question names and the order the working takes
    /// them in, for a percentage, a ratio or a comparison with "than".
    pub(super) order: Option<Order>,
    /// Whether the answer to "how many more" is a positive quantity.
    pub(super) positive: bool,
}

impl Named {
    /// Whether a working may end in `op`.
    pub(super) fn accepts(&self, op: char) -> bool {
        let bit = match op {
            '+' => ADD,
            '-' => SUB,
            '*' => MUL,
            _ => DIV,
        };
        bit & self.accepted != 0
    }
}

/// A sentence of a question, and whether it ends in `?`.
struct Sentence<'a> {
    text: &'a str,
    asks: bool,
}

/// The sentences of `text`: a `?` or `!` ends one; a `.` or `;` only where
/// whitespace or the end follows (so `1.5 A` is one number), the next word
/// does not start in lower case or with a digit, and the word before it is
/// no abbreviation (`typ.`, `max.`, `e.g.`) or initial (a single letter after no number).
fn sentences(text: &str) -> Vec<Sentence<'_>> {
    let mut found = Vec::new();
    let mut start = 0;
    let mut following = text.char_indices().peekable();
    while let Some((at, c)) = following.next() {
        let ends = match c {
            '?' | '!' => true,
            ';' => following
                .peek()
                .is_none_or(|(_, next)| next.is_whitespace()),
            '.' => {
                let rest = &text[at + 1..];
                let next = rest.trim_start().chars().next();
                (rest.is_empty() || rest.starts_with(char::is_whitespace))
                    && !next.is_some_and(|n| n.is_lowercase() || n.is_ascii_digit())
                    && !is_abbreviation(&text[start..at])
            }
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

/// Whether the last word of `before` (the text up to a dot) is an
/// abbreviation: listed, with a dot inside, or one letter that follows no
/// number (an initial or a label; after a number it is a unit, `2 A.`).
fn is_abbreviation(before: &str) -> bool {
    let mut words = before.rsplit(char::is_whitespace);
    let word = words
        .next()
        .unwrap_or_default()
        .trim_matches(['(', '"', '\'']);
    let mut letters = word.chars();
    let single = letters.next().is_some_and(char::is_alphabetic) && letters.next().is_none();
    let after_number = words
        .next()
        .is_some_and(|previous| previous.ends_with(|c: char| c.is_ascii_digit()));
    (single && !after_number)
        || word.contains('.')
        || ABBREVIATIONS.contains(&word.to_lowercase().as_str())
}

/// The words of `text`, lowercased; a `%` is a word of its own (`20%`).
pub(super) fn question_words(text: &str) -> Vec<String> {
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

/// Where the clause asks for a percentage, and how it words it: `a as a
/// percent of b` or `percent change from a to b`. These are the only shapes
/// that say which number the 100 scales and which is the base.
fn percentage(words: &[String]) -> Option<(usize, String)> {
    let is_percent = |w: &String| matches!(w.as_str(), "%" | "percent" | "percentage");
    let after = |from: usize, word: &str| {
        words[from..]
            .iter()
            .position(|w| w == word)
            .map(|offset| from + offset)
    };
    (0..words.len()).find_map(|at| {
        if !is_percent(&words[at]) {
            return None;
        }
        let as_a = at >= 2 && words[at - 2] == "as" && words[at - 1] == "a";
        if as_a && after(at, "of").is_some() {
            return Some((at - 2, "as a percent of".to_string()));
        }
        let change = words
            .get(at + 1)
            .is_some_and(|w| matches!(w.as_str(), "change" | "increase" | "decrease"));
        let from = after(at + 1, "from")?;
        (change && after(from, "to").is_some()).then(|| (at, "percent change from".to_string()))
    })
}

/// The operation the words of one clause ask for: of the operation words in
/// it the first from the head counts, so "the sum of ..., per hour" asks for
/// a sum. A percentage word that is no percentage shape is refused.
fn operation_in(words: &[String]) -> Result<Named, String> {
    let words_at = OPERATION_WORDS
        .iter()
        .flat_map(|(accepted, name, spellings)| {
            spellings.iter().map(move |word| (*accepted, *name, *word))
        })
        .filter_map(|(accepted, name, word)| {
            find_phrase(words, word).map(|at| (at, accepted, name, word.to_string()))
        })
        .chain(find_comparison(words).map(|(at, phrase)| (at, SUB, "difference", phrase)))
        .chain(percentage(words).map(|(at, phrase)| (at, MUL | DIV, "percentage", phrase)))
        .min_by_key(|(at, ..)| *at);
    // A percentage word the shapes do not read is refused, whatever else the
    // clause names: the 100 would scale a number the working may not have.
    let percentage_word = words
        .iter()
        .any(|w| matches!(w.as_str(), "%" | "percent" | "percentage"));
    if percentage_word && percentage(words).is_none() {
        return Err(PERCENTAGE_SHAPES.into());
    }
    let Some((_, accepted, name, word)) = words_at else {
        return Err(
            "the question names no operation (sum, difference, product, ratio, \
                    average, percent): without one any working would do"
                .into(),
        );
    };
    Ok(Named {
        accepted,
        name,
        average: word == "average",
        percentage: name == "percentage",
        pure_number: name == "percentage" || word == "ratio" || word == "how many times",
        order: order::from_clause(words, name, &word)?,
        positive: name == "difference" && word.starts_with("how"),
        word,
        asked: Vec::new(),
    })
}

const PERCENTAGE_SHAPES: &str =
    "a percentage is asked only as \"a as a percent of b\" or \"percent change from a to b\"";

/// Standard unit symbols, which name a unit asked for wherever the text
/// writes them, beside a number or not (`in A`).
const STANDARD_UNITS: &[&str] = &[
    "A",
    "mA",
    "\u{b5}A",
    "uA",
    "V",
    "mV",
    "\u{b5}V",
    "kV",
    "W",
    "mW",
    "\u{b5}W",
    "kW",
    "MW",
    "Hz",
    "kHz",
    "MHz",
    "GHz",
    "\u{3a9}",
    "k\u{3a9}",
    "M\u{3a9}",
    "ohm",
    "J",
    "kJ",
    "F",
    "\u{b5}F",
    "nF",
    "pF",
    "H",
    "mH",
    "\u{b5}H",
    "s",
    "ms",
    "\u{b5}s",
    "us",
    "ns",
    "m",
    "cm",
    "mm",
    "km",
    "kg",
    "g",
    "mg",
    "\u{b0}C",
    "\u{b0}F",
    "K",
    "dB",
    "Ah",
    "mAh",
    "Wh",
    "kWh",
    "bps",
    "baud",
    "%",
    "percent",
    "percentage",
];

/// Unit names, as a question spells them, and the symbol each stands for. A
/// result is in a unit asked by name only where it is in that symbol.
const UNIT_NAMES: &[(&str, &str)] = &[
    ("amp", "A"),
    ("amps", "A"),
    ("ampere", "A"),
    ("amperes", "A"),
    ("milliamp", "mA"),
    ("milliamps", "mA"),
    ("milliampere", "mA"),
    ("milliamperes", "mA"),
    ("microamp", "\u{b5}A"),
    ("microamps", "\u{b5}A"),
    ("microampere", "\u{b5}A"),
    ("microamperes", "\u{b5}A"),
    ("volt", "V"),
    ("volts", "V"),
    ("millivolt", "mV"),
    ("millivolts", "mV"),
    ("microvolt", "\u{b5}V"),
    ("microvolts", "\u{b5}V"),
    ("kilovolt", "kV"),
    ("kilovolts", "kV"),
    ("watt", "W"),
    ("watts", "W"),
    ("milliwatt", "mW"),
    ("milliwatts", "mW"),
    ("microwatt", "\u{b5}W"),
    ("microwatts", "\u{b5}W"),
    ("kilowatt", "kW"),
    ("kilowatts", "kW"),
    ("megawatt", "MW"),
    ("megawatts", "MW"),
    ("ohms", "\u{3a9}"),
    ("kilohm", "k\u{3a9}"),
    ("kilohms", "k\u{3a9}"),
    ("megohm", "M\u{3a9}"),
    ("megohms", "M\u{3a9}"),
    ("hertz", "Hz"),
    ("kilohertz", "kHz"),
    ("megahertz", "MHz"),
    ("gigahertz", "GHz"),
    ("joule", "J"),
    ("joules", "J"),
    ("kilojoule", "kJ"),
    ("kilojoules", "kJ"),
    ("farad", "F"),
    ("farads", "F"),
    ("microfarad", "\u{b5}F"),
    ("microfarads", "\u{b5}F"),
    ("nanofarad", "nF"),
    ("nanofarads", "nF"),
    ("picofarad", "pF"),
    ("picofarads", "pF"),
    ("henry", "H"),
    ("henries", "H"),
    ("second", "s"),
    ("seconds", "s"),
    ("millisecond", "ms"),
    ("milliseconds", "ms"),
    ("microsecond", "\u{b5}s"),
    ("microseconds", "\u{b5}s"),
    ("nanosecond", "ns"),
    ("nanoseconds", "ns"),
    ("minute", "min"),
    ("minutes", "min"),
    ("hour", "h"),
    ("hours", "h"),
    ("meter", "m"),
    ("meters", "m"),
    ("metre", "m"),
    ("metres", "m"),
    ("centimeter", "cm"),
    ("centimeters", "cm"),
    ("millimeter", "mm"),
    ("millimeters", "mm"),
    ("kilometer", "km"),
    ("kilometers", "km"),
    ("gram", "g"),
    ("grams", "g"),
    ("milligram", "mg"),
    ("milligrams", "mg"),
    ("kilogram", "kg"),
    ("kilograms", "kg"),
    ("kelvin", "K"),
    ("decibel", "dB"),
    ("decibels", "dB"),
];

/// The unit `token` asks for, as the symbol a result must be in: the token
/// itself where it is a unit the text writes beside a number (`known`) or a
/// standard symbol, the symbol of a unit name (`milliamps` is `mA`), and none
/// for the words that follow "in", "as" or "how many" without being a unit.
/// Symbols are compared as written, so `A` (ampere) is not the article `a`.
/// Any other word is no unit: "in spring", "in idle", "in current" ask for
/// none.
fn asked_symbol(token: &str, known: &[String]) -> Option<String> {
    if NOT_UNITS.contains(&token) || COMPARATIVES.contains(&token) {
        return None;
    }
    if STANDARD_UNITS.contains(&token) || known.iter().any(|unit| unit == token) {
        return Some(token.to_string());
    }
    let lower = token.to_lowercase();
    UNIT_NAMES
        .iter()
        .find(|(name, _)| *name == lower)
        .map(|(_, symbol)| (*symbol).to_string())
}

/// The units `text` asks the answer in, as written: the unit after "in" or
/// "as", or after "how many", or a unit alone in brackets (`draw (A)?`).
fn asked_units(text: &str, known: &[String]) -> Vec<String> {
    let bare = |t: &str| {
        t.trim_matches(|c: char| !(c.is_alphanumeric() || matches!(c, '%' | '\u{b0}')))
            .to_string()
    };
    let raw: Vec<&str> = text.split_whitespace().collect();
    let tokens: Vec<String> = raw.iter().map(|t| bare(t)).collect();
    let mut asked: Vec<String> = Vec::new();
    let mut ask = |token: &str| {
        if let Some(unit) = asked_symbol(token, known) {
            if !asked.contains(&unit) {
                asked.push(unit);
            }
        }
    };
    for (at, token) in tokens.iter().enumerate() {
        let lower = token.to_lowercase();
        let how_many = lower == "many" && at > 0 && tokens[at - 1].eq_ignore_ascii_case("how");
        if how_many || lower == "in" || lower == "as" {
            if let Some(next) = tokens.get(at + 1) {
                ask(next);
            }
        }
        let closed = raw[at].trim_end_matches(['?', '.', ',', ';', ':', '!']);
        if let Some(inside) = closed
            .strip_prefix('(')
            .and_then(|t| t.strip_suffix(')'))
            .or_else(|| closed.strip_prefix('[').and_then(|t| t.strip_suffix(']')))
        {
            ask(inside);
        }
    }
    asked
}

/// The operation a question asks for. The asking clause is the last sentence
/// that ends in `?`; a sentence that says how to write the answer ("Work it
/// out, then end your reply with 'The answer is' and the number", "Give the
/// answer in mA?") is never the clause, and a scene before the clause names
/// nothing. The unit asked is read from the clause and what follows it.
///
/// # Errors
/// That no sentence asks, or the clause names no operation or a percentage
/// in no shape that is admitted.
pub(super) fn named_operation(question: &str, sections: &[String]) -> Result<Named, String> {
    let sentences = sentences(question);
    let asked: Vec<(usize, Vec<String>)> = sentences
        .iter()
        .enumerate()
        .filter(|(_, s)| s.asks)
        .map(|(at, s)| (at, question_words(s.text)))
        .filter(|(_, words)| !instructs(words))
        .collect();
    let Some((at, words)) = asked.last() else {
        return Err(
            "the question asks nothing: its asking clause is the last sentence ending \
                    in ?, and none does"
                .into(),
        );
    };
    let mut named = operation_in(words)?;
    let known: Vec<String> = sections
        .iter()
        .map(String::as_str)
        .chain([question])
        .flat_map(|text| measure::Layout::of(text).units_written())
        .collect();
    named.asked = sentences[*at..]
        .iter()
        .flat_map(|s| asked_units(s.text, &known))
        .fold(Vec::new(), |mut all, unit| {
            if !all.contains(&unit) {
                all.push(unit);
            }
            all
        });
    Ok(named)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_do_not_end_at_an_abbreviation_or_a_decimal_point() {
        let text = "At typ. 5 V, max. 40 mA, e.g. idle, 1.5 A flows. What is it?";
        let found: Vec<&str> = sentences(text).iter().map(|s| s.text).collect();
        assert_eq!(found.len(), 3, "{found:?}");
        assert!(sentences(text)[1].asks);
    }
}
