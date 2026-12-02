// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiers that grade a model's numeric
// answers against a source exactly as the source writes its numbers, for its
// clients. If your team needs expertise in verifiable synthetic data or
// answer grading, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The one reader of the numbers a text states, as a table or a sentence
//! writes them. Admission of a task's reference and the grading of an answer
//! both read numbers here, so a figure is the same figure to each.
//!
//! * A dot is always a decimal point: `1.500` is 1.5, and European thousands
//!   dots are not read.
//! * A comma followed by exactly three digits groups thousands (`1,200`,
//!   `2,040`), unless the number before it is a bare `0` (`0,125` is 0.125).
//! * A comma followed by one or two digits is a decimal comma (`1,5`, `0,25`)
//!   unless it is inside a list of integers: three or more integers that
//!   ascend and are joined by commas, `and`, `or` or `&` (`40,50,60`), or
//!   a pair after a noun that numbers things (`pins 1,2`), or two such
//!   pairs that ascend (`1,2 and 10,11`). `between 1,5 and 2,5 V` does not
//!   ascend, so it is two decimals.
//! * A thin, narrow no-break or no-break space groups thousands; a plain
//!   space never does, since it separates the columns of a table.
//! * An exponent (`1e6` is 1000000) and a scale word (`2 million`, `3 thousand`
//!   is 3000) are read; a minus (a hyphen, figure dash, en dash or minus sign) is
//!   a sign only where it does not follow a letter or a digit; a hyphen after
//!   a word with a digit (`5V-12V`, `2019-2024`) begins the other end of a
//!   range; a number inside a name (`UART-2`, `I2C`) is none.

use std::ops::Range;

/// One number of a text: its value and the bytes it is written in, the sign,
/// exponent and scale word (`2 million`) included.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    /// The value.
    pub value: f64,
    /// Where it is written in the text.
    pub bytes: Range<usize>,
    /// How many digits it states after its decimal point.
    pub decimals: usize,
}

/// Nouns that number things: a pair of integers after one is a list
/// (`pins 1,2`), not a decimal.
const NUMBERED_THINGS: [&str; 20] = [
    "pins",
    "pin",
    "ports",
    "channels",
    "lines",
    "bits",
    "slots",
    "nodes",
    "items",
    "rows",
    "columns",
    "sections",
    "steps",
    "pages",
    "chapters",
    "figures",
    "tables",
    "registers",
    "lanes",
    "banks",
];

/// Words that join the items of a list.
const JOINERS: [&str; 4] = [" and ", " or ", " & ", ", "];

/// The characters a minus is written with: a hyphen, a figure dash, an en
/// dash and the minus sign. An em dash and the other dashes are punctuation.
fn is_minus(c: char) -> bool {
    matches!(c, '-' | '\u{2012}' | '\u{2013}' | '\u{2212}')
}

/// The most items of a list the walk around one comma reads to each side. A
/// list that long is a list whatever lies beyond, and the bound keeps the
/// reading of a text of many commas linear.
const MAX_LIST_WALK: usize = 64;

/// Characters a thousands group may be separated by: a comma and the thin,
/// narrow no-break and no-break spaces.
fn is_group_separator(c: char) -> bool {
    matches!(c, ',' | '\u{2009}' | '\u{202f}' | '\u{00a0}')
}

/// The characters of a text, with the questions the reader asks of them.
struct Chars {
    chars: Vec<(usize, char)>,
}

impl Chars {
    fn digit_at(&self, i: usize) -> bool {
        self.chars.get(i).is_some_and(|(_, c)| c.is_ascii_digit())
    }

    fn digits_from(&self, i: usize) -> usize {
        (i..).take_while(|j| self.digit_at(*j)).count()
    }

    fn starts_with_at(&self, i: usize, text: &str) -> bool {
        text.chars()
            .enumerate()
            .all(|(k, c)| self.chars.get(i + k).is_some_and(|(_, d)| *d == c))
    }

    fn text(&self, range: Range<usize>) -> String {
        self.chars[range].iter().map(|(_, c)| *c).collect()
    }

    /// The word that ends just before `end`, lowercased.
    fn word_before(&self, end: usize) -> String {
        let start = (0..end)
            .rev()
            .take_while(|j| self.chars[*j].1.is_alphabetic())
            .last()
            .unwrap_or(end);
        self.text(start..end).to_lowercase()
    }

    /// The integers of the list a comma at `comma` belongs to, in order: the
    /// runs of digits around it joined by a comma, `, `, ` and `, ` or ` or
    /// ` & `; and the start of the first.
    fn list_around(&self, comma: usize) -> (Vec<u64>, usize) {
        // Walk left from the digits before the comma.
        let mut runs: Vec<Range<usize>> = Vec::new();
        let mut end = comma;
        loop {
            let length = (0..end).rev().take_while(|j| self.digit_at(*j)).count();
            let start = end - length;
            // A run that is the end of a decimal or a name is no integer.
            let inside = start > 0 && matches!(self.chars[start - 1].1, '.' | '-')
                || start > 0 && self.chars[start - 1].1.is_alphabetic();
            if length == 0 || inside || runs.len() >= MAX_LIST_WALK {
                break;
            }
            runs.push(start..end);
            let joiner = if start >= 1 && self.chars[start - 1].1 == ',' {
                Some((start - 1, 1))
            } else {
                JOINERS
                    .iter()
                    .map(|j| (j, j.chars().count()))
                    .find(|(j, n)| start >= *n && self.starts_with_at(start - n, j))
                    .map(|(_, n)| (start - n, n))
            };
            match joiner {
                Some((before, _)) => end = before,
                None => break,
            }
        }
        runs.reverse();
        let first = runs.first().map_or(comma, |r| r.start);
        // Then right from the comma.
        let mut start = comma + 1;
        loop {
            let length = self.digits_from(start);
            if length == 0 {
                break;
            }
            let after = start + length;
            let spoiled = self
                .chars
                .get(after)
                .is_some_and(|(_, c)| c.is_alphabetic())
                || self.chars.get(after).is_some_and(|(_, c)| *c == '.')
                    && self.digit_at(after + 1);
            if spoiled || runs.len() >= 2 * MAX_LIST_WALK {
                break;
            }
            runs.push(start..after);
            if self.chars.get(after).is_some_and(|(_, c)| *c == ',') {
                start = after + 1;
                continue;
            }
            match JOINERS
                .iter()
                .find(|j| self.starts_with_at(after, j))
                .map(|j| j.chars().count())
            {
                Some(n) => start = after + n,
                None => break,
            }
        }
        // The runs left of the comma end at it; the run it splits is joined
        // by the walk right, so `1,2` is two runs.
        let values = runs
            .iter()
            .filter_map(|r| self.text(r.clone()).parse::<u64>().ok())
            .collect();
        (values, first)
    }

    /// Whether the comma at `comma`, before one or two digits, is inside a
    /// list of integers and so no decimal.
    fn in_list(&self, comma: usize) -> bool {
        let (values, first) = self.list_around(comma);
        let ascending = values.windows(2).all(|pair| pair[0] < pair[1]);
        let numbered =
            || NUMBERED_THINGS.contains(&self.word_before(first.saturating_sub(1)).as_str());
        ascending && (values.len() >= 3 || (values.len() == 2 && numbered()))
    }
}

/// The numbers `text` states, with where each is written.
#[must_use]
pub fn written_numbers(text: &str) -> Vec<Written> {
    let reader = Chars {
        chars: text.char_indices().collect(),
    };
    let chars = &reader.chars;
    let digit_at = |i: usize| reader.digit_at(i);
    // A comma before one or two digits is a decimal comma (`1,5`); before
    // three, a thousands group (`1,200`).
    let decimal_comma_at = |i: usize| (1..=2).contains(&reader.digits_from(i + 1));
    let mut found = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        if !chars[at].1.is_ascii_digit() {
            at += 1;
            continue;
        }
        let start = at;
        let before = start.checked_sub(1).map(|i| chars[i].1);
        let mut first_byte = chars[start].0;
        let mut negative = false;
        let mut name = before.is_some_and(char::is_alphabetic);
        if before.is_some_and(is_minus) {
            let word_end = start - 1;
            let mut word_start = word_end;
            while word_start > 0
                && (chars[word_start - 1].1.is_alphanumeric() || chars[word_start - 1].1 == '.')
            {
                word_start -= 1;
            }
            let word = &chars[word_start..word_end];
            if word.is_empty() {
                negative = true;
                first_byte = chars[word_end].0;
            } else {
                name = !word.iter().any(|(_, c)| c.is_ascii_digit());
            }
        }

        let mut digits = String::new();
        // Digits since the last separator: a separator opens a thousands
        // group only after one to three digits and before exactly three.
        let mut group = 0;
        let mut decimal = false;
        while at < chars.len() {
            let c = chars[at].1;
            // `0,125` is a decimal: no thousands group follows a bare zero.
            let bare_zero = digits == "0";
            let next_group = !decimal
                && is_group_separator(c)
                && !bare_zero
                && (1..=3).contains(&group)
                && (at + 1..at + 4).all(digit_at)
                && !digit_at(at + 4);
            if c.is_ascii_digit() {
                digits.push(c);
                group += 1;
            } else if (c == '.' && !decimal && digit_at(at + 1))
                || (c == ','
                    && !decimal
                    && !next_group
                    && group > 0
                    && (decimal_comma_at(at) || (bare_zero && digits_after_are_three(&reader, at)))
                    && !reader.in_list(at))
            {
                decimal = true;
                digits.push('.');
            } else if next_group {
                group = 0;
            } else {
                break;
            }
            at += 1;
        }
        let mut exponent = 0i32;
        if matches!(chars.get(at).map(|(_, c)| *c), Some('e' | 'E')) {
            let sign = chars.get(at + 1).map(|(_, c)| *c);
            let signed = matches!(sign, Some('+' | '-'));
            let first = at + 1 + usize::from(signed);
            if digit_at(first) {
                let mut end = first;
                let mut value = String::new();
                while digit_at(end) {
                    value.push(chars[end].1);
                    end += 1;
                }
                if let Ok(parsed) = value.parse::<i32>() {
                    exponent = if sign == Some('-') { -parsed } else { parsed };
                    at = end;
                }
            }
        }
        let mut scale = 1.0;
        let mut word_start = at;
        while chars.get(word_start).is_some_and(|(_, c)| *c == ' ') {
            word_start += 1;
        }
        let mut word_end = word_start;
        while chars.get(word_end).is_some_and(|(_, c)| c.is_alphabetic()) {
            word_end += 1;
        }
        let word: String = chars[word_start..word_end]
            .iter()
            .map(|(_, c)| c.to_ascii_lowercase())
            .collect();
        if let Some(factor) = [("thousand", 1e3), ("million", 1e6), ("billion", 1e9)]
            .iter()
            .find_map(|(name, factor)| (word == *name).then_some(*factor))
        {
            scale = factor;
            at = word_end;
        }
        let last_byte = chars.get(at).map_or(text.len(), |(byte, _)| *byte);
        if name {
            continue;
        }
        if let Ok(value) = digits.parse::<f64>() {
            let value = value * 10f64.powi(exponent) * scale;
            found.push(Written {
                value: if negative { -value } else { value },
                bytes: first_byte..last_byte,
                decimals: digits
                    .split_once('.')
                    .map_or(0, |(_, fraction)| fraction.len()),
            });
        }
    }
    found
}

/// Whether exactly three digits follow the comma at `comma`.
fn digits_after_are_three(reader: &Chars, comma: usize) -> bool {
    reader.digits_from(comma + 1) == 3
}

/// The numbers `text` states, in order ([`written_numbers`]).
#[must_use]
pub fn numbers(text: &str) -> Vec<f64> {
    written_numbers(text).into_iter().map(|n| n.value).collect()
}

/// The number `text` is when it states one number and nothing else, finite,
/// and the digits it states after its decimal point: a reference (`3,0`,
/// `1,250`, `-4`).
#[must_use]
pub fn sole_number(text: &str) -> Option<(f64, usize)> {
    let text = text.trim();
    let unsigned = match text.strip_prefix('+') {
        Some(rest) if rest.starts_with(['-', '+', '\u{2212}']) => return None,
        Some(rest) => rest,
        None => text,
    };
    let (sign, digits) = match unsigned.strip_prefix(['-', '\u{2212}']) {
        Some(rest) => ("-", rest),
        None => ("", unsigned),
    };
    // `.5` and `5.` are written as `0.5` and `5`; a point with no digit
    // beside it is no number.
    let digits = match digits.strip_suffix('.') {
        Some(whole) if whole.ends_with(|c: char| c.is_ascii_digit()) && !whole.contains('.') => {
            whole
        }
        _ => digits,
    };
    let padded = if digits.starts_with('.') {
        format!("{sign}0{digits}")
    } else {
        format!("{sign}{digits}")
    };
    let [only] = &written_numbers(&padded)[..] else {
        return None;
    };
    (only.bytes == (0..padded.len()) && only.value.is_finite())
        .then_some((only.value, only.decimals))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reference_is_one_number_and_nothing_else() {
        assert_eq!(sole_number(" 3,0 "), Some((3.0, 1)));
        assert_eq!(sole_number("-4"), Some((-4.0, 0)));
        assert_eq!(sole_number("2,040"), Some((2040.0, 0)));
        assert_eq!(sole_number("0.333"), Some((0.333, 3)));
        for not_a_reference in ["11 galleries", "10:45", "NaN", "inf", "three", "", "1 2"] {
            assert_eq!(sole_number(not_a_reference), None, "{not_a_reference}");
        }
    }

    #[test]
    fn a_reference_may_carry_a_plus_sign_a_bare_point_or_a_trailing_point() {
        assert_eq!(sole_number("+5"), Some((5.0, 0)));
        assert_eq!(sole_number(".5"), Some((0.5, 1)));
        assert_eq!(sole_number("5."), Some((5.0, 0)));
        assert_eq!(sole_number("-.5"), Some((-0.5, 1)));
        assert_eq!(sole_number("1e3"), Some((1000.0, 0)));
        assert_eq!(sole_number("3 thousand"), Some((3000.0, 0)));
        for not_a_reference in ["+-5", "++5", "+", ".", "5..", "+ 5", "5.5."] {
            assert_eq!(sole_number(not_a_reference), None, "{not_a_reference}");
        }
    }

    #[test]
    fn an_en_dash_or_a_figure_dash_is_a_minus_where_a_hyphen_is() {
        assert_eq!(numbers("\u{2013}40 \u{b0}C to 85 \u{b0}C"), [-40.0, 85.0]);
        assert_eq!(numbers("from \u{2012}5 V"), [-5.0]);
        assert_eq!(numbers("from \u{2212}5 V"), [-5.0]);
        // After a digit it is the other end of a range, after a letter a name.
        assert_eq!(numbers("5\u{2013}10 V"), [5.0, 10.0]);
        assert_eq!(numbers("UART\u{2013}2"), Vec::<f64>::new());
        // A label before a hyphenated number is a name: no number is read.
        assert_eq!(numbers("A-4"), Vec::<f64>::new());
    }

    #[test]
    fn a_long_list_of_integers_is_read_in_linear_time() {
        // Every comma is before one or two digits, so each one asks whether
        // it is inside a list; the list is as long as the text.
        let list: Vec<String> = (0..9000).map(|n| (n % 99 + 1).to_string()).collect();
        let text = list.join(",");
        let started = std::time::Instant::now();
        let read = numbers(&text);
        assert!(!read.is_empty());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "{:?} for {} bytes",
            started.elapsed(),
            text.len()
        );
    }
}
