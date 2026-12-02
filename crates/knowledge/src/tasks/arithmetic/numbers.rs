// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The numbers a text states, as a table or a sentence writes them.

/// One number of a text: its value and the bytes it is written in, the sign,
/// exponent and scale word (`2 million`) included.
pub(super) struct Written {
    pub(super) value: f64,
    pub(super) bytes: std::ops::Range<usize>,
}

pub(super) fn is_minus(c: char) -> bool {
    c == '-' || c == '\u{2212}'
}

/// Characters a thousands group may be separated by: a comma and the thin,
/// narrow no-break and no-break spaces. A plain space never is, since it
/// separates the columns of a table (`12 100 mA` is two numbers).
pub(super) fn is_group_separator(c: char) -> bool {
    matches!(c, ',' | '\u{2009}' | '\u{202f}' | '\u{00a0}')
}

/// The numbers `text` states, with where each is written. Thousands
/// separators (`1,200`, `1\u{202f}000\u{202f}000`), decimals (`1.5`, and a
/// comma with one or two digits after it, `1,5`), an exponent (`1e6`) and a
/// scale word (`2 million`) are read; a minus is a sign only
/// where it does not follow a letter or a digit; a hyphen after a word with a
/// digit (`5V-12V`, `2019-2024`) begins the other end of a range; a number
/// inside a name (`UART-2`, `I2C`) is none.
pub(super) fn written_numbers(text: &str) -> Vec<Written> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let digit_at = |i: usize| chars.get(i).is_some_and(|(_, c)| c.is_ascii_digit());
    // A comma before one or two digits is a decimal comma (`1,5`); before
    // three, a thousands group (`1,200`).
    let decimal_comma_at =
        |i: usize| (1..=2).contains(&(i + 1..).take_while(|j| digit_at(*j)).count());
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
            let next_group = !decimal
                && is_group_separator(c)
                && (1..=3).contains(&group)
                && (at + 1..at + 4).all(digit_at)
                && !digit_at(at + 4);
            if c.is_ascii_digit() {
                digits.push(c);
                group += 1;
            } else if (c == '.' && !decimal && digit_at(at + 1))
                || (c == ',' && !decimal && !next_group && group > 0 && decimal_comma_at(at))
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
            });
        }
    }
    found
}

/// The numbers `text` states, in order ([`written_numbers`]).
#[must_use]
pub fn operands(text: &str) -> Vec<f64> {
    written_numbers(text).into_iter().map(|n| n.value).collect()
}

/// Whether `quote`, which holds one number, occurs in `text` as that number
/// and cuts no number of `text` short: `5` is not in `250` or `UART-2`.
pub(super) fn quotes_number_of(text: &str, quote: &str, value: f64) -> bool {
    let numbers = written_numbers(text);
    text.match_indices(quote).any(|(at, _)| {
        let span = at..at + quote.len();
        let mut touching = numbers
            .iter()
            .filter(|n| n.bytes.start < span.end && span.start < n.bytes.end);
        matches!(
            (touching.next(), touching.next()),
            (Some(n), None)
                if span.start <= n.bytes.start
                    && n.bytes.end <= span.end
                    && (n.value - value).abs() <= 1e-9 * value.abs().max(1.0)
        )
    })
}
