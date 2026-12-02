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
//! The operands are the numbers of the cited sections and of the question
//! ([`operands`]); a reference is *derived* when an expression over at most
//! three distinct operand occurrences (by position, not by value) gives it:
//! `+`, `-`, `*` and `/`, a percentage (`a%` of `b`, `a` as a percentage of
//! `b`), and a final unit conversion by one of [`SCALES`]. An expression
//! with a trivial step (`a - a`, `a / a`, a product with 1, a sum with 0) is
//! no derivation. A reference compares at the precision it states: `0.333`
//! is `1/3`. When the question names an operation ([`named_operations`]),
//! the expression must use one of them.

use std::collections::BTreeSet;

/// The most operand occurrences a search ranges over; the question's come
/// first, then the sections' in order. Three-operand expressions cost the
/// cube of it.
pub const MAX_OPERANDS: usize = 24;

/// Unit conversions a result may be scaled by, up or down: thousands and
/// millions (milli, kilo), minutes, hours and days.
const SCALES: [f64; 5] = [1e3, 1e6, 60.0, 3600.0, 24.0];

const ADD: u8 = 1;
const SUB: u8 = 2;
const MUL: u8 = 4;
const DIV: u8 = 8;
const PERCENT: u8 = 16;

/// The operations a question may name, by the words that name them.
const OPERATION_WORDS: [(u8, &str, &[&str]); 5] = [
    (
        ADD,
        "sum",
        &["sum", "total", "combined", "altogether", "together", "add"],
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
            "more than",
            "less than",
            "how many more",
            "how much more",
            "how much less",
        ],
    ),
    (
        MUL,
        "product",
        &["product", "times", "multiplied", "multiply"],
    ),
    (
        DIV,
        "quotient",
        &["per", "ratio", "average", "divided", "divide", "quotient"],
    ),
    (PERCENT, "percentage", &["percent", "percentage", "%"]),
];

/// How a number stands to the numbers a task states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Computation {
    /// The task states the number itself: answering is a lookup.
    Stated,
    /// An expression over the task's numbers gives it, by an operation the
    /// question names or by any when it names none.
    Derived,
    /// Expressions give it, but none by an operation the question names; the
    /// operations it names.
    WrongOperation(Vec<&'static str>),
    /// No expression gives it.
    Unrelated,
}

/// The numbers `text` states, in order: thousands separators (`1,200`) and
/// decimals read; a minus is a sign only where it does not follow a letter or
/// a digit (`-5 V`, not `UART-2` or `2019-2024`); a number glued to a
/// letter before it (`I2C`, `UART-2`) is a name, not a quantity.
#[must_use]
pub fn operands(text: &str) -> Vec<f64> {
    let chars: Vec<char> = text.chars().collect();
    let is_minus = |c: char| c == '-' || c == '\u{2212}';
    let mut found = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        if !chars[at].is_ascii_digit() {
            at += 1;
            continue;
        }
        let before = at.checked_sub(1).map(|i| chars[i]);
        let before_that = at.checked_sub(2).map(|i| chars[i]);
        let glued = before.is_some_and(char::is_alphabetic)
            || before.is_some_and(is_minus) && before_that.is_some_and(char::is_alphabetic);
        let negative =
            before.is_some_and(is_minus) && !before_that.is_some_and(char::is_alphanumeric);
        let mut digits = String::new();
        while at < chars.len() {
            let c = chars[at];
            let next_group = c == ','
                && chars
                    .get(at + 1..at + 4)
                    .is_some_and(|g| g.iter().all(char::is_ascii_digit))
                && !chars.get(at + 4).is_some_and(char::is_ascii_digit);
            let fraction = c == '.' && chars.get(at + 1).is_some_and(char::is_ascii_digit);
            if c.is_ascii_digit() || fraction {
                digits.push(c);
            } else if !next_group {
                break;
            }
            at += 1;
        }
        if !glued {
            if let Ok(value) = digits.parse::<f64>() {
                found.push(if negative { -value } else { value });
            }
        }
    }
    found
}

/// The operations the question names, as the bits of [`OPERATION_WORDS`].
fn named_operations(question: &str) -> u8 {
    let lowered = question.to_lowercase();
    let words: Vec<&str> = lowered
        .split(|c: char| !(c.is_alphanumeric() || c == '%'))
        .filter(|w| !w.is_empty())
        .collect();
    let padded = format!(" {} ", words.join(" "));
    OPERATION_WORDS
        .iter()
        .filter(|(_, _, names)| {
            names
                .iter()
                .any(|name| padded.contains(&format!(" {name} ")))
        })
        .fold(0, |bits, (bit, _, _)| bits | bit)
}

fn operation_names(bits: u8) -> Vec<&'static str> {
    OPERATION_WORDS
        .iter()
        .filter(|(bit, _, _)| bits & bit != 0)
        .map(|(_, name, _)| *name)
        .collect()
}

/// The decimals a reference states: how closely a result must equal it.
fn tolerance(reference: &str) -> f64 {
    match reference.trim().split_once('.') {
        Some((_, fraction)) => 0.5 * 10f64.powi(-(fraction.len() as i32)) + 1e-9,
        None => {
            1e-9 * reference
                .trim()
                .parse::<f64>()
                .map_or(1.0, f64::abs)
                .max(1.0)
        }
    }
}

/// `a op b`, unless the step is trivial: nothing added or subtracted, a
/// quantity taken from or divided by itself, a product or a quotient with
/// one.
fn apply(op: u8, a: f64, b: f64) -> Option<f64> {
    let same = (a - b).abs() < 1e-9;
    match op {
        ADD if a != 0.0 && b != 0.0 => Some(a + b),
        SUB if !same && b != 0.0 => Some(a - b),
        MUL if a != 1.0 && b != 1.0 && a != 0.0 && b != 0.0 => Some(a * b),
        DIV if !same && b != 1.0 && b != 0.0 => Some(a / b),
        _ => None,
    }
}

/// Calls `found` with the operations used for every expression over at most
/// three of `values` whose result (itself or scaled) is within `tolerance`
/// of `wanted`.
fn search(values: &[f64], wanted: f64, tolerance: f64, mut found: impl FnMut(u8)) {
    let mut check = |result: f64, used: u8| {
        let hit = |r: f64| (r - wanted).abs() <= tolerance;
        if hit(result) || SCALES.iter().any(|s| hit(result * s) || hit(result / s)) {
            found(used);
        }
    };
    let ops = [ADD, SUB, MUL, DIV];
    for (i, &a) in values.iter().enumerate() {
        for (j, &b) in values.iter().enumerate().filter(|(j, _)| *j != i) {
            if a != 0.0 && b != 0.0 && a != 100.0 && b != 100.0 {
                check(a * b / 100.0, PERCENT);
            }
            if b != 0.0 && a != 0.0 && (a - b).abs() >= 1e-9 {
                check(a / b * 100.0, PERCENT);
            }
            for first in ops {
                if let Some(pair) = apply(first, a, b) {
                    check(pair, first);
                }
                for (_, &c) in values
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i && *k != j)
                {
                    for second in ops {
                        // (a first b) second c, and a first (b second c).
                        let left = apply(first, a, b).and_then(|pair| apply(second, pair, c));
                        let right = apply(second, b, c).and_then(|pair| apply(first, a, pair));
                        for result in left.into_iter().chain(right) {
                            check(result, first | second);
                        }
                    }
                }
            }
        }
    }
}

/// How `reference` stands to the numbers of `evidence` and `question`;
/// `None` when the reference is not a number.
#[must_use]
pub fn computation(reference: &str, evidence: &str, question: &str) -> Option<Computation> {
    let wanted = reference
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())?;
    let tolerance = tolerance(reference);
    let values: Vec<f64> = operands(question)
        .into_iter()
        .chain(operands(evidence))
        .take(MAX_OPERANDS)
        .collect();
    if values.iter().any(|v| (v - wanted).abs() <= tolerance) {
        return Some(Computation::Stated);
    }
    let named = named_operations(question);
    let mut ways = BTreeSet::new();
    search(&values, wanted, tolerance, |used| {
        ways.insert(used);
    });
    Some(if ways.is_empty() {
        Computation::Unrelated
    } else if named == 0 || ways.iter().any(|used| used & named != 0) {
        Computation::Derived
    } else {
        Computation::WrongOperation(operation_names(named))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CURRENT: &str = "It draws 40 mA when idle, 900 mA at full load and 3 mA asleep.";

    fn of(reference: &str, evidence: &str, question: &str) -> Option<Computation> {
        computation(reference, evidence, question)
    }

    fn derived(reference: &str, evidence: &str, question: &str) {
        assert_eq!(
            of(reference, evidence, question),
            Some(Computation::Derived),
            "{reference} from {evidence:?} asked {question:?}"
        );
    }

    fn refused(reference: &str, evidence: &str, question: &str) {
        let found = of(reference, evidence, question);
        assert!(
            !matches!(found, Some(Computation::Derived)),
            "{reference} from {evidence:?} asked {question:?} was {found:?}"
        );
    }

    #[test]
    fn a_number_is_stated_derived_from_the_numbers_or_unrelated() {
        let q = "How much current?";
        assert_eq!(of("900", CURRENT, q), Some(Computation::Stated));
        derived("860", CURRENT, q);
        derived("943", CURRENT, q);
        derived("120", CURRENT, q);
        assert_eq!(of("1234", CURRENT, q), Some(Computation::Unrelated));
        assert_eq!(of("11 galleries", CURRENT, q), None);
    }

    #[test]
    fn equal_quantities_are_two_operands_and_combine_only_when_the_result_is_not_trivial() {
        let pumps = "Pump A delivers 40 l/min and pump B delivers 40 l/min.";
        derived(
            "80",
            pumps,
            "What do both pumps deliver in total, in l/min?",
        );
        refused(
            "1",
            pumps,
            "How many times what pump B delivers does pump A?",
        );
        refused("0", pumps, "By how many l/min do the pumps differ?");
    }

    #[test]
    fn the_results_a_student_can_be_asked_for_are_derived() {
        derived(
            "12.5",
            "The pack holds 200 cells; 25 of them failed.",
            "What percent failed?",
        );
        derived(
            "25",
            "The batch had 200 units and 50 failed.",
            "What percent of the batch failed?",
        );
        derived(
            "50",
            "The reserve is 200 Wh.",
            "What is 25 percent of the reserve, in Wh?",
        );
        derived(
            "2820",
            CURRENT,
            "What do 3 units draw together, each at idle and at full load?",
        );
        derived(
            "3.6",
            "The sensor draws 3 mA for 1,200 h.",
            "How many Ah does the sensor use?",
        );
        derived(
            "0.333",
            "The line carries 1 packet in 3 slots.",
            "What is the ratio of packets to slots?",
        );
        derived(
            "1500",
            "Boards cost 300 each. A kit has 2 boards and 3 cables.",
            "What do 5 kits of the boards cost, as a product?",
        );
        derived(
            "440",
            "A shelf holds 900 books; 460 are lent out.",
            "What is the difference between those it holds and those lent out?",
        );
        derived(
            "6",
            "A rack holds 12 trays.",
            "A cell holds 2 trays; what is the ratio of the rack's trays to them?",
        );
    }

    #[test]
    fn a_hyphen_after_a_letter_is_no_minus_and_an_identifier_is_no_quantity() {
        let text = "Founded in 2019 and revised in 2024; the console is on UART-2.";
        let q = "What number is the sum of the revision year and the port?";
        refused("2022", text, q);
        refused(
            "2026",
            "The console is on UART-2 and the board revision is 2024.",
            q,
        );
        derived(
            "33",
            "The supply reads -5 V and a spike of 38 V.",
            "What is the sum of the two?",
        );
        refused("2022", "RS-485 or I2C; revised in 2024.", q);
    }

    #[test]
    fn a_coincidence_across_unrelated_quantities_is_refused() {
        refused("1", "It draws 40 mA, then 40 mA.", "How many?");
    }

    #[test]
    fn the_operation_the_question_names_is_the_one_the_reference_uses() {
        let q = "What is the difference between full-load and idle draw?";
        derived("860", CURRENT, q);
        let wrong = of("940", CURRENT, q);
        assert!(
            matches!(wrong, Some(Computation::WrongOperation(_))),
            "{wrong:?}"
        );
        derived(
            "940",
            CURRENT,
            "What is the total of the idle and full-load draw?",
        );
        assert!(matches!(
            of(
                "860",
                CURRENT,
                "What is the total of the idle and full-load draw?"
            ),
            Some(Computation::WrongOperation(_))
        ));
    }

    #[test]
    fn the_search_is_bounded() {
        let many: String = (1..=500).map(|n| format!("{} ", n * 7 + 1)).collect();
        let started = std::time::Instant::now();
        let _ = of("123456789", &many, "total");
        assert!(started.elapsed().as_secs() < 5);
    }
}
