// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a unit is the token beside the number where the source writes it,
//! nothing is converted, and a result has a unit only where a rule gives one.

use super::*;

const SOURCE: &str = "It draws 40 mA when idle and 2 A at full load on 3 V, and the bus draws \
    40 mA again. A cell holds 2000 mA\u{b7}h, a spare 1000 mA\u{b7}h. A robot moves at 3 m/s and \
    5 m/s over a field of 4 V/m. A plot is 4 m2 and a path 6 m. Fees are 5 EUR or 3 eur. A \
    rail has max 5 mW and a bus max 5 MW. A 1 k\u{3a9} resistor passes 5 mA.";

fn on(working: &str, reference: &str, question: &str) -> Result<(), String> {
    check(Some(working), reference, &[SOURCE.to_string()], question)
}

#[test]
fn a_sum_or_difference_needs_the_identical_unit_token_and_converts_nothing() {
    let sum = "What is the sum of the idle and the full-load draw?";
    for (working, reference) in [("'40 mA' + '2 A'", "2040"), ("'2 A' + '40 mA'", "2.04")] {
        let found = on(working, reference, sum);
        assert!(
            found.as_ref().is_err_and(|why| why.contains("same unit")),
            "{working}"
        );
    }
    let found = on(
        "'40 mA' + '3 V'",
        "43",
        "What is the sum of the idle draw and the supply?",
    );
    assert!(found.as_ref().is_err_and(|why| why.contains("same unit")));
    // Case is part of the token, and a prefix is no unit of its own.
    for working in ["'5 EUR' + '3 eur'", "'max 5 mW' + 'max 5 MW'"] {
        let found = on(working, "8", "What is the sum of the two figures?");
        assert!(
            found.as_ref().is_err_and(|why| why.contains("same unit")),
            "{working}"
        );
    }
}

#[test]
fn a_unit_token_is_kept_whole_with_its_digits_and_its_compound_marks() {
    let capacity = "What is the sum of the cell and the spare, in mA\u{b7}h?";
    assert!(on("'2000 mA\u{b7}h' + '1000 mA\u{b7}h'", "3000", capacity).is_ok());
    let found = on(
        "'2000 mA\u{b7}h' + '40 mA'",
        "2040",
        "What is the sum of the cell and the idle draw?",
    );
    assert!(found.as_ref().is_err_and(|why| why.contains("same unit")));
    let speed = "What is the sum of the two speeds, in m/s?";
    assert!(on("'3 m/s' + '5 m/s'", "8", speed).is_ok());
    // `m2` is not `m`, and `V/m` is not `V`.
    let found = on(
        "'4 m2' + '6 m'",
        "10",
        "What is the sum of the plot and the path?",
    );
    assert!(found.as_ref().is_err_and(|why| why.contains("same unit")));
    let found = on(
        "'4 V/m' + '3 V'",
        "7",
        "What is the sum of the field and the supply?",
    );
    assert!(found.as_ref().is_err_and(|why| why.contains("same unit")));
}

#[test]
fn a_quotes_unit_is_read_where_it_occurs_in_the_source_not_in_the_quote() {
    // `40` stands beside `mA` in the source, whatever the quote holds.
    let found = on(
        "'40' + '2 A'",
        "42",
        "What is the sum of the idle draw and the full-load draw?",
    );
    assert!(found.as_ref().is_err_and(|why| why.contains("same unit")));
    assert!(on(
        "'40' + '40 mA'",
        "80",
        "What is the sum of the two draws, in mA?"
    )
    .is_ok());
    // A number that stands beside two units is ambiguous.
    let found = check(
        Some("'40' + '2'"),
        "42",
        &["It takes 40 mA and 40 V, and 2 mA.".to_string()],
        "What is the sum of the two draws?",
    );
    assert!(
        found
            .as_ref()
            .is_err_and(|why| why.contains("different units")),
        "{found:?}"
    );
}

#[test]
fn a_bare_number_does_not_join_a_united_one_in_a_sum() {
    let found = on(
        "2 + '40 mA'",
        "42",
        "What is the sum of 2 and the idle draw?",
    );
    assert!(found.as_ref().is_err_and(|why| why.contains("same unit")));
}

#[test]
fn a_product_or_quotient_has_a_unit_only_where_a_rule_gives_one() {
    // A count times one united operand keeps its unit, and the unit asked is held to.
    let total = "How much current do 3 sensors of 40 mA and a 5 mA relay draw in total, in mA?";
    assert!(on("3 * '40 mA' + '5 mA'", "125", total).is_ok());
    let found = on(
        "3 * '40 mA' + '5 mA'",
        "125",
        &total.replace("in mA?", "in A?"),
    );
    assert!(
        found.as_ref().is_err_and(|why| why.contains("\"A\"")),
        "{found:?}"
    );
    // Two united operands have no known unit; where one is asked it is refused.
    let power = "What is the product of the idle draw and the supply";
    assert!(on("'40 mA' * '3 V'", "120", &format!("{power}?")).is_ok());
    let found = on("'40 mA' * '3 V'", "120", &format!("{power}, in mW?"));
    assert!(
        found
            .as_ref()
            .is_err_and(|why| why.contains("no known unit")),
        "{found:?}"
    );
    // A quotient of identical tokens is a pure number.
    let times = "How many times larger is the cell than the spare?";
    assert!(on("'2000 mA\u{b7}h' / '1000 mA\u{b7}h'", "2", times).is_ok());
    // A ratio of different units is no pure number, and nothing is scaled.
    let found = on(
        "'2 A' / '40 mA'",
        "50",
        "What is the ratio of the full-load draw to the idle draw?",
    );
    assert!(
        found.as_ref().is_err_and(|why| why.contains("pure number")),
        "{found:?}"
    );
}

#[test]
fn a_step_is_trivial_by_the_values_it_evaluates_not_by_the_units_beside_them() {
    // 1 kOhm times 5 mA is a product of two quantities, not a scaling by one.
    let product = "What is the product of the resistance and the current?";
    assert!(on("'1 k\u{3a9}' * '5 mA'", "5", product).is_ok());
    let found = on(
        "('40 mA' + '5 mA') * 1",
        "45",
        "What is the product of 1 and the idle draws?",
    );
    assert!(
        found.as_ref().is_err_and(|why| why.contains("trivial")),
        "{found:?}"
    );
    let found = on(
        "'40 mA' / '40 mA'",
        "1",
        "What is the ratio of the two draws?",
    );
    assert!(
        found.as_ref().is_err_and(|why| why.contains("trivial")),
        "{found:?}"
    );
}

#[test]
fn no_constant_is_a_unit_factor_unless_the_question_names_it() {
    let question = "What is the product of the idle draw and the full-load draw?";
    let found = on("'40 mA' * '2 A' * 1000", "80000", question);
    assert!(found.as_ref().is_err_and(|why| why.contains("constant")));
    let named = "What is the product of the idle draw, the full-load draw and 1000?";
    assert!(on("'40 mA' * '2 A' * 1000", "80000", named).is_ok());
}
