// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

use super::*;

const SHEET: &str = "It draws 40 mA when idle, 900 mA at full load, 250 mA asleep on UART-2.";

fn sheet() -> Vec<String> {
    vec![SHEET.to_string()]
}

fn checked(working: &str, reference: &str, question: &str) -> Result<(), String> {
    check(Some(working), reference, &sheet(), question)
}

#[test]
fn a_range_keeps_both_ends_and_a_number_is_read_as_written() {
    assert_eq!(operands("a 5V-12V supply"), [5.0, 12.0]);
    assert_eq!(operands("from 2019-2024"), [2019.0, 2024.0]);
    assert_eq!(operands("a clock of 1e6 Hz and 2.5E-3 s"), [1e6, 2.5e-3]);
    assert_eq!(
        operands("1\u{202f}000\u{202f}000 baud, 1\u{2009}200 mA, 12\u{a0}000.5 g, 1,200 V"),
        [1e6, 1200.0, 12000.5, 1200.0]
    );
    assert_eq!(operands("2 million units"), [2e6]);
}

#[test]
fn a_minus_is_a_sign_only_where_it_follows_neither_a_letter_nor_a_digit() {
    assert_eq!(operands("-5 V and 38 V"), [-5.0, 38.0]);
    assert_eq!(operands("UART-2 on I2C and RS-485"), Vec::<f64>::new());
    assert_eq!(operands("1.5 then 40 mA"), [1.5, 40.0]);
}

#[test]
fn a_quote_is_a_number_the_text_states_and_cuts_none_short() {
    assert!(quoted("40 mA", &sheet(), "").is_ok());
    assert!(quoted("40 mA", &[], "Does 40 mA suffice, as a product?").is_ok());
    assert!(quoted("50 mA", &sheet(), "").is_err());
    // Inside 250, and inside a name.
    assert!(quoted("25", &sheet(), "").is_err());
    assert!(quoted("2", &sheet(), "").is_err());
    assert!(quoted("40 mA and 900 mA", &sheet(), "").is_err());
}

#[test]
fn a_working_reads_with_the_usual_precedence_and_refuses_what_is_no_expression() {
    let sum = "What is the sum of the idle and full-load draw?";
    assert!(checked("'40 mA' + '900 mA'", "940", sum).is_ok());
    assert!(checked("\u{201c}40 mA\u{201d} + \u{2018}900 mA\u{2019}", "940", sum).is_ok());
    // * binds tighter than +, and parentheses override it.
    let total = "What is the sum of 2 idle draws and the asleep draw?";
    assert!(checked("2 * '40 mA' + '250 mA'", "330", total).is_ok());
    let twice = "What is the total of 2 pairs of an idle and an asleep draw?";
    assert!(checked("2 * ('40 mA' + '250 mA')", "580", twice).is_ok());
    // The product of the pair is not the sum the question names.
    assert!(checked("2 * ('40 mA' + '250 mA')", "580", total).is_err());
    for broken in [
        "'40 mA' +",
        "('40 mA' + '900 mA'",
        "'40 mA' '900 mA'",
        "40 + x",
    ] {
        assert!(checked(broken, "940", sum).is_err(), "{broken}");
    }
}

#[test]
fn a_working_that_only_looks_up_or_rescales_a_number_is_no_derivation() {
    let question = "What is the product of the idle draw and one thousand?";
    let found = checked("'40 mA' * 1000", "40000", question);
    assert!(found.is_err_and(|why| why.contains("fewer than two")));
    let found = checked("'40 mA'", "40", "What is the sum of it?");
    assert!(found.is_err_and(|why| why.contains("lookup")));
    let found = checked(
        "'40 mA' - '40 mA'",
        "0",
        "What is the difference of the two?",
    );
    assert!(found.is_err_and(|why| why.contains("trivial")));
}

#[test]
fn a_constant_the_question_does_not_allow_and_a_wrong_result_are_refused() {
    let question = "What is the sum of the idle and full-load draw?";
    let found = checked("'40 mA' + '900 mA' + 7", "947", question);
    assert!(found.is_err_and(|why| why.contains("constant")), "constant");
    let found = checked("'40 mA' + '900 mA'", "941", question);
    assert!(found.is_err_and(|why| why.contains("gives 940")), "result");
}

#[test]
fn a_reference_is_held_to_the_precision_it_states() {
    let question = "What is the ratio of the idle draw to the asleep draw?";
    let ratio = "'40 mA' / '250 mA'";
    assert!(checked(ratio, "0.16", question).is_ok());
    // 0.2 is 0.16 to the one decimal it states; 0.3 is not.
    assert!(checked(ratio, "0.2", question).is_ok());
    assert!(checked(ratio, "0.3", question).is_err());
}

#[test]
fn a_reference_that_states_no_decimals_is_held_to_the_unit() {
    let question = "What is the ratio of 4 mA to 10 mA?";
    let sections = vec!["A pin takes 4 mA and a rail 10 mA.".to_string()];
    let ratio = "'4 mA' / '10 mA'";
    assert!(check(Some(ratio), "0.4", &sections, question).is_ok());
    let found = check(Some(ratio), "0.", &sections, question);
    assert!(found.is_err_and(|why| why.contains("gives 0.4")));
}

const SUM_QUESTION: &str = "What is the sum of 40 mA, 900 mA and 2 more?";

fn terms(count: usize) -> String {
    format!("'40 mA' + '900 mA'{}", " + 2".repeat(count))
}

#[test]
fn a_working_of_more_than_sixteen_operations_is_refused() {
    // 940 plus 2 each: sixteen operations are the most a working holds.
    assert!(checked(&terms(15), "970", SUM_QUESTION).is_ok());
    let found = checked(&terms(16), "972", SUM_QUESTION);
    assert!(found.is_err_and(|why| why.contains("operations")));
}

#[test]
fn a_working_of_twenty_thousand_terms_is_refused_and_does_not_overflow_the_stack() {
    let found = checked(&terms(20_000), "40940", SUM_QUESTION);
    assert!(found.is_err_and(|why| why.contains("bytes")));
}

#[test]
fn a_result_that_is_not_finite_is_never_a_reference() {
    let sections = vec!["The limit is 1e308 V.".to_string()];
    let found = check(
        Some("'1e308 V' * '1e308 V' - '1e308 V' * '1e308 V'"),
        "0",
        &sections,
        "What is the difference of the two products?",
    );
    assert!(found.is_err_and(|why| why.contains("finite")));
}

#[test]
fn a_working_quoted_only_from_the_question_is_no_derivation_from_the_sections() {
    let question = "What is the sum of 40 mA and 900 mA?";
    let working = "'40 mA' + '900 mA'";
    let found = check(Some(working), "940", &[], question);
    assert!(found.is_err_and(|why| why.contains("cited sections")));
    // One quote from the sections is enough; the other may be the question's.
    let sections = vec!["It draws 40 mA when idle.".to_string()];
    assert!(check(Some(working), "940", &sections, question).is_ok());
}

#[test]
fn a_sum_or_difference_is_over_quotes_of_one_unit_scaled_to_the_first() {
    let sections = vec!["It draws 40 mA when idle and 2 A at full load on 3 V.".to_string()];
    let question = "What is the sum of the idle and full-load draw?";
    let sum = |working: &str, reference: &str| check(Some(working), reference, &sections, question);
    let found = sum("'40 mA' + '2 A'", "42");
    assert!(found.is_err_and(|why| why.contains("gives 2040")));
    assert!(sum("'40 mA' + '2 A'", "2040").is_ok());
    assert!(sum("'2 A' + '40 mA'", "2.04").is_ok());
    let found = sum("'40 mA' + '3 V'", "43");
    assert!(found.is_err_and(|why| why.contains("unit")));
    // A product or quotient relates different units.
    let product = "What is the product of the idle draw and the voltage?";
    assert!(check(Some("'40 mA' * '3 V'"), "120", &sections, product).is_ok());
}

#[test]
fn an_average_may_divide_by_the_number_of_quotes_it_sums() {
    let sections = vec!["It draws 40 mA when idle and 900 mA at full load.".to_string()];
    let working = "('40 mA' + '900 mA') / 2";
    let average = "What is the average of the idle and full-load draw?";
    assert!(check(Some(working), "470", &sections, average).is_ok());
    let found = check(
        Some("('40 mA' + '900 mA') / 3"),
        "313.3",
        &sections,
        average,
    );
    assert!(found.is_err_and(|why| why.contains("constant")));
    let ratio = "What is the ratio of the full-load draw to the idle draw?";
    let found = check(Some(working), "470", &sections, ratio);
    assert!(found.is_err_and(|why| why.contains("constant")));
}

#[test]
fn operation_words_outside_the_interrogative_clause_name_nothing() {
    let sections = vec!["It draws 40 mA when idle and 900 mA at full load.".to_string()];
    // "times" and "per" are the scene, the sum is asked for.
    let scene = "At all times the board draws 40 mA per load and 900 mA at the peak. \
                 What is the sum of the idle and peak draw?";
    assert!(check(Some("'40 mA' + '900 mA'"), "940", &sections, scene).is_ok());
    let found = check(Some("'40 mA' * '900 mA'"), "36000", &sections, scene);
    assert!(
        found.as_ref().is_err_and(|why| why.contains("sum")),
        "{found:?}"
    );
    // "more than" is a condition, the average is asked for.
    let condition = "Considering draws of more than 1 A, what is the average of the \
                     idle and full-load draw?";
    let found = check(Some("'900 mA' - '40 mA'"), "860", &sections, condition);
    assert!(
        found.as_ref().is_err_and(|why| why.contains("average")),
        "{found:?}"
    );
    assert!(check(
        Some("('40 mA' + '900 mA') / 2"),
        "470",
        &sections,
        condition
    )
    .is_ok());
}

#[test]
fn of_several_operation_words_the_one_nearest_the_head_gives_the_last_operation() {
    let sections = vec!["It draws 40 mA when idle and 900 mA at full load.".to_string()];
    let question = "What is the sum of the idle and full-load draw, per hour?";
    assert!(check(Some("'40 mA' + '900 mA'"), "940", &sections, question).is_ok());
    let found = check(Some("'40 mA' / '900 mA'"), "0.04", &sections, question);
    assert!(
        found.as_ref().is_err_and(|why| why.contains("sum")),
        "{found:?}"
    );
}

#[test]
fn numbers_are_read_as_a_table_writes_them() {
    // A decimal comma has one or two digits after it; three make thousands.
    assert_eq!(operands("1,5 EUR"), [1.5]);
    assert_eq!(operands("12,25 EUR and 1,200 EUR"), [12.25, 1200.0]);
    let sections = vec!["The fee is 1,5 EUR and the deposit 8 EUR.".to_string()];
    let question = "What is the sum of the fee and the deposit?";
    assert!(check(Some("'1,5 EUR' + '8 EUR'"), "9.5", &sections, question).is_ok());
    assert!(check(Some("'5 EUR' + '8 EUR'"), "13", &sections, question).is_err());
    // Columns separated by a plain space are two numbers; only a thin or
    // narrow no-break space groups thousands.
    assert_eq!(operands("12 100 mA"), [12.0, 100.0]);
    assert_eq!(operands("1 200 V"), [1.0, 200.0]);
    assert_eq!(
        operands("1\u{202f}000\u{202f}000 baud, 12\u{2009}100 mA"),
        [1e6, 12100.0]
    );
}
