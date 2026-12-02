// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a number whose unit is not written beside it has no known unit
//! where the text gives it one elsewhere (a table's column, a header, a
//! parenthesised unit), and a unit is never guessed.

use super::*;

const TABLE: &str = "| Parameter | Typ | Max | Unit |\n\
    | Sleep current | 2 | 5 | \u{b5}A |\n\
    | Active current | 40 | 55 | mA |";

const TYPICAL_TABLE: &str = "| Sleep current | 2 typ | 5 max | \u{b5}A |\n\
    | Active current | 40 typ | 55 max | mA |";

const HEADERS: &str = "Sleep current (\u{b5}A): 2. Active current (mA): 40.";

fn on(source: &str, working: &str, reference: &str, question: &str) -> Result<(), String> {
    check(Some(working), reference, &[source.to_string()], question)
}

#[test]
fn a_number_in_a_table_row_without_its_unit_beside_it_has_no_known_unit() {
    let sum = "What is the sum of the sleep current and the active current?";
    let times = "How many times larger is the active current than the sleep current?";
    for source in [TABLE, TYPICAL_TABLE, HEADERS] {
        let (two, forty) = if source == TYPICAL_TABLE {
            ("'2 typ'", "'40 typ'")
        } else {
            ("'2'", "'40'")
        };
        let found = on(source, &format!("{two} + {forty}"), "42", sum);
        assert!(
            found
                .as_ref()
                .is_err_and(|why| why.contains("no known unit")),
            "{source}: {found:?}"
        );
        let found = on(source, &format!("{forty} - {two}"), "38", sum);
        assert!(found.is_err(), "{source}: {found:?}");
        let found = on(source, &format!("{forty} / {two}"), "20", times);
        assert!(
            found.as_ref().is_err_and(|why| why.contains("pure number")),
            "{source}: {found:?}"
        );
        let ratio = "What is the ratio of the active current to the sleep current?";
        assert!(on(source, &format!("{forty} / {two}"), "20", ratio).is_err());
    }
}

#[test]
fn a_unit_beside_the_number_is_still_read_in_a_table() {
    let source =
        "| Sleep current | 2 \u{b5}A | 5 \u{b5}A |\n| Wake current | 40 \u{b5}A | 55 \u{b5}A |";
    let sum = "What is the sum of the sleep current and the wake current?";
    assert!(on(source, "'2 \u{b5}A' + '40 \u{b5}A'", "42", sum).is_ok());
}

#[test]
fn a_bare_number_in_plain_prose_with_no_unit_in_its_sentence_is_a_count() {
    let source = "The first bin holds 4. The second bin holds 6.";
    let sum = "What is the sum of the first bin and the second bin?";
    assert!(on(source, "'4' + '6'", "10", sum).is_ok());
    // A unit in the sentence of the number is the number's unit, unwritten.
    let found = on(
        "The first bin holds 4 and weighs 6 kg.",
        "'4' + '6 kg'",
        "10",
        sum,
    );
    assert!(found.is_err(), "{found:?}");
}

#[test]
fn a_result_of_no_unit_is_not_an_answer_in_an_asked_unit() {
    let source = "The first bin holds 4. The second bin holds 6. The rail draws 5 mA.";
    let found = on(
        source,
        "'4' + '6'",
        "10",
        "What is the sum of the first bin and the second bin, in mA?",
    );
    assert!(
        found.as_ref().is_err_and(|why| why.contains("\"mA\"")),
        "{found:?}"
    );
}

#[test]
fn a_dash_before_a_number_that_is_no_sign_makes_it_no_quote() {
    let question = "What is the sum of the lower and the upper supply?";
    for source in [
        "Supply 5-12 V.",
        "Supply 5\u{2013}12 V.",
        "Supply 5 V\u{2014}12 V.",
        "Supply 5 V \u{2010}12 V.",
    ] {
        let found = on(source, "'5 V' + '12 V'", "17", question);
        assert!(found.is_err(), "{source}: {found:?}");
    }
    // A sign that the reader takes is part of the number.
    let source = "Range \u{2013}40 \u{b0}C to 85 \u{b0}C.";
    let sum = "What is the sum of the lower and the upper limit?";
    assert!(on(source, "'\u{2013}40 \u{b0}C' + '85 \u{b0}C'", "45", sum).is_ok());
}

#[test]
fn a_unit_with_a_trailing_slash_is_the_unit_before_the_slash() {
    let source = "It draws 40 mA/ and 60 mA.";
    let sum = "What is the sum of the two draws?";
    assert!(on(source, "'40 mA' + '60 mA'", "100", sum).is_ok());
}

#[test]
fn a_quote_that_cuts_a_unit_or_a_word_short_is_no_quote() {
    let sheet = vec!["It draws 40 mA at idle and mA 40 at load.".to_string()];
    assert!(quoted("40 m", &sheet, "").is_err());
    assert!(quoted("A 40", &sheet, "").is_err());
}

#[test]
fn a_quantity_over_a_quantity_of_another_unit_is_not_a_quantity_over_itself() {
    let source = "The rail is 5 V and the load draws 5 mA.";
    let found = on(
        source,
        "'5 V' / '5 mA'",
        "1",
        "What is the quotient of the rail voltage and the load draw?",
    );
    assert!(found.is_ok(), "{found:?}");
}

#[test]
fn a_long_section_of_numbers_is_checked_in_time_linear_in_its_size() {
    // 32 K of `2 ` quote sites in one unterminated sentence that holds a
    // united number: each site must be read in constant time.
    let source = format!("{}7 mA", "2 ".repeat(32 * 1024));
    let (sent, received) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let sum = "What is the sum of the first two numbers?";
        let _ = sent.send(on(&source, "'2' + '7 mA'", "9", sum));
    });
    let found = received
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("a 64 KB section is checked in linear time");
    assert!(found.is_err(), "{found:?}");
}

#[test]
fn a_bare_number_beside_another_number_with_a_unit_in_its_sentence_is_no_count() {
    let source = "Alpha holds 4, weighs 6 kg. Beta holds 8, weighs 9 kg.";
    let found = on(
        source,
        "'8' / '4'",
        "2",
        "What is the ratio of the two counts?",
    );
    assert!(
        found.as_ref().is_err_and(|why| why.contains("pure number")),
        "{found:?}"
    );
}

#[test]
fn a_bracket_in_the_sentence_of_a_number_hides_its_unit() {
    let source = "The sleep current (\u{b5}A) is 2, the standby current is 3.";
    let found = on(
        source,
        "'2' + '3'",
        "5",
        "What is the sum of the sleep current and the standby current?",
    );
    assert!(
        found
            .as_ref()
            .is_err_and(|why| why.contains("no known unit")),
        "{found:?}"
    );
}

#[test]
fn a_colon_before_a_number_in_its_sentence_hides_its_unit() {
    let source = "Sleep current in \u{b5}A: 2. Standby current in \u{b5}A: 3.";
    let found = on(
        source,
        "'2' + '3'",
        "5",
        "What is the sum of the sleep current and the standby current?",
    );
    assert!(
        found
            .as_ref()
            .is_err_and(|why| why.contains("no known unit")),
        "{found:?}"
    );
}
