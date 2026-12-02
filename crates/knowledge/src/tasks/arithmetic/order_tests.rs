// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a percentage, a ratio and a comparison are not symmetric, so the
//! working takes the operands in the order the question names them, in the
//! tree the shape asks, or it is refused.

use super::*;

const SHEET: &str = "It draws 40 mA when idle and 900 mA at full load.";
const PROSE: &str = "The idle draw is 40 mA and the full-load draw is 900 mA.";
const ROWS: &str = "| Name | Draw |\n| Idle draw | 40 mA |\n| Full-load draw | 900 mA |";

fn on(source: &str, working: &str, reference: &str, question: &str) -> Result<(), String> {
    check(Some(working), reference, &[source.to_string()], question)
}

fn refused(found: &Result<(), String>, why: &str) -> bool {
    found.as_ref().is_err_and(|message| message.contains(why))
}

const IDLE_OF_FULL: &str = "What is the idle draw as a percent of the full-load draw?";
const FULL_OF_IDLE: &str = "What is the full-load draw as a percent of the idle draw?";

#[test]
fn x_as_a_percent_of_y_is_x_over_y_times_100_with_x_and_y_as_the_question_names_them() {
    for source in [SHEET, PROSE, ROWS] {
        assert!(on(source, "'40 mA' / '900 mA' * 100", "4.4", IDLE_OF_FULL).is_ok());
        assert!(on(source, "100 * ('40 mA' / '900 mA')", "4.4", IDLE_OF_FULL).is_ok());
        assert!(on(source, "'40 mA' * 100 / '900 mA'", "4.4", IDLE_OF_FULL).is_ok());
        assert!(on(source, "'900 mA' / '40 mA' * 100", "2250", FULL_OF_IDLE).is_ok());
        // The operands swapped: the answer to the other question.
        let found = on(source, "'900 mA' / '40 mA' * 100", "2250", IDLE_OF_FULL);
        assert!(
            refused(&found, "order the question names"),
            "{source}: {found:?}"
        );
        let found = on(source, "'40 mA' / '900 mA' * 100", "4.4", FULL_OF_IDLE);
        assert!(
            refused(&found, "order the question names"),
            "{source}: {found:?}"
        );
    }
}

#[test]
fn a_percentage_in_another_tree_than_x_over_y_times_100_is_refused() {
    // 360 is neither percent: the 100 scales nothing it should.
    for working in [
        "'40 mA' * '900 mA' / 100",
        "'40 mA' / '900 mA' + 100",
        "'40 mA' / 100",
    ] {
        let found = on(SHEET, working, "360", IDLE_OF_FULL);
        assert!(found.is_err(), "{working}: {found:?}");
    }
    let found = on(SHEET, "100 / '40 mA' * '900 mA'", "2250", IDLE_OF_FULL);
    assert!(refused(&found, "worked as `x / y * 100`"), "{found:?}");
}

#[test]
fn a_percent_change_from_a_to_b_is_b_minus_a_over_a_times_100() {
    let up = "What is the percent change from the idle draw to the full-load draw?";
    let down = "What is the percent change from the full-load draw to the idle draw?";
    for source in [SHEET, PROSE, ROWS] {
        let forward = "('900 mA' - '40 mA') / '40 mA' * 100";
        let backward = "('40 mA' - '900 mA') / '900 mA' * 100";
        assert!(on(source, forward, "2150", up).is_ok());
        assert!(on(source, backward, "-95.6", down).is_ok());
        // From and to swapped, and a base that is the new value.
        let found = on(source, backward, "-95.6", up);
        assert!(
            refused(&found, "order the question names"),
            "{source}: {found:?}"
        );
        let found = on(source, forward, "2150", down);
        assert!(found.is_err(), "{source}: {found:?}");
        let found = on(source, "('900 mA' - '40 mA') / '900 mA' * 100", "95.6", up);
        assert!(
            refused(&found, "worked as `(b - a) / a * 100`"),
            "{source}: {found:?}"
        );
    }
}

#[test]
fn how_many_more_is_the_larger_minus_the_smaller_and_a_positive_number() {
    let more = "How many mA more is the full-load draw than the idle draw?";
    let less = "How many mA less is the idle draw than the full-load draw?";
    for source in [SHEET, PROSE, ROWS] {
        assert!(on(source, "'900 mA' - '40 mA'", "860", more).is_ok());
        assert!(on(source, "'900 mA' - '40 mA'", "860", less).is_ok());
        for question in [more, less] {
            let found = on(source, "'40 mA' - '900 mA'", "-860", question);
            assert!(
                refused(&found, "order the question names"),
                "{source}: {found:?}"
            );
        }
    }
    // Both draws are positive and the order is wrong: the smaller is the
    // minuend of "more", whatever its sign.
    let source = "A pump draws 5 mA when idle and 3 mA at rest.";
    let question = "How many mA more is the idle draw than the rest draw?";
    assert!(on(source, "'5 mA' - '3 mA'", "2", question).is_ok());
    let found = on(source, "'3 mA' - '5 mA'", "-2", question);
    assert!(found.is_err(), "{found:?}");
    // With no "than", only the sign is held.
    let found = on(
        SHEET,
        "'40 mA' - '900 mA'",
        "-860",
        "How many mA more does it draw at full load?",
    );
    assert!(refused(&found, "positive"), "{found:?}");
}

#[test]
fn how_many_times_larger_is_b_over_a_and_a_ratio_of_a_to_b_is_a_over_b() {
    let times = "How many times larger is the full-load draw than the idle draw?";
    let smaller = "How many times smaller is the idle draw than the full-load draw?";
    let ratio = "What is the ratio of the idle draw to the full-load draw?";
    for source in [SHEET, PROSE, ROWS] {
        assert!(on(source, "'900 mA' / '40 mA'", "22.5", times).is_ok());
        assert!(on(source, "'900 mA' / '40 mA'", "22.5", smaller).is_ok());
        assert!(on(source, "'40 mA' / '900 mA'", "0.044", ratio).is_ok());
        let found = on(source, "'40 mA' / '900 mA'", "0.044", times);
        assert!(
            refused(&found, "order the question names"),
            "{source}: {found:?}"
        );
        let found = on(source, "'900 mA' / '40 mA'", "22.5", ratio);
        assert!(
            refused(&found, "order the question names"),
            "{source}: {found:?}"
        );
    }
}

#[test]
fn operands_named_by_numbers_or_by_no_telling_words_are_read_or_refused() {
    let source = "A pin takes 4 mA and a rail 10 mA.";
    assert!(on(
        source,
        "'4 mA' / '10 mA'",
        "0.4",
        "What is the ratio of 4 mA to 10 mA?"
    )
    .is_ok());
    let found = on(
        source,
        "'10 mA' / '4 mA'",
        "2.5",
        "What is the ratio of 4 mA to 10 mA?",
    );
    assert!(found.is_err(), "{found:?}");
    // Phrases that differ in no word cannot be told apart.
    let found = on(
        SHEET,
        "'40 mA' / '900 mA'",
        "0.044",
        "What is the ratio of the draw to the draw?",
    );
    assert!(refused(&found, "tell them apart"), "{found:?}");
    // A phrase the source does not describe a number by orders nothing.
    let found = on(
        SHEET,
        "'40 mA' / '900 mA' * 100",
        "4.4",
        "What is the idle draw as a percent of the peak draw?",
    );
    assert!(found.is_err(), "{found:?}");
    // A ratio that names no order has none to hold.
    assert!(on(
        SHEET,
        "'900 mA' / '40 mA'",
        "22.5",
        "What is the ratio of the two draws?"
    )
    .is_ok());
}

#[test]
fn what_an_operand_is_of_does_not_tell_it_from_the_other() {
    let source = "The Frobnicator draws 40 mA when idle and 900 mA at full load.";
    let times =
        "How many times larger is the full-load draw of the Frobnicator than its idle draw?";
    assert!(on(source, "'900 mA' / '40 mA'", "22.5", times).is_ok());
    let found = on(source, "'40 mA' / '900 mA'", "0.044", times);
    assert!(refused(&found, "order the question names"), "{found:?}");
    let change =
        "What is the percent change from the idle draw of the Frobnicator to its full-load draw?";
    assert!(on(
        source,
        "('900 mA' - '40 mA') / '40 mA' * 100",
        "2150",
        change
    )
    .is_ok());
}

#[test]
fn a_percent_decrease_from_a_to_b_is_a_minus_b_over_a_times_100_and_positive() {
    let down = "What is the percent decrease from the full-load draw to the idle draw?";
    let up = "What is the percent increase from the idle draw to the full-load draw?";
    for source in [SHEET, PROSE, ROWS] {
        assert!(on(
            source,
            "('900 mA' - '40 mA') / '900 mA' * 100",
            "95.6",
            down
        )
        .is_ok());
        let found = on(
            source,
            "('40 mA' - '900 mA') / '900 mA' * 100",
            "-95.6",
            down,
        );
        assert!(
            refused(&found, "worked as `(a - b) / a * 100`"),
            "{source}: {found:?}"
        );
        // An increase is `(b - a) / a * 100`, a change keeps that form.
        let forward = "('900 mA' - '40 mA') / '40 mA' * 100";
        assert!(on(source, forward, "2150", up).is_ok());
        let found = on(source, "('40 mA' - '900 mA') / '900 mA' * 100", "-95.6", up);
        assert!(found.is_err(), "{source}: {found:?}");
    }
}

#[test]
fn a_number_the_source_describes_by_the_other_operands_words_too_is_refused() {
    let source = "The idle peak draw is 40 mA and the peak draw is 900 mA.";
    let question = "What is the idle draw as a percent of the peak draw?";
    let found = on(source, "'40 mA' / '900 mA' * 100", "4.4", question);
    assert!(refused(&found, "order the question names"), "{found:?}");
}

#[test]
fn numbers_only_the_question_states_are_ordered_by_the_phrases_that_state_them() {
    let source = "The alpha rail draws 4 mA.".to_string();
    let question = "A beta rail draws 10 mA. What is the ratio of the alpha draw to the beta \
                    draw?";
    let found = check(Some("'4 mA' / '10 mA'"), "0.4", &[source], question);
    assert!(refused(&found, "order the question names"), "{found:?}");
}
