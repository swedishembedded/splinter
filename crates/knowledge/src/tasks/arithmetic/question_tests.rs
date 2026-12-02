// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: what a question asks is read from its asking clause alone, and a
//! unit it asks the answer in is held to.

use super::*;

fn sections() -> Vec<String> {
    vec!["It draws 40 mA when idle and 900 mA at full load.".to_string()]
}

fn asked(working: &str, reference: &str, question: &str) -> Result<(), String> {
    check(Some(working), reference, &sections(), question)
}

const SUM: &str = "'40 mA' + '900 mA'";

#[test]
fn the_asking_clause_is_the_last_sentence_ending_in_a_question_mark() {
    let two = "What is the product of the idle and full-load draw? What is the sum of the idle \
               and full-load draw?";
    assert!(asked(SUM, "940", two).is_ok());
    let found = asked("'40 mA' * '900 mA'", "36000", two);
    assert!(found.as_ref().is_err_and(|why| why.contains("sum")));
}

#[test]
fn a_question_that_asks_nothing_is_refused() {
    for question in [
        "Give the sum of the idle and full-load draw.",
        "Calculate the sum of the idle and full-load draw. Give the answer in mA.",
        "The sum of the idle and full-load draw. Work it out, then end your reply with 'The \
         answer is' and the number.",
    ] {
        let found = asked(SUM, "940", question);
        assert!(
            found
                .as_ref()
                .is_err_and(|why| why.contains("asks nothing")),
            "{question}"
        );
    }
}

#[test]
fn an_instruction_on_how_to_answer_is_never_the_clause_even_when_it_ends_in_a_question_mark() {
    for instruction in [
        "Give the answer in mA?",
        "Express the answer in mA?",
        "Provide the result in mA?",
        "State the answer in mA?",
        "Work it out, then end your reply with 'The answer is' and the number?",
    ] {
        let question = format!("What is the sum of the idle and full-load draw? {instruction}");
        let found = asked(SUM, "940", &question);
        assert!(found.is_ok(), "{question}: {found:?}");
    }
}

#[test]
fn a_dot_after_an_abbreviation_or_inside_a_number_does_not_end_the_sentence() {
    for question in [
        "What is the sum of the idle draw, typ. 40 mA, and the peak draw, max. 900 mA?",
        "What is the sum of two draws, e.g. the idle and the peak draw?",
        "What is the sum of the idle draw, i.e. 40 mA, and the 0.9 A peak draw's 900 mA?",
    ] {
        let found = asked(SUM, "940", question);
        assert!(found.is_ok(), "{question}: {found:?}");
    }
}

#[test]
fn a_percentage_is_asked_as_a_percent_of_another_or_as_a_change_between_two() {
    let of = "What is the idle draw as a percent of the full-load draw?";
    assert!(asked("'40 mA' / '900 mA' * 100", "4.4", of).is_ok());
    let change = "What is the percent change from the idle draw to the full-load draw?";
    let working = "('900 mA' - '40 mA') / '40 mA' * 100";
    assert!(asked(working, "2150", change).is_ok());
    for question in [
        "By what percent does the full-load draw exceed the idle draw?",
        "What percent of the full-load draw is the idle draw?",
    ] {
        let found = asked(working, "2150", question);
        assert!(
            found
                .as_ref()
                .is_err_and(|why| why.contains("percent change from")),
            "{question}"
        );
    }
}

#[test]
fn a_unit_the_clause_asks_the_answer_in_is_the_unit_of_the_result() {
    assert!(asked(
        SUM,
        "940",
        "What is the sum of the idle and full-load draw, in mA?"
    )
    .is_ok());
    for question in [
        "What is the sum of the idle and full-load draw, in A?",
        "What is the sum of the idle and full-load draw as A?",
        "How many A do the idle and full-load draw make together?",
        "What is the sum of the idle and full-load draw? Give the answer in A.",
    ] {
        let found = asked(SUM, "940", question);
        assert!(
            found.as_ref().is_err_and(|why| why.contains("\"A\"")),
            "{question}"
        );
    }
    // Words after "in" that are no unit ask for none.
    for question in [
        "What is the sum of the idle and full-load draw in total?",
        "What is the sum of the idle and full-load draw, in whole numbers?",
        "What is the sum of the idle and full-load draw in the sections?",
    ] {
        let found = asked(SUM, "940", question);
        assert!(found.is_ok(), "{question}: {found:?}");
    }
}

#[test]
fn a_reference_written_with_an_exponent_or_a_scale_word_is_refused() {
    let ratio = "What is the ratio of the idle draw to the full-load draw?";
    let working = "'40 mA' / '900 mA'";
    assert!(asked(working, "0.0444", ratio).is_ok());
    // The decimals of `1.0e-6` are one, which would admit 0.0444 within 0.05.
    for reference in ["1.0e-6", "1e-6", "0.0444e0", "0.0000444 million"] {
        let found = asked(working, reference, ratio);
        assert!(
            found
                .as_ref()
                .is_err_and(|why| why.contains("exponent or a scale word")),
            "{reference}: {found:?}"
        );
    }
}

#[test]
fn a_single_letter_after_a_number_is_a_unit_and_its_dot_ends_the_sentence() {
    let diff = "'900 mA' - '40 mA'";
    // The scene's "total" is not the clause's operation.
    let question = "The supply allows a total budget of 2 A. What is the difference between the \
                    full-load and the idle draw?";
    assert!(asked(diff, "860", question).is_ok(), "{question}");
    // A single letter that follows no number is an initial or a label.
    let question = "Dr. J. Smith measured a total of both draws. What is the difference between \
                    the full-load and the idle draw?";
    assert!(asked(diff, "860", question).is_ok(), "{question}");
    let question = "What is the total of the idle draw and the full-load draw on pin A. Or the \
                    difference?";
    assert!(
        asked(SUM, "940", question).is_ok(),
        "an initial does not end the sentence"
    );
}

#[test]
fn a_word_after_in_that_is_no_unit_the_text_writes_asks_for_none() {
    for question in [
        "What is the sum of the idle and full-load draw in spring and summer?",
        "What is the difference in current between the full-load and the idle draw?",
        "How much current is drawn in idle and at full load, as a sum?",
    ] {
        let working = if question.contains("difference") {
            "'900 mA' - '40 mA'"
        } else {
            SUM
        };
        let reference = if question.contains("difference") {
            "860"
        } else {
            "940"
        };
        let found = asked(working, reference, question);
        assert!(found.is_ok(), "{question}: {found:?}");
    }
}

#[test]
fn a_unit_the_text_writes_beside_a_number_is_asked_wherever_the_question_names_it() {
    let sections = vec!["Idle takes 2 A. The full load takes 5 A. A cell holds 3 Ah.".to_string()];
    let sum = "'2 A' + '5 A'";
    let ask = |question: &str| check(Some(sum), "7", &sections, question);
    assert!(ask("What is the sum of the idle and full-load draw, in A?").is_ok());
    // Ah is written beside a number in the text, mA is a standard symbol.
    for question in [
        "What is the sum of the idle and full-load draw, in Ah?",
        "What is the sum of the idle and full-load draw, in mA?",
    ] {
        let found = ask(question);
        assert!(
            found
                .as_ref()
                .is_err_and(|why| why.contains("names the unit")),
            "{question}: {found:?}"
        );
    }
}

#[test]
fn a_unit_alone_in_brackets_at_the_end_of_the_question_is_the_unit_asked() {
    for question in [
        "What is the sum of the idle and full-load draw (A)?",
        "What is the sum of the idle and full-load draw [A]?",
    ] {
        let found = asked(SUM, "940", question);
        assert!(
            found.as_ref().is_err_and(|why| why.contains("\"A\"")),
            "{question}: {found:?}"
        );
    }
    let question = "What is the sum of the idle and full-load draw (mA)?";
    assert!(asked(SUM, "940", question).is_ok());
    // A bracketed word that is no unit asks for none.
    let question = "What is the sum of the idle and full-load draw (in total)?";
    assert!(asked(SUM, "940", question).is_ok());
}

#[test]
fn a_unit_asked_by_its_name_is_the_symbol_the_result_is_in() {
    let on = |text: &str, working: &str, reference: &str, question: &str| {
        check(Some(working), reference, &[text.to_string()], question)
    };
    let names_unit = |found: &Result<(), String>| {
        found
            .as_ref()
            .is_err_and(|why| why.contains("names the unit"))
    };
    let amps = "Idle takes 1.5 A and sleep takes 0.5 A.";
    let found = on(
        amps,
        "'1.5 A' + '0.5 A'",
        "2.0",
        "What is the sum of the idle and sleep draw in milliamps?",
    );
    assert!(names_unit(&found), "{found:?}");
    let milli = "Idle takes 40 mA and full load takes 900 mA.";
    let found = on(
        milli,
        "'40 mA' + '900 mA'",
        "940",
        "What is the sum of the idle and full-load draw in amps?",
    );
    assert!(names_unit(&found), "{found:?}");
    let volts = "The low rail is 40 mV and the high rail is 2 mV.";
    let found = on(
        volts,
        "'40 mV' + '2 mV'",
        "42",
        "How many volts do the low and the high rail make together?",
    );
    assert!(names_unit(&found), "{found:?}");
    // The name of the unit the result is in asks for nothing else.
    assert!(on(
        milli,
        "'40 mA' + '900 mA'",
        "940",
        "What is the sum of the idle and full-load draw in milliamps?"
    )
    .is_ok());
    assert!(on(
        volts,
        "'40 mV' + '2 mV'",
        "42",
        "How many millivolts do the low and the high rail make together?"
    )
    .is_ok());
}
