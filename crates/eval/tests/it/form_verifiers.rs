// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the form verifiers grade by code what a persona fine-tune can erode
//! and trivia recall cannot show. The final-number verifier passes a worked
//! sum whose last stated number is the reference, at formal strength; the
//! line-count verifier passes an answer with exactly the non-empty lines the
//! reference counts. No answer fails; a reference that is not a number, or a
//! task without exactly one reference, is an abstention.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use atif::{AgentProfile, Trajectory};
use serde_json::json;
use splinter_core::annotation::{AnnotationBody, Outcome, Producer, Strength};
use splinter_core::clock::FixedClock;
use splinter_core::experience::{
    Digest, Environment, Experience, Privileged, PrivilegedKind, Provenance, Span, Task,
};
use splinter_eval::verifiers::form::{
    final_number_is, numbers, FinalNumberVerifier, LineCountVerifier,
};
use splinter_eval::verifiers::{annotation, Verifier};

fn task_of(kind: &str, reference: Option<&str>) -> Task {
    let source = "the source text";
    let span = Span::new(Digest::of(source.as_bytes()), 0, source.len() as u64).unwrap();
    let privileged = reference
        .map(|r| Privileged {
            kind: PrivilegedKind::Reference,
            content: r.into(),
            span: Some(span.clone()),
        })
        .into_iter()
        .collect();
    Task::new(
        kind,
        vec![span],
        Environment {
            kind: "closed-book".into(),
            spec: json!({}),
            snapshot: None,
        },
        "Work it out.",
        privileged,
    )
    .unwrap()
}

fn experience(kind: &str, reference: Option<&str>, output: Option<&str>) -> Experience {
    let task = task_of(kind, reference);
    let profile = AgentProfile {
        name: "t".into(),
        version: "1".into(),
        model_name: None,
        tool_definitions: None,
        extra: None,
    };
    Experience::new(
        task,
        Trajectory::new("ATIF-v1.7", profile),
        output.map(str::to_string),
        Provenance::new("scripted", &FixedClock::new("2026-10-01T00:00:00.000Z")),
    )
    .unwrap()
}

fn producer() -> Producer {
    Producer {
        name: "test/form".into(),
        version: "1".into(),
    }
}

fn judged(verifier: &dyn Verifier, exp: &Experience) -> (Outcome, Strength) {
    let note = annotation(verifier, &exp.to_task(), exp).unwrap();
    match note.body {
        AnnotationBody::Verdict {
            outcome, strength, ..
        } => (outcome, strength),
        other => panic!("not a verdict: {other:?}"),
    }
}

#[test]
fn a_worked_sum_passes_by_its_last_number_at_formal_strength() {
    let verifier = FinalNumberVerifier::new(producer());
    let sum = "15 pencils at 12 cents is 180 cents; 500 minus 180 is 320.\nThe answer is 320";
    assert_eq!(
        judged(&verifier, &experience("arithmetic", Some("320"), Some(sum))),
        (Outcome::Pass, Strength::Formal)
    );
    assert_eq!(
        judged(
            &verifier,
            &experience(
                "arithmetic",
                Some("320"),
                Some("The answer is 320, not 180.")
            )
        )
        .0,
        Outcome::Fail,
        "the last number stated is the answer"
    );
    assert_eq!(
        judged(&verifier, &experience("arithmetic", Some("320"), None)).0,
        Outcome::Fail
    );
    assert_eq!(
        judged(
            &verifier,
            &experience("arithmetic", Some("three hundred"), Some("320"))
        )
        .0,
        Outcome::Abstain,
        "a reference that is not a number cannot be compared"
    );
    assert_eq!(
        judged(&verifier, &experience("arithmetic", None, Some("320"))).0,
        Outcome::Abstain
    );
}

#[test]
fn a_list_passes_with_exactly_the_lines_asked_for() {
    let verifier = LineCountVerifier::new(producer());
    assert_eq!(
        judged(
            &verifier,
            &experience("format", Some("3"), Some("apple\nbanana\n\ncherry\n"))
        ),
        (Outcome::Pass, Strength::Formal)
    );
    assert_eq!(
        judged(
            &verifier,
            &experience("format", Some("3"), Some("Sure:\napple\nbanana\ncherry"))
        )
        .0,
        Outcome::Fail
    );
    assert_eq!(
        judged(&verifier, &experience("format", Some("3"), None)).0,
        Outcome::Fail
    );
    assert_eq!(
        judged(
            &verifier,
            &experience("format", Some("three"), Some("a\nb\nc"))
        )
        .0,
        Outcome::Abstain
    );
}

/// A task whose reference the verifier cannot compare an answer with is
/// abstained on whatever is answered, so it is known from the task alone.
#[test]
fn a_verifier_says_from_the_task_alone_whether_its_reference_can_be_graded() {
    let number = FinalNumberVerifier::new(producer());
    let lines = LineCountVerifier::new(producer());
    let task = |kind, reference| task_of(kind, Some(reference));
    for gradable in ["320", "-4", "1250.5"] {
        assert_eq!(
            number.grades_reference(&task("arithmetic", gradable)),
            Ok(())
        );
    }
    for ungradable in ["11 galleries", "Hobar Orlund", "10:45", "NaN", "inf"] {
        let why = number
            .grades_reference(&task("arithmetic", ungradable))
            .unwrap_err();
        assert!(why.contains("not a number"), "{why}");
    }
    assert_eq!(lines.grades_reference(&task("format", "3")), Ok(()));
    let why = lines
        .grades_reference(&task("format", "three"))
        .unwrap_err();
    assert!(why.contains("not a line count"), "{why}");
    assert!(
        number
            .grades_reference(&task_of("arithmetic", None))
            .is_err(),
        "no reference to grade by"
    );
}

/// One reader gives the numbers of a source, of a reference and of an answer:
/// a dot is a decimal point, a comma before exactly three digits groups
/// thousands (not after a bare 0), a comma before one or two is a decimal
/// unless it is inside a list of integers, and only a thin, narrow no-break or
/// no-break space groups.
#[test]
fn numbers_are_read_as_a_table_writes_them() {
    assert_eq!(numbers("0,125 W"), [0.125]);
    assert_eq!(numbers("a fee of 3,5 EUR"), [3.5]);
    assert_eq!(numbers("between 1,5 and 2,5 V"), [1.5, 2.5]);
    assert_eq!(numbers("a reference 2,040"), [2040.0]);
    assert_eq!(numbers("1,200,300 baud"), [1_200_300.0]);
    // A list of integers: three or more that ascend, a pair after a noun that
    // numbers things, two pairs that ascend.
    assert_eq!(numbers("pins 1,2"), [1.0, 2.0]);
    assert_eq!(numbers("Pins 1,2 and 10,11"), [1.0, 2.0, 10.0, 11.0]);
    assert_eq!(numbers("channels 40,50,60"), [40.0, 50.0, 60.0]);
    // A dot is always a decimal point.
    assert_eq!(numbers("1.500 mA"), [1.5]);
    assert_eq!(
        numbers("1\u{202f}000\u{202f}000 baud, 12\u{a0}000.5 g, 1\u{2009}200 mA"),
        [1e6, 12000.5, 1200.0]
    );
    assert_eq!(numbers("12 100 mA"), [12.0, 100.0]);
    assert_eq!(numbers("UART-2 on I2C draws -5 V"), [-5.0]);
}

/// A reference that writes its decimals with a comma is gradable, and an
/// answer that does is read the same way: the admission of "3,0" and the
/// grading of "3,5" agree with the reader of the sources.
#[test]
fn a_decimal_comma_is_read_in_a_reference_and_in_an_answer() {
    let verifier = FinalNumberVerifier::new(producer());
    assert_eq!(
        verifier.grades_reference(&task_of("arithmetic", Some("3,0"))),
        Ok(())
    );
    assert_eq!(final_number_is("So it is 3,5 A.", "3.5"), Some(true));
    assert_eq!(final_number_is("The answer is 3.0", "3,0"), Some(true));
    assert_eq!(final_number_is("The answer is 3,5", "3,0"), Some(false));
    assert_eq!(final_number_is("That is 2,040 mA", "2040"), Some(true));
    assert_eq!(final_number_is("That is 2040 mA", "2,040"), Some(true));
    assert_eq!(
        judged(
            &verifier,
            &experience("arithmetic", Some("3,0"), Some("The answer is 3,5"))
        )
        .0,
        Outcome::Fail
    );
    assert_eq!(
        judged(
            &verifier,
            &experience("arithmetic", Some("3,5"), Some("The answer is 3.5"))
        )
        .0,
        Outcome::Pass
    );
}
