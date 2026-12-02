// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the reference of a task whose answer is graded by a number or a line
//! count is held to what its kind's code verifier can grade, and a number to
//! be worked out is the result of quantities the sections state.

#![allow(clippy::unwrap_used)]

use crate::common;
use crate::model_tasks::{kind, MANUAL};

use common::{about, entry, generator, reply, stored, Scratch, Scripted};
use serde_json::{json, Value};
use splinter_core::experience::PrivilegedKind;
use splinter_eval::verifiers::form::final_number_is;
use splinter_knowledge::tasks::Rejection;

/// A kind graded by a code verifier admits only a reference that verifier can
/// grade: one it abstains on would abstain identically for every answer, and
/// leave the task unpaired in an exam. The refusal carries advice, which the
/// next request's brief repeats.
#[tokio::test]
async fn a_reference_its_kinds_code_verifier_cannot_grade_is_refused_with_advice() {
    let scratch = Scratch::new("model-tasks-gradable");
    let (store, _, source) = stored(&scratch, MANUAL);
    let model = Scripted::new(vec![reply(vec![
        about(
            entry(
                "How many mA does the Frobnicator draw at full load? Work it out, then end your reply with 'The answer is' and the number.",
                "900 mA",
                2,
                Some("900 mA at full load"),
            ),
            "Frobnicator",
        ),
        {
            let mut task = about(
                entry(
                    "By how many mA does the full-load draw of the Frobnicator exceed its idle draw? Work it out, then end your reply with 'The answer is' and the number.",
                    "860",
                    2,
                    Some("draws 40 mA when idle and 900 mA at full load"),
                ),
                "Frobnicator",
            );
            task["working"] = json!("'900 mA' - '40 mA'");
            task
        },
    ])]);
    let report = generator(model, store.clone(), vec![])
        .generate(&source, &[&kind("arithmetic")])
        .await
        .unwrap();
    assert_eq!(report.admitted.len(), 1, "{report:#?}");
    assert_eq!(report.count(Rejection::Ungradable), 1, "{report:#?}");
    let refused = report
        .rejections
        .iter()
        .find(|r| r.reason == Rejection::Ungradable)
        .unwrap();
    assert!(refused.detail.contains("not a number"), "{refused:?}");
    assert!(Rejection::Ungradable.advice().is_some());

    let model = Scripted::new(vec![reply(vec![about(
        entry(
            "List the 3 states the Frobnicator draws power in, one per line and no other text.",
            "three",
            2,
            Some("40 mA when idle"),
        ),
        "Frobnicator",
    )])]);
    let report = generator(model, store.clone(), vec![])
        .generate(&source, &[&kind("format")])
        .await
        .unwrap();
    assert_eq!(report.count(Rejection::Ungradable), 1, "{report:#?}");
}

const DATASHEET: &str = "# Frobnicator datasheet

The Frobnicator is a bench power controller.

## Power

The Frobnicator draws 40 mA when idle and 900 mA at full load, from a 5V-12V supply. Its reserve is 200 Wh and a pack holds 3 cells. It runs 24 h per charge, 6 of the 18 pins carry power, the casing is 3 cm tall and weighs 12 g, and the fuse is rated 15 A. See Section 3 for the pinout. A full tray holds 25 units, 2 trays fit a rack, and the rack costs 1,250 credits.
";

/// A power section holding only the figures its questions work from, so no
/// other figure of it could be combined into an answer.
const PLAIN_SHEET: &str = "# Frobnicator datasheet

The Frobnicator is a bench power controller.

## Power

The Frobnicator draws 40 mA when idle and 900 mA at full load. Its reserve is made of packs of 200 Wh and a spare of 100 Wh.
";

const ENDING: &str = "Work it out, then end your reply with 'The answer is' and the number.";

/// An arithmetic task over the datasheet's power section, with `working`
/// (none when `None`).
fn worked(instruction: &str, reference: &str, working: Option<&str>) -> Value {
    let mut task = about(
        entry(&format!("{instruction} {ENDING}"), reference, 1, None),
        "Frobnicator",
    );
    if let Some(working) = working {
        task["working"] = json!(working);
    }
    task
}

/// The references admitted of one reply of `tasks` to the arithmetic kind,
/// and how many were refused as not derived.
async fn arithmetic(name: &str, sheet: &str, tasks: Vec<Value>) -> (Vec<String>, usize) {
    let scratch = Scratch::new(name);
    let (store, _, source) = stored(&scratch, sheet);
    let model = Scripted::new(vec![reply(tasks)]);
    let report = generator(model, store, vec![])
        .generate(&source, &[&kind("arithmetic")])
        .await
        .unwrap();
    let references = report
        .admitted
        .iter()
        .flat_map(|t| &t.task.privileged)
        .filter(|p| p.kind == PrivilegedKind::Reference)
        .map(|p| p.content.clone())
        .collect();
    (references, report.count(Rejection::NotDerived))
}

/// A number worked out is admitted on the working the model states, and on
/// nothing a search of the datasheet's figures could find: a reference with no
/// working, with working that evaluates to another number, with a quote the
/// sections do not hold, or whose question names no operation is refused,
/// though each is a number some combination of the sheet's figures gives.
#[tokio::test]
async fn a_derived_number_is_admitted_only_on_working_that_evaluates_to_it() {
    let sum = "What is the sum of the pins that carry power and the fuse rating of the Frobnicator, in whole numbers?";
    let total = "What is the sum of the idle and the full-load draw of the Frobnicator, in mA?";
    let (admitted, refused) = arithmetic(
        "model-tasks-working",
        DATASHEET,
        vec![
            worked(sum, "21", None),
            worked(
                total,
                "21",
                Some("'40 mA' + '900 mA'"),
            ),
            worked(
                "What is the sum of the idle and the full-load draw of the Frobnicator, as a whole number of mA?",
                "940",
                Some("'40 mA draw' + '900 mA'"),
            ),
            worked(
                "How many mA do the idle and the full-load draw of the Frobnicator make?",
                "940",
                Some("'40 mA' + '900 mA'"),
            ),
            worked(
                total,
                "940",
                Some("'40 mA' + '900 mA'"),
            ),
        ],
    )
    .await;
    assert_eq!(admitted, ["940"]);
    assert_eq!(refused, 4);
}

/// The results a student can be asked for are admitted when the working
/// states how: an average (a count the question names), a percent change (an
/// operand twice), a count times a quantity plus a quantity under "total", a
/// ratio under "how many times larger".
#[tokio::test]
async fn an_average_a_percent_change_a_total_of_packs_and_a_times_larger_are_admitted_with_their_working(
) {
    let (admitted, refused) = arithmetic(
        "model-tasks-forms",
        PLAIN_SHEET,
        vec![
            worked(
                "What is the average of the two currents the Frobnicator draws, idle and at full load, in mA?",
                "470",
                Some("('40 mA' + '900 mA') / 2"),
            ),
            worked(
                "What is the percent change from the idle draw of the Frobnicator to its full-load draw?",
                "2150",
                Some("('900 mA' - '40 mA') / '40 mA' * 100"),
            ),
            worked(
                "What is the total energy, in Wh, of 3 packs of 200 Wh each and the spare of the Frobnicator reserve?",
                "700",
                Some("3 * '200 Wh' + '100 Wh'"),
            ),
            worked(
                "How many times larger is the full-load draw of the Frobnicator than its idle draw?",
                "22.5",
                Some("'900 mA' / '40 mA'"),
            ),
        ],
    )
    .await;
    assert_eq!(admitted, ["470", "2150", "700", "22.5"]);
    assert_eq!(refused, 0);
}

/// Working that evaluates to the reference makes it derived even when the
/// datasheet happens to hold the same number elsewhere ("Section 3"): the
/// result is no lookup of that figure.
#[tokio::test]
async fn a_result_equal_to_an_incidental_number_of_the_sections_is_still_derived() {
    const SHEET: &str = "# Frobnicator datasheet

The Frobnicator is a bench power controller.

## Power

The Frobnicator draws 2 A when idle and 6 A at full load. See Section 3 for the pinout.
";
    let (admitted, refused) = arithmetic(
        "model-tasks-incidental",
        SHEET,
        vec![worked(
            "How many times larger is the full-load draw of the Frobnicator than its idle draw?",
            "3",
            Some("'6 A' / '2 A'"),
        )],
    )
    .await;
    assert_eq!((admitted, refused), (vec!["3".to_string()], 0));
}

/// An arithmetic task asks for a number worked out from quantities the
/// sections state, so a student trained on it computes; a reference the
/// sections state outright is a lookup, and one that no working gives is
/// invented.
#[tokio::test]
async fn an_arithmetic_reference_is_admitted_only_as_a_result_of_quantities_the_sections_state() {
    let scratch = Scratch::new("model-tasks-derived");
    let (store, _, source) = stored(&scratch, MANUAL);
    let ask = |instruction: &str, reference: &str, working: Option<&str>| {
        let mut task = about(
            entry(
                &format!("{instruction} {ENDING}"),
                reference,
                2,
                Some("draws 40 mA when idle and 900 mA at full load"),
            ),
            "Frobnicator",
        );
        if let Some(working) = working {
            task["working"] = json!(working);
        }
        task
    };
    let model = Scripted::new(vec![reply(vec![
        ask(
            "By how many mA does the full-load draw of the Frobnicator exceed its idle draw?",
            "860",
            Some("'900 mA' - '40 mA'"),
        ),
        ask(
            "What is the idle and full-load draw of the Frobnicator together, in mA?",
            "940",
            Some("'40 mA' + '900 mA'"),
        ),
        ask(
            "How many mA does the Frobnicator draw at full load?",
            "900",
            Some("'900 mA' * 1"),
        ),
        ask(
            "How many mA does the Frobnicator draw in a standby that the sections never state, in total?",
            "1234",
            None,
        ),
    ])]);
    let report = generator(model, store, vec![])
        .generate(&source, &[&kind("arithmetic")])
        .await
        .unwrap();
    let references: Vec<&str> = report
        .admitted
        .iter()
        .flat_map(|t| &t.task.privileged)
        .filter(|p| p.kind == PrivilegedKind::Reference)
        .map(|p| p.content.as_str())
        .collect();
    assert_eq!(references, ["860", "940"], "{report:#?}");
    assert_eq!(report.count(Rejection::NotDerived), 2, "{report:#?}");
    assert!(Rejection::NotDerived.advice().is_some());
}

/// Whether a reference is worked out is a property of the kind, not of the
/// verifier that grades it: a kind that asks for a stated number and grades it
/// by the final number keeps the grounded admission of a text answer, and
/// the standard arithmetic kind refuses working that is not the operation
/// its question names.
#[tokio::test]
async fn only_a_kind_that_asks_for_a_derived_number_refuses_a_stated_one() {
    let scratch = Scratch::new("model-tasks-derived-kind");
    let (store, _, source) = stored(&scratch, MANUAL);
    let ask = |instruction: &str, reference: &str, working: &str| {
        let mut task = about(
            entry(
                &format!("{instruction} {ENDING}"),
                reference,
                2,
                Some("draws 40 mA when idle and 900 mA at full load"),
            ),
            "Frobnicator",
        );
        task["working"] = json!(working);
        task
    };
    let mut stated = kind("arithmetic");
    stated.name = "stated-number".into();
    stated.derived_number = false;
    let model = Scripted::new(vec![reply(vec![ask(
        "How many mA does the Frobnicator draw at full load?",
        "900",
        "",
    )])]);
    let report = generator(model, store.clone(), vec![])
        .generate(&source, &[&stated])
        .await
        .unwrap();
    assert_eq!(report.admitted.len(), 1, "{report:#?}");

    let model = Scripted::new(vec![reply(vec![ask(
        "What is the total of the idle and the full-load draw of the Frobnicator, in mA?",
        "860",
        "'900 mA' - '40 mA'",
    )])]);
    let report = generator(model, store, vec![])
        .generate(&source, &[&kind("arithmetic")])
        .await
        .unwrap();
    assert_eq!(report.count(Rejection::NotDerived), 1, "{report:#?}");
    let refused = &report.rejections[0];
    assert!(refused.detail.contains("sum"), "{refused:?}");
}

/// A reference may write its decimals with a comma, as the table it was worked
/// from does: it is admitted and its verifier can grade it, and an answer that
/// writes "3,5" is read as 3.5 by the same reader, so admission and grading
/// agree on every figure.
#[tokio::test]
async fn a_reference_with_a_decimal_comma_is_admitted_and_graded_as_that_number() {
    const SHEET: &str = "# Frobnicator datasheet

The Frobnicator is a bench power controller.

## Power

The Frobnicator draws 1 A when idle and 2 A at full load.
";
    let (admitted, refused) = arithmetic(
        "model-tasks-decimal-comma",
        SHEET,
        vec![
            worked(
                "What is the sum of the idle and the full-load draw of the Frobnicator, in A?",
                "3,0",
                Some("'1 A' + '2 A'"),
            ),
            worked(
                "How many A do the idle draw and the full-load draw of the Frobnicator make together?",
                "3,5",
                Some("'1 A' + '2 A'"),
            ),
        ],
    )
    .await;
    assert_eq!(admitted, ["3,0"]);
    assert_eq!(refused, 1);
    assert_eq!(final_number_is("The answer is 3,0", "3,0"), Some(true));
    assert_eq!(final_number_is("The answer is 3,5", "3,0"), Some(false));
    assert_eq!(final_number_is("The answer is 3,5", "3.5"), Some(true));
}
