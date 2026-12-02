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
use splinter_core::experience::PrivilegedKind;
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
        about(
            entry(
                "By how many mA does the full-load draw of the Frobnicator exceed its idle draw? Work it out, then end your reply with 'The answer is' and the number.",
                "860",
                2,
                Some("draws 40 mA when idle and 900 mA at full load"),
            ),
            "Frobnicator",
        ),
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

/// An arithmetic task asks for a number worked out from quantities the
/// sections state, so a student trained on it computes; a reference the
/// sections state outright is a lookup, and one that no combination of their
/// numbers gives is invented.
#[tokio::test]
async fn an_arithmetic_reference_is_admitted_only_as_a_result_of_quantities_the_sections_state() {
    let scratch = Scratch::new("model-tasks-derived");
    let (store, _, source) = stored(&scratch, MANUAL);
    let ask = |instruction: &str, reference: &str| {
        about(
            entry(
                &format!("{instruction} Work it out, then end your reply with 'The answer is' and the number."),
                reference,
                2,
                Some("draws 40 mA when idle and 900 mA at full load"),
            ),
            "Frobnicator",
        )
    };
    let model = Scripted::new(vec![reply(vec![
        ask(
            "By how many mA does the full-load draw of the Frobnicator exceed its idle draw?",
            "860",
        ),
        ask(
            "What is the idle and full-load draw of the Frobnicator together, in mA?",
            "940",
        ),
        ask("How many mA does the Frobnicator draw at full load?", "900"),
        ask(
            "How many mA does the Frobnicator draw in a standby that the sections never state?",
            "1234",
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
/// the standard arithmetic kind refuses a reference that is not the operation
/// its question names.
#[tokio::test]
async fn only_a_kind_that_asks_for_a_derived_number_refuses_a_stated_one() {
    let scratch = Scratch::new("model-tasks-derived-kind");
    let (store, _, source) = stored(&scratch, MANUAL);
    let ask = |instruction: &str, reference: &str| {
        about(
            entry(
                &format!("{instruction} Work it out, then end your reply with 'The answer is' and the number."),
                reference,
                2,
                Some("draws 40 mA when idle and 900 mA at full load"),
            ),
            "Frobnicator",
        )
    };
    let mut stated = kind("arithmetic");
    stated.name = "stated-number".into();
    stated.derived_number = false;
    let model = Scripted::new(vec![reply(vec![ask(
        "How many mA does the Frobnicator draw at full load?",
        "900",
    )])]);
    let report = generator(model, store.clone(), vec![])
        .generate(&source, &[&stated])
        .await
        .unwrap();
    assert_eq!(report.admitted.len(), 1, "{report:#?}");

    let model = Scripted::new(vec![reply(vec![ask(
        "What is the total of the idle and the full-load draw of the Frobnicator, in mA?",
        "860",
    )])]);
    let report = generator(model, store, vec![])
        .generate(&source, &[&kind("arithmetic")])
        .await
        .unwrap();
    assert_eq!(report.count(Rejection::NotDerived), 1, "{report:#?}");
    let refused = &report.rejections[0];
    assert!(refused.detail.contains("sum"), "{refused:?}");
}
