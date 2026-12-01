// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements judge calibration that measures a model's
// opinion against code before any training set rests on it, for its clients.
// If your team needs expertise in calibrated model judges, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A judge is measured on answers code already graded, the student's and the
//! teacher's, and is asked about nothing else; a call it fails leaves one
//! answer out of the measurement, and too few labels refuse the stage.

use std::path::Path;
use std::sync::Arc;

use splinter_agent::judge::PRODUCER;

use crate::completes::{recall_and_summary_author, SUMMARY};
use crate::teacher_judge::{
    author, counter_author, docs, exact_judge, generous_judge, items, json_of, recipe, run,
    section, student, Roles, Scripted, FACTS, MODELS,
};

// seed: the calibration states the seed of its draw; the answers are all taken.
pub(crate) const CALIBRATED: &str = "  - id: answered
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
  - id: calibrated
    uses: judge.calibrate
    inputs: { answers: [$stages.answered.answers] }
    with: { judge: judge, seed: 3, min_passes: 2, min_fails: 2 }
";

/// A judge is measured on the answers code already graded: its precision is
/// the share of its passes and of its fails that code agrees with.
#[test]
fn a_judge_is_calibrated_against_the_verdicts_of_code() {
    let measured = |judge: Arc<Scripted>| {
        let repo = docs();
        let roles = Roles::new([
            ("org/author", author()),
            ("org/student", student()),
            ("org/judge", judge),
        ]);
        let (dir, result) = run(
            &repo,
            &recipe(MODELS, CALIBRATED).replace("KIND", "recall"),
            &roles,
            None,
        );
        result.unwrap();
        let calibration = json_of(&dir.path().join("calibrated/calibration.json"));
        let lines = std::fs::read_to_string(dir.path().join("calibrated/measurements.jsonl"))
            .unwrap()
            .lines()
            .count();
        (calibration, lines)
    };
    let (exact, lines) = measured(exact_judge());
    assert_eq!(exact["n"], FACTS.len());
    assert_eq!(lines, FACTS.len());
    assert_eq!(exact["precision_pass"], 1.0);
    assert_eq!(exact["precision_fail"], 1.0);
    assert_eq!(
        exact["producer"]["name"],
        format!("{PRODUCER}:scripted/org/judge")
    );

    // A judge that passes everything is right on half its passes, and
    // never fails anything.
    let (generous, _) = measured(generous_judge());
    assert_eq!(generous["precision_pass"], 0.5);
    assert!(generous["precision_fail"].is_null(), "{generous}");
}

/// One call a judge fails is one answer left out of its measurement, said in
/// the measurements; it does not end the calibration while enough labelled
/// answers remain.
#[test]
fn a_judge_call_that_fails_leaves_one_answer_out_of_the_calibration() {
    let repo = docs();
    let flaky = Scripted::refusing(
        |shown| {
            let (reference, answer) = (section(shown, "REFERENCE:"), section(shown, "ANSWER:"));
            if answer.contains(reference) {
                "PASS right"
            } else {
                "FAIL wrong"
            }
            .into()
        },
        |shown| shown.contains(FACTS[0].1),
    );
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", student()),
        ("org/judge", flaky),
    ]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, CALIBRATED).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    let calibration = json_of(&dir.path().join("calibrated/calibration.json"));
    assert_eq!(calibration["n"], FACTS.len() - 1, "{calibration}");
    let measurements =
        std::fs::read_to_string(dir.path().join("calibrated/measurements.jsonl")).unwrap();
    assert_eq!(
        measurements
            .lines()
            .filter(|l| l.contains("\"error\""))
            .count(),
        1,
        "{measurements}"
    );
}

/// The sample is drawn up to half from each label, so a small sample of
/// answers that hold enough of both still holds enough of both, whichever
/// seed draws it.
#[test]
fn a_small_sample_keeps_enough_of_each_label_whatever_the_seed() {
    // seed: the point is that no seed fails; each is stated to draw it.
    for seed in 1..=12 {
        let roles = Roles::new([
            ("org/author", author()),
            ("org/student", student()),
            ("org/judge", exact_judge()),
        ]);
        let stages = CALIBRATED.replace("seed: 3", &format!("seed: {seed}, sample: 4"));
        let (dir, result) = run(
            &docs(),
            &recipe(MODELS, &stages).replace("KIND", "recall"),
            &roles,
            None,
        );
        result.unwrap_or_else(|why| panic!("seed {seed}: {why}"));
        let calibration = json_of(&dir.path().join("calibrated/calibration.json"));
        assert_eq!(calibration["n"], 4, "seed {seed}: {calibration}");
    }
}

/// A calibration the run does not need is left out instead of failing it: an
/// optional calibration of answers too few to measure a judge on, with no
/// answer of a teacher left for a judge to grade, is skipped and says why;
/// where a teacher's answer waits for the judge, it is still refused.
#[test]
fn an_optional_calibration_is_skipped_only_when_the_judge_has_nothing_to_grade() {
    let ignorant = Scripted::new(|_| "Nobody can say.".into());
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", ignorant),
        ("org/judge", exact_judge()),
    ]);
    let stages = CALIBRATED.replace("min_fails: 2", "min_fails: 2, optional: true");
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    let skipped = json_of(&dir.path().join("calibrated/skipped.json"));
    assert!(
        skipped["reason"].as_str().unwrap().contains("passes"),
        "{skipped}"
    );
    assert!(!dir.path().join("calibrated/calibration.json").exists());

    // A summary the teacher gave is only a constraint to code: it waits for
    // the judge, so the calibration it would be held to cannot be left out.
    let tutor = Scripted::new(|shown| {
        if shown.contains(SUMMARY) {
            "The pump runs at 1450 rpm under full load.".to_owned()
        } else {
            FACTS[0].3.to_owned()
        }
    });
    let roles = Roles::new([
        ("org/author", recall_and_summary_author()),
        ("org/tutor", tutor),
        ("org/student", student()),
        ("org/judge", exact_judge()),
    ]);
    let stages = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher }
  - id: calibrated
    uses: judge.calibrate
    inputs: { answers: [$stages.taught.answers] }
    # seed: the draw of a calibration that is refused before it draws.
    with: { judge: judge, seed: 3, min_passes: 2, min_fails: 2, optional: true }
";
    let (_, result) = run(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "recall, summary"),
        &roles,
        None,
    );
    let why = result.unwrap_err();
    assert!(why.contains("a calibration needs"), "{why}");
}

/// A task whose kind only a judge grades is turned away by the stage that
/// answers it without one: that is a task waiting for the judge as much as a
/// teacher's answer code left undecided, so the calibration it would be held
/// to cannot be left out, and the task is not dropped for want of a verdict.
#[test]
fn an_optional_calibration_is_not_skipped_while_a_judge_only_task_waits() {
    let roles = Roles::new([
        ("org/author", counter_author()),
        (
            "org/tutor",
            Scripted::new(|_| "The pump runs at 1450 rpm.".into()),
        ),
        ("org/judge", exact_judge()),
    ]);
    let stages = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher }
  - id: calibrated
    uses: judge.calibrate
    inputs: { answers: [$stages.taught.answers] }
    # seed: the draw of a calibration that is refused before it draws.
    with: { judge: judge, seed: 3, min_passes: 2, min_fails: 2, optional: true }
";
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "counterexample"),
        &roles,
        None,
    );
    let why = result.expect_err("the calibration is not left out");
    assert!(why.contains("a calibration needs"), "{why}");
    assert!(!dir.path().join("calibrated/skipped.json").exists());
}

/// A calibration that rests on fewer passes or fails than stated is no
/// measurement: the stage is refused.
#[test]
fn a_calibration_without_enough_passes_and_fails_is_refused() {
    let repo = docs();
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", student()),
        ("org/judge", exact_judge()),
    ]);
    let stages = CALIBRATED.replace(
        "min_passes: 2",
        &format!("min_passes: {}", FACTS.len() / 2 + 1),
    );
    let (_, result) = run(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &roles,
        None,
    );
    let why = result.unwrap_err();
    assert!(
        why.contains("passes") && why.contains(&(FACTS.len() / 2 + 1).to_string()),
        "{why}"
    );
}

/// What the experience workflow does with a manual whose tasks are of a kind
/// code grades (the facts) and of one only a judge grades (a counterexample):
/// the judge is measured on answers code graded, the teacher's among them,
/// so a student that knows nothing still leaves labelled passes; and it is
/// asked about nothing but the task code could not grade, whose answer the
/// judged stage adds to those code graded.
#[test]
fn the_judge_is_asked_only_about_what_code_could_not_grade() {
    let repo = docs();
    let author = Scripted::new({
        let facts = author();
        let counter = counter_author();
        move |shown| {
            if shown.contains("counterexample") {
                (counter.reply)(shown)
            } else {
                (facts.reply)(shown)
            }
        }
    });
    let tutor = Scripted::new(|shown| {
        FACTS
            .iter()
            .find(|(_, question, ..)| shown.contains(question))
            .map_or("The pump runs at 1450 rpm under full load.", |f| f.3)
            .to_owned()
    });
    let judge = exact_judge();
    let roles = Roles::new([
        ("org/author", author),
        ("org/tutor", tutor),
        ("org/student", Scripted::new(|_| "Nobody can say.".into())),
        ("org/judge", judge.clone()),
    ]);
    let models = MODELS.replace("  tutor:", "  teacher:");
    // seed: the calibration draws its sample from the seed it states.
    let stages = "  - id: experience
    uses: recipe
    inputs: { tasks: $stages.generated.tasks }
    with:
      recipe: std:knowledge.experience@1
      params: { seed: 3, calibration_labels: 2, student_attempts: 1 }
";
    let (dir, result) = run(
        &repo,
        &recipe(&models, stages).replace("KIND", "recall, counterexample"),
        &roles,
        None,
    );
    result.unwrap();

    let calibration = json_of(&dir.path().join("experience.calibrated/calibration.json"));
    // Every answer code graded, the student's (all wrong) and the teacher's
    // (all right), is a label.
    let by_code = items(dir.path(), "experience.student").len();
    assert!(by_code > 0);
    assert_eq!(calibration["n"], 2 * by_code, "{calibration}");
    let taught = items(dir.path(), "experience.teacher");
    assert_eq!(taught.len(), by_code + 1);
    let judged = |item: &Path| {
        std::fs::read_to_string(item.join("verdicts-0.json"))
            .unwrap()
            .contains(&format!("{PRODUCER}:scripted/org/judge+calibrated"))
    };
    assert_eq!(
        taught.iter().filter(|(_, item)| judged(item)).count(),
        1,
        "only the counterexample carries the judge's verdict"
    );
    let counterexample = judge
        .seen()
        .iter()
        .filter(|shown| shown.contains("never runs faster than 900 rpm"))
        .count();
    assert_eq!(counterexample, 1, "the judge was asked about it once");
}
