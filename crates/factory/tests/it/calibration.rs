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

/// A judge that answers too few of the labelled answers is an outage, not a
/// fact of the run: the labels sufficed, so the stage fails, which a resume
/// computes again, and commits no record that the judge was uncalibrated.
#[test]
fn a_judge_that_fails_its_calls_fails_the_stage_and_is_not_recorded_uncalibrated() {
    let repo = docs();
    let down = Scripted::refusing(|_| "PASS".into(), |_| true);
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", student()),
        ("org/judge", down),
    ]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, CALIBRATED).replace("KIND", "recall"),
        &roles,
        None,
    );
    let why = result.expect_err("a judge that answered nothing calibrated nothing");
    assert!(why.to_string().contains("judge"), "{why}");
    assert!(!dir.path().join("calibrated/uncalibrated.json").exists());
    assert!(!dir.path().join("calibrated/calibration.json").exists());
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

/// Too few labels of either outcome are a fact of the run, not a failure of
/// it: the stage commits a record of the shortfall (the labels it had and the
/// labels it needed) in place of a calibration, and the judge is never asked.
/// Where the answers hold no pass at all, and where a teacher's answer waits
/// for the judge as much, the run goes on the same.
#[test]
fn too_few_labels_leave_the_judge_uncalibrated_and_unasked_in_every_case() {
    let ignorant = Scripted::new(|_| "Nobody can say.".into());
    let judge = exact_judge();
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", ignorant),
        ("org/judge", judge.clone()),
    ]);
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, CALIBRATED).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    let short = json_of(&dir.path().join("calibrated/uncalibrated.json"));
    assert_eq!(short["passes"], 0, "{short}");
    assert_eq!(short["needed_passes"], 2, "{short}");
    assert_eq!(short["needed_fails"], 2, "{short}");
    assert!(
        short["fails"].is_number() && short["n"].is_number(),
        "{short}"
    );
    assert!(!dir.path().join("calibrated/calibration.json").exists());
    let report = std::fs::read_to_string(dir.path().join("calibrated/report.md")).unwrap();
    assert!(report.contains("judge was not calibrated"), "{report}");
    assert!(judge.seen().is_empty(), "the uncalibrated judge was asked");

    // A task whose kind only a judge grades waits for the judge: the run
    // does not fail for want of its calibration either.
    let judge = exact_judge();
    let roles = Roles::new([
        ("org/author", counter_author()),
        (
            "org/tutor",
            Scripted::new(|_| "The pump runs at 1450 rpm.".into()),
        ),
        ("org/judge", judge.clone()),
    ]);
    let stages = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher }
  - id: calibrated
    uses: judge.calibrate
    inputs: { answers: [$stages.taught.answers] }
    # seed: the draw of a calibration that has too few labels to draw.
    with: { judge: judge, seed: 3, min_passes: 2, min_fails: 2 }
";
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "counterexample"),
        &roles,
        None,
    );
    result.unwrap();
    assert!(dir.path().join("calibrated/uncalibrated.json").is_file());
    assert!(judge.seen().is_empty(), "the uncalibrated judge was asked");
}

/// A calibration that rests on fewer passes or fails than stated is no
/// measurement: it is not made, and the shortfall says by how much.
#[test]
fn a_calibration_without_enough_passes_and_fails_is_not_made_and_says_by_how_much() {
    let repo = docs();
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", student()),
        ("org/judge", exact_judge()),
    ]);
    let needed = FACTS.len() / 2 + 1;
    let stages = CALIBRATED.replace("min_passes: 2", &format!("min_passes: {needed}"));
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    let short = json_of(&dir.path().join("calibrated/uncalibrated.json"));
    assert_eq!(short["needed_passes"], needed, "{short}");
    assert!(!dir.path().join("calibrated/calibration.json").exists());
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
