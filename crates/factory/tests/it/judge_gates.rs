// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations that decide, before anything is
// asked, which questions a grader can settle, for its clients. If your team
// needs expertise in exams whose grading is measured before it is trusted,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What an exam lets a judge decide: a judge grades only where its
//! calibration is precise on passes and on fails, and the tasks only it could
//! grade are left out before anything is asked.

use std::sync::Arc;

use splinter_agent::judge::PRODUCER;

use crate::teacher_judge::{
    calibration_file, counter_author, docs, items, json_of, recipe, run, verdict, Roles, Scripted,
    JUDGED, MODELS,
};

/// The verdict a judge that says `says` gave the one counterexample answer
/// under a calibration whose precision on passes is `precision` (on fails 1),
/// by the producer's name; `stage` is the judged stage.
fn judged_saying(says: &'static str, precision: f64, stage: &str) -> String {
    judged_asking(says, precision, stage).0
}

/// [`judged_saying`], and how many requests the judge was sent.
fn judged_asking(says: &'static str, precision: f64, stage: &str) -> (String, usize) {
    let repo = docs();
    calibration_file(&repo, precision);
    let judge = Scripted::new(move |_| says.into());
    let roles = Roles::new([
        ("org/author", counter_author()),
        (
            "org/student",
            Scripted::new(|_| "The pump runs at 1450 rpm.".into()),
        ),
        ("org/judge", Arc::clone(&judge)),
    ]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, stage).replace("KIND", "counterexample"),
        &roles,
        None,
    );
    result.unwrap();
    let name = format!("{PRODUCER}:scripted/org/judge+calibrated");
    (
        verdict(&items(dir.path(), "judged")[0].1, &name),
        judge.seen().len(),
    )
}

/// A judge measured precise on fails and not on passes stands on its fails
/// where a stage lets it, and abstains entirely where the stage requires both
/// outcomes: an assessment that kept only the fails would count the long
/// correct answers it could not credit as nothing, and score on what remains.
#[test]
fn a_judge_below_the_precision_on_one_outcome_abstains_entirely_where_both_are_required() {
    let both = JUDGED.replace(
        "min_precision: 0.9",
        "min_precision: 0.9, judge_both_outcomes: true",
    );
    assert_eq!(judged_saying("FAIL it is wrong", 0.48, JUDGED), "fail");
    assert_eq!(judged_saying("FAIL it is wrong", 0.48, &both), "abstain");
    assert_eq!(judged_saying("PASS it is fine", 0.95, &both), "pass");
    assert_eq!(judged_saying("FAIL it is wrong", 0.95, &both), "fail");
}

/// An exam is made of the tasks a grader can settle: those a kind's code
/// verifiers decide, and those a judge decides where its calibration is
/// precise on passes and on fails. The rest are listed as ungradable and left
/// out before anything is asked, decided from the calibration and the kind.
#[test]
fn tasks_no_verifier_can_decide_are_left_out_of_an_exam_and_listed() {
    // seed: the anchor tasks are drawn from the seed they state.
    let stages = "  - id: anchor
    uses: task.anchor
    with: { seed: 5, count: 2 }
  - id: gradable
    uses: task.gradable
    inputs: { tasks: $stages.generated.tasks, calibration: $inputs.calibration }
    with: { min_precision: 0.9 }
  - id: gradable_anchors
    uses: task.gradable
    inputs: { tasks: $stages.anchor.tasks, calibration: $inputs.calibration }
";
    let kept = |precision: f64, stage: &str| {
        let repo = docs();
        calibration_file(&repo, precision);
        let roles = Roles::new([("org/author", counter_author())]);
        let (dir, result) = run(
            &repo,
            &recipe(MODELS, stages).replace("KIND", "counterexample"),
            &roles,
            None,
        );
        result.unwrap();
        json_of(&dir.path().join(stage).join("items.json"))
    };
    let precise = kept(0.95, "gradable");
    assert_eq!(precise["items"].as_array().unwrap().len(), 1, "{precise:#}");
    let imprecise = kept(0.48, "gradable");
    assert!(
        imprecise["items"].as_array().unwrap().is_empty(),
        "{imprecise:#}"
    );
    let reason = imprecise["rejected"][0]["reason"].as_str().unwrap();
    assert!(
        reason.contains("ungradable") && reason.contains("0.48"),
        "{reason}"
    );
    // Code decides the anchor tasks whatever the judge's precision.
    let anchors = kept(0.48, "gradable_anchors");
    assert_eq!(anchors["items"].as_array().unwrap().len(), 2, "{anchors:#}");
}

/// A judge whose calibration cannot make it stand is not asked: its verdict
/// would be dropped, so the model call is a cost with nothing to show for it.
#[test]
fn a_judge_that_cannot_stand_is_not_asked_and_one_that_can_is() {
    let both = JUDGED.replace(
        "min_precision: 0.9",
        "min_precision: 0.9, judge_both_outcomes: true",
    );
    assert_eq!(
        judged_asking("FAIL it is wrong", 0.48, &both),
        ("abstain".to_owned(), 0)
    );
    let (verdict, asked) = judged_asking("FAIL it is wrong", 0.95, &both);
    assert_eq!((verdict.as_str(), asked > 0), ("fail", true));
}

/// What the exam was narrowed to is written where a person reads the run: how
/// many tasks were kept, how many left out, and for which reason.
#[test]
fn the_gradable_stage_reports_what_it_kept_and_what_it_left_out_with_reasons() {
    let stages = "  - id: gradable
    uses: task.gradable
    inputs: { tasks: $stages.generated.tasks, calibration: $inputs.calibration }
    with: { min_precision: 0.9 }
";
    let repo = docs();
    calibration_file(&repo, 0.48);
    let roles = Roles::new([("org/author", counter_author())]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, stages).replace("KIND", "counterexample"),
        &roles,
        None,
    );
    result.unwrap();
    let report = std::fs::read_to_string(dir.path().join("gradable/report.md")).unwrap();
    assert!(
        report.contains("kept 0 of 1") && report.contains("left out 1") && report.contains("0.48"),
        "{report}"
    );
}
