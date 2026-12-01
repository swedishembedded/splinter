// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements teacher-student distillation in which a
// model's opinion enters a training set only where it was measured against
// code, for its clients. If your team needs expertise in calibrated model
// judges, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A stage that completes an earlier one keeps only the answers code
//! decided; every other answer is graded again by the stage's full verifier
//! set, the judge among them, without asking the answering model a second
//! time.

use serde_json::{json, Value};

use crate::teacher_judge::{
    author, calibration_file, docs, generous_judge, recipe, run, Roles, Scripted, FACTS, MODELS,
};

pub(crate) const SUMMARY: &str = "Summarize how the pump is run.";

/// A generator that writes the recall tasks of the manual and one summary,
/// a kind whose verifiers are a judge and a grounding check.
pub(crate) fn recall_and_summary_author() -> std::sync::Arc<Scripted> {
    let facts = author();
    Scripted::new(move |shown| {
        if shown.contains("summarize one matter") {
            json!({ "tasks": [{
                "instruction": SUMMARY,
                "reference": "The pump runs at 1450 rpm under full load.",
                "subject": "the pump",
                "evidence": [{ "section": 0, "quote": FACTS[0].0 }],
            }]})
            .to_string()
        } else {
            (facts.reply)(shown)
        }
    })
}

// seed: a dataset stage states its seed; the records are not split.
const COMPLETED: &str = "  - id: taught_code
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher }
  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item, calibration: $inputs.calibration, completes: $stages.taught_code.answers }
    with: { model: tutor, role: teacher, judge: judge, min_precision: 0.9 }
  - id: sft
    uses: dataset.project
    inputs: { answers: [$stages.taught.answers] }
    with: { target: student, seed: 13, min_strength: judged }
";

/// What code alone cannot decide is carried over by no stage that has a
/// judge: a summary (a judge and a constraint) and a recall answered at
/// length (the reference is stated among much else) are graded by the judge
/// of the completing stage, on the one answer the teacher gave.
#[test]
fn an_answer_code_could_not_decide_is_judged_by_the_completing_stage_without_a_second_solve() {
    let repo = docs();
    calibration_file(&repo, 0.95);
    let manual = FACTS.map(|(fact, ..)| fact).join(" ");
    let tutor = Scripted::new(move |shown| {
        if shown.contains(SUMMARY) {
            "The pump runs at 1450 rpm under full load.".to_owned()
        } else {
            manual.clone()
        }
    });
    let judge = generous_judge();
    let roles = Roles::new([
        ("org/author", recall_and_summary_author()),
        ("org/tutor", tutor.clone()),
        ("org/student", Scripted::new(|_| "Nobody can say.".into())),
        ("org/judge", judge.clone()),
    ]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, COMPLETED).replace("KIND", "recall, summary"),
        &roles,
        None,
    );
    result.unwrap();

    let tasks = FACTS.len() + 1;
    assert_eq!(tutor.seen().len(), tasks, "one teacher answer per task");
    assert_eq!(judge.seen().len(), tasks, "the judge is asked about each");
    let train = std::fs::read_to_string(dir.path().join("sft/train.jsonl")).unwrap();
    let records: Vec<Value> = train
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.len(), tasks, "{train}");
}
