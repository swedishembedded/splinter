// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations that tell reading a document
// from remembering it, for its clients. If your team needs expertise in
// measuring what a model learned from documents, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: who answers is not what the answerer is shown. A student that reads
//! the material (`open_book`) is still a student: its experience is not a
//! teacher's, and a candidate may answer open-book, which a teacher's role
//! with a candidate still may not.

use splinter_factory::resolve::resolve;

use crate::repo::connections;
use crate::teacher_judge::{
    author, docs, items, json_of, recipe, run, student, Roles, FACTS, MODELS,
};

const READING: &str = "  - id: reading
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student, open_book: true }
";

#[test]
fn an_open_book_student_is_shown_the_material_and_is_not_recorded_as_a_teacher() {
    let reader = student();
    let roles = Roles::new([("org/author", author()), ("org/student", reader.clone())]);
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, READING).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();

    let asked = reader.seen();
    assert_eq!(asked.len(), FACTS.len(), "{asked:?}");
    for prompt in &asked {
        assert!(prompt.contains("Reference material:"), "{prompt}");
    }
    for (_, item) in items(dir.path(), "reading") {
        let experience = json_of(&item.join("experience-0.json"));
        assert_ne!(experience["provenance"]["teacher"], true, "{experience}");
        assert_eq!(experience["provenance"]["open_book"], true, "{experience}");
    }
}

/// The stages of a recipe that trains a candidate and has `answers` read
/// with it.
fn with_candidate(answers: &str) -> String {
    // seed: the dataset and the training stage state their seeds; nothing runs here.
    let trained = "  - id: practised
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
  - id: sft
    uses: dataset.project
    inputs: { answers: [$stages.practised.answers] }
    with: { target: student, seed: 13 }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, params: { rank: 8 }, seed: 1 }
";
    recipe(MODELS, &format!("{trained}{answers}")).replace("KIND", "recall")
}

#[test]
fn a_candidate_may_read_the_material_and_a_teacher_may_not_be_a_candidate() {
    let stage = |with: &str| {
        format!(
            "  - id: exam
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item, candidate: $stages.lora.model }}
    with: {{ {with} }}
"
        )
    };
    let repo = docs();
    resolve(
        &repo.root,
        &with_candidate(&stage("model: student, open_book: true")),
        connections(),
    )
    .unwrap();
    let refused = resolve(
        &repo.root,
        &with_candidate(&stage("model: tutor, role: teacher")),
        connections(),
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("teacher"), "{refused}");
}

/// A reward dataset learns from what the policy does as it is asked: an
/// attempt that was shown the material is not that, whoever made it.
#[test]
fn an_open_book_attempt_never_enters_a_reward_dataset() {
    let roles = Roles::new([("org/author", author()), ("org/student", student())]);
    // seed: a dataset stage states its seed; the records are not split.
    let stages = format!(
        "{READING}  - id: practised
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item }}
    with: {{ model: student }}
  - id: reward
    uses: dataset.project
    inputs: {{ answers: [$stages.reading.answers, $stages.practised.answers] }}
    with: {{ objective: feedback, target: student, seed: 13 }}
"
    );
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    let accepted = std::fs::read_to_string(dir.path().join("reward/accepted.jsonl")).unwrap();
    assert!(accepted.contains("practised"), "{accepted}");
    assert!(!accepted.contains("reading"), "{accepted}");
    let excluded = std::fs::read_to_string(dir.path().join("reward/excluded.jsonl")).unwrap();
    assert!(excluded.contains("open_book"), "{excluded}");
}
