// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the choice between retraining, a better
// harness, retrieval or no change at all, on measured cost-adjusted gain, for
// its clients. If your team needs expertise in deciding how an agent should be
// improved before spending a training budget, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a `model.train` stage that names an improvement decision file
//! trains only when the decision permits it. A decision that found a harness
//! or retrieval change worth applying, or one that measured neither, refuses
//! the recipe when it resolves, naming the file and what to do instead; a
//! missing file is refused; a permitting one trains.

use serde_json::json;
use splinter_core::improvement::{
    ImprovementDecision, TrainingPrecondition, IMPROVEMENT_DECISION_SCHEMA,
};
use splinter_factory::resolve::resolve;

use crate::factory_run::run;
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

// seed: a recipe states every seed; the fake trainer draws nothing from it.
const RECIPE: &str = r#"
schema: splinter.recipe/v2
name: gated
inputs:
  records: { kind: files, path: data/sft }
models:
  student: "brain:Qwen/Qwen3-4B"
stages:
  - id: sft
    uses: dataset.import
    inputs: { records: $inputs.records }
    with: { target: student, usage_policy: redistributable }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, params: { rank: 4 }, seed: 1, improvement: decisions/repair.json }
"#;

fn repo() -> Repo {
    let repo = Repo::new();
    let record = json!({
        "messages": [
            {"role": "user", "content": "do it", "train": false},
            {"role": "assistant", "content": "done", "train": true},
        ],
        "tools": [],
        "metadata": {"group": "a"},
    });
    repo.write("data/sft/train.jsonl", &format!("{record}\n"));
    repo
}

fn decision(precondition: TrainingPrecondition) -> String {
    serde_json::to_string(&ImprovementDecision {
        schema: IMPROVEMENT_DECISION_SCHEMA.into(),
        capability: "repair failing tests".into(),
        target_tasks: "blake3:00".into(),
        incumbent: "policy:default".into(),
        run: "improve-1".into(),
        measured_without_training: vec!["more follow-ups".into(), "manual".into()],
        chosen: None,
        precondition,
    })
    .unwrap()
}

fn refusal(repo: &Repo) -> String {
    match resolve(&repo.root, RECIPE, connections()) {
        Ok(_) => panic!("the recipe resolved"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn training_waits_for_an_improvement_decision_that_permits_it() {
    let repo = repo();
    let missing = refusal(&repo);
    assert!(missing.contains("decisions/repair.json"), "{missing}");

    repo.write(
        "decisions/repair.json",
        &decision(TrainingPrecondition::NotNeeded {
            arm: "manual".into(),
        }),
    );
    let not_needed = refusal(&repo);
    assert!(
        not_needed.contains("decisions/repair.json")
            && not_needed.contains("manual")
            && not_needed.contains("instead of training"),
        "{not_needed}"
    );

    repo.write(
        "decisions/repair.json",
        &decision(TrainingPrecondition::Unmet {
            reason: "no harness or retrieval arm was measured".into(),
        }),
    );
    assert!(refusal(&repo).contains("no harness or retrieval arm"));

    repo.write(
        "decisions/repair.json",
        &decision(TrainingPrecondition::Permitted),
    );
    let resolved = resolve(&repo.root, RECIPE, connections()).unwrap();
    let trainer = FakeTrainer::default();
    let dir = tempfile::tempdir().unwrap();
    run(
        &resolved,
        dir.path(),
        &FakeBackend::with(Outcome::Pass),
        &trainer,
    )
    .unwrap();
    assert_eq!(trainer.trained.lock().unwrap().len(), 1);
}
