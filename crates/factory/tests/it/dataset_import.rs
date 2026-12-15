// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! A recipe's `dataset.import`: records made elsewhere are carried over
//! byte for byte as a dataset that trains and is evaluated like any, a record
//! that cannot train is refused and never dropped, and the evaluation arms
//! run under the agent files and system prompt the records were made with.

use serde_json::json;
use splinter_factory::view::dataset_of;

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::Repo;

// seed: a recipe states every seed; the fake backend and trainer draw nothing from them.
const RECIPE: &str = r#"
schema: splinter.recipe/v2
name: imported
inputs:
  course: { kind: files, path: collections/vim.yaml }
  records: { kind: files, path: data/sft }
models:
  student: "brain:Qwen/Qwen3-4B"
stages:
  - id: sft
    uses: dataset.import
    inputs: { records: $inputs.records }
    with: { target: student }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, params: { rank: 16 }, seed: 1 }
  - id: eval-lora
    uses: evaluation
    inputs: { candidate: $stages.lora.model }
    with:
      plan: eval/dev.yaml
      agent: sven
      args: [--config, presets/sven.yaml]
      files: [presets/sven.yaml]
      system_prompt: prompts/narrate.md
      baseline: student
"#;

fn record(group: &str, supervised: bool) -> String {
    json!({
        "messages": [
            {"role": "system", "content": "be brief", "train": false},
            {"role": "user", "content": "do it", "train": false},
            {"role": "assistant", "content": "done", "train": supervised},
        ],
        "tools": [],
        "metadata": {"group": group},
    })
    .to_string()
}

fn repo(train: &[String], validation: &[String]) -> Repo {
    let repo = Repo::new();
    repo.write("data/sft/train.jsonl", &format!("{}\n", train.join("\n")));
    if !validation.is_empty() {
        repo.write(
            "data/sft/validation.jsonl",
            &format!("{}\n", validation.join("\n")),
        );
    }
    repo.write("prompts/narrate.md", "Say what you will do.\n");
    repo
}

fn failure(repo: &Repo) -> String {
    let recipe = resolved(repo, RECIPE);
    let dir = tempfile::tempdir().unwrap();
    run(
        &recipe,
        dir.path(),
        &FakeBackend::with(Outcome::Pass),
        &FakeTrainer::default(),
    )
    .unwrap_err()
    .to_string()
}

#[test]
fn supplied_records_train_unchanged_and_the_arms_run_under_the_records_prompt() {
    let train = [record("a", true), record("b", true)];
    let validation = [record("c", true)];
    let repo = repo(&train, &validation);
    let recipe = resolved(&repo, RECIPE);
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let dir = tempfile::tempdir().unwrap();

    let first = run(&recipe, dir.path(), &backend, &trainer).unwrap();
    assert!(first.iter().all(|(_, computed)| *computed), "{first:?}");

    let view = dir.path().join("sft");
    let dataset = dataset_of(&view).unwrap();
    assert_eq!(dataset.projection, "imported");
    assert!(!dataset.thinking);
    assert_eq!(
        std::fs::read_to_string(view.join(&dataset.train.path)).unwrap(),
        format!("{}\n", train.join("\n"))
    );
    assert_eq!(
        std::fs::read_to_string(view.join(&dataset.validation.path)).unwrap(),
        format!("{}\n", validation.join("\n"))
    );
    assert_eq!(trainer.trained.lock().unwrap().len(), 1);

    // Every arm of the evaluation is given the same files and system prompt.
    let evaluated = backend.executed();
    assert!(!evaluated.is_empty());
    for spec in &evaluated {
        assert_eq!(spec.agent.args, ["--config", "presets/sven.yaml"]);
        assert_eq!(
            spec.agent
                .files
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            ["presets/sven.yaml"]
        );
        assert_eq!(
            spec.agent.system_prompt.as_ref().map(|f| f.path.as_str()),
            Some("prompts/narrate.md")
        );
    }

    // A second run reuses everything; a changed record is a changed input.
    let second = run(&recipe, dir.path(), &backend, &trainer).unwrap();
    assert!(second.iter().all(|(_, computed)| !*computed), "{second:?}");
    repo.write(
        "data/sft/train.jsonl",
        &format!("{}\n", [record("a", true), record("d", true)].join("\n")),
    );
    let changed = resolved(&repo, RECIPE);
    let refused = run(&changed, dir.path(), &backend, &trainer).unwrap_err();
    assert!(refused.to_string().contains("data/sft"), "{refused}");
}

#[test]
fn a_record_that_cannot_train_is_refused_with_its_line_never_dropped() {
    let unsupervised = failure(&repo(&[record("a", true), record("b", false)], &[]));
    assert!(
        unsupervised.contains("train.jsonl line 2")
            && unsupervised.contains("supervises no message"),
        "{unsupervised}"
    );
    // The trainer takes a record only when every message says whether it is trained on.
    let unstated = json!({
        "messages": [{"role": "user", "content": "do it"}, {"role": "assistant", "content": "done", "train": true}],
        "metadata": {"group": "u"},
    })
    .to_string();
    let silent = failure(&repo(&[record("a", true), unstated], &[]));
    assert!(
        silent.contains("train.jsonl line 2") && silent.contains("message 1 states no `train`"),
        "{silent}"
    );
    let not_chat = failure(&repo(&["{\"text\": \"x\"}".to_owned()], &[]));
    assert!(not_chat.contains("no `messages`"), "{not_chat}");
    let overlap = failure(&repo(&[record("a", true)], &[record("a", true)]));
    assert!(overlap.contains("groups in both splits"), "{overlap}");
    let reasoning = json!({
        "messages": [{"role": "assistant", "content": "x", "reasoning_content": "hm", "train": true}],
        "metadata": {"group": "r"},
    })
    .to_string();
    let thinking = failure(&repo(&[reasoning], &[]));
    assert!(thinking.contains("no-think mode"), "{thinking}");
}

// seed: a recipe states every seed; the fake trainer draws nothing from it.
const MADE: &str = r#"
schema: splinter.recipe/v2
name: made
inputs:
  course: { kind: files, path: collections/vim.yaml }
  notes: { kind: files, path: notes }
models:
  student: "brain:Qwen/Qwen3-4B"
stages:
  - id: made
    uses: records.make
    inputs: { notes: $inputs.notes }
  - id: sft
    uses: dataset.import
    inputs: { records: $stages.made.records }
    with: { target: student }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, params: { rank: 16 }, seed: 1 }
"#;

const MAKER: &str = "schema: splinter.operator/v1
name: records.make
summary: one training record per note
inputs: [{ name: notes, kind: files }]
output: { name: records, kind: files }
command: [./bin/make-records.sh]
code: [bin/make-records.sh]
";

// One record per note of the input, the note's text the reply; the last note is held out.
const MAKER_PROGRAM: &str = r#"#!/bin/sh
exec python3 - "$2" <<'PY'
import json, os, sys
request = json.load(open(sys.argv[1]))
root = request["inputs"]["notes"][0]
found = {n: os.path.join(d, n) for d, _, names in os.walk(root) for n in names if n.endswith(".txt")}
notes = sorted(found)
def record(name):
    text = open(found[name]).read()
    return json.dumps({"messages": [{"role": "user", "content": "say it", "train": False},
                                    {"role": "assistant", "content": text, "train": True}],
                       "tools": [], "metadata": {"group": name}}) + "\n"
open(os.path.join(request["out"], "train.jsonl"), "w").write("".join(record(n) for n in notes[:-1]))
open(os.path.join(request["out"], "validation.jsonl"), "w").write(record(notes[-1]))
PY
"#;

#[test]
fn records_a_stage_made_are_imported_like_the_repositorys() {
    use std::os::unix::fs::PermissionsExt;
    let repo = Repo::new();
    for (name, text) in [("a", "alpha"), ("b", "beta"), ("c", "gamma")] {
        repo.write(&format!("notes/{name}.txt"), text);
    }
    repo.write("operators/records.make.yaml", MAKER);
    repo.write("bin/make-records.sh", MAKER_PROGRAM);
    let program = repo.root.join("bin/make-records.sh");
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let dir = tempfile::tempdir().unwrap();

    let first = run(&resolved(&repo, MADE), dir.path(), &backend, &trainer).unwrap();
    assert!(first.iter().all(|(_, computed)| *computed), "{first:?}");
    let view = dir.path().join("sft");
    let dataset = dataset_of(&view).unwrap();
    assert_eq!(dataset.projection, "imported");
    let train = std::fs::read_to_string(view.join(&dataset.train.path)).unwrap();
    assert_eq!(
        train,
        std::fs::read_to_string(dir.path().join("made/train.jsonl")).unwrap()
    );
    assert!(train.contains("alpha") && train.contains("beta") && !train.contains("gamma"));
    assert_eq!(trainer.trained.lock().unwrap().len(), 1);

    // The same records are the same dataset; other records from the stage are another, trained again.
    let second = run(&resolved(&repo, MADE), dir.path(), &backend, &trainer).unwrap();
    assert!(second.iter().all(|(_, computed)| !*computed), "{second:?}");
    let other = tempfile::tempdir().unwrap();
    repo.write("notes/a.txt", "aleph");
    let changed = run(&resolved(&repo, MADE), other.path(), &backend, &trainer).unwrap();
    assert!(changed.iter().all(|(_, computed)| *computed), "{changed:?}");
    let view = other.path().join("sft");
    let dataset = dataset_of(&view).unwrap();
    assert!(std::fs::read_to_string(view.join(&dataset.train.path))
        .unwrap()
        .contains("aleph"));
    assert_eq!(trainer.trained.lock().unwrap().len(), 2);
}

#[test]
fn imported_records_carry_the_terms_their_caller_states() {
    let train = [record("a", true)];
    let repo = repo(&train, &[]);
    let unstated = tempfile::tempdir().unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    run(
        &resolved(&repo, RECIPE),
        unstated.path(),
        &backend,
        &trainer,
    )
    .unwrap();
    assert_eq!(
        dataset_of(&unstated.path().join("sft")).unwrap().terms,
        None
    );

    let stated = RECIPE.replace(
        "with: { target: student }",
        "with: { target: student, usage_policy: redistributable }",
    );
    let dir = tempfile::tempdir().unwrap();
    run(&resolved(&repo, &stated), dir.path(), &backend, &trainer).unwrap();
    let terms = dataset_of(&dir.path().join("sft")).unwrap().terms.unwrap();
    assert_eq!(
        terms,
        splinter_core::terms::UsagePolicy::Redistributable.terms("redistributable")
    );
}
