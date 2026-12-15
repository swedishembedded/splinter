// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining on an organisation's
// own documents, for its clients. If your team needs expertise in adapting
// models to a domain's writing, you can procure our services by sending an
// email to info@swedishembedded.com.

//! `dataset.text`: documents as a continued-pretraining dataset, by
//! splinter-data's CPT view: each document's text one record, a text shared
//! by two documents trained on once, whole documents held out for
//! validation, and the dataset trained like any chat dataset. A document
//! longer than `max_block` is several records that each fit; the editions
//! of one text a prepared corpus holds are never on both sides.

use serde_json::Value;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::{connections, Repo};

// seed: the split of documents into train and validation is the seed's draw.
const RECIPE: &str = "schema: splinter.recipe/v2
name: read
inputs:
  docs: { kind: files, path: documents }
models:
  student: \"brain:Qwen/Qwen3-4B\"
stages:
  - id: text
    uses: dataset.text
    inputs: { documents: $inputs.docs }
    with: { target: student, seed: 3, validation: { percent: 50 } }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.text.dataset }
    with: { base: student, method: lora, params: { rank: 8 }, seed: 1 }
";

/// The texts of a dataset file: each line is a raw-text record, no turn.
fn texts(path: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| {
            let line: Value = serde_json::from_str(l).unwrap();
            assert!(line.get("messages").is_none(), "a text has no turn: {line}");
            line["text"].as_str().unwrap().to_owned()
        })
        .collect()
}

#[test]
fn documents_become_a_continued_pretraining_dataset() {
    let repo = Repo::new();
    repo.write(
        "documents/a.md",
        "# Ports\n\nThe console runs at 115200 baud.\n",
    );
    repo.write("documents/b.md", "# Power\n\nThe board draws 2 A at 5 V.\n");
    repo.write(
        "documents/copy.md",
        "# Ports\n\nThe console runs at 115200 baud.\n",
    );
    let resolved = resolve(&repo.root, RECIPE, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = crate::fakes::FakeTrainer::default();
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    let mut factory = Factory::open(&resolved, dir.path(), services, "test").unwrap();
    factory.run().unwrap();
    let mut all = texts(&dir.path().join("text/train.jsonl"));
    let validation = texts(&dir.path().join("text/validation.jsonl"));
    assert_eq!(validation.len(), 1, "half the documents are held out");
    all.extend(validation);
    all.sort();
    assert_eq!(
        all,
        [
            "# Ports\n\nThe console runs at 115200 baud.\n",
            "# Power\n\nThe board draws 2 A at 5 V.\n"
        ]
    );
    let product: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("text/dataset.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(product["objective"], "cpt");
    assert_eq!(product["record_kind"], "text", "{product:#}");
    assert_eq!(product["exclusions"]["duplicate"], 1, "{product:#}");
    assert!(
        dir.path().join("lora").is_dir(),
        "trained by the supervised regime, the lines sent as they are"
    );
    assert_eq!(trainer.objectives.lock().unwrap().as_slice(), ["cpt"]);
}

/// A manual of four sections, each longer than a quarter of the block.
fn manual() -> String {
    (1..=4)
        .map(|n| {
            let body: Vec<String> = (1..=6)
                .map(|s| format!("Step {s} of procedure {n} is carried out by the shift lead."))
                .collect();
            format!("# Procedure {n}\n\n{}\n\n", body.join(" "))
        })
        .collect()
}

// seed: the split of documents is the seed's draw; no document is held out.
const BLOCKED: &str = "schema: splinter.recipe/v2
name: blocked
inputs:
  docs: { kind: files, path: documents }
models:
  student: \"brain:Qwen/Qwen3-4B\"
stages:
  - id: text
    uses: dataset.text
    inputs: { documents: $inputs.docs }
    with: { target: student, seed: 3, max_block: 200 }
";

fn blocked_run(trainer: Option<&crate::fakes::FakeTrainer>) -> tempfile::TempDir {
    let repo = Repo::new();
    repo.write("documents/manual.md", &manual());
    repo.write("documents/note.md", "# Note\n\nKeys hang by the door.\n");
    let resolved = resolve(&repo.root, BLOCKED, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: trainer.map(|t| t as &dyn splinter_factory::training::Trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();
    dir
}

fn product(dir: &std::path::Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("text/dataset.json")).unwrap()).unwrap()
}

/// A document longer than the block is records that each fit the target's
/// count and that joined are the document; a short one stays whole.
#[test]
fn a_document_longer_than_the_block_is_records_that_each_fit() {
    let trainer = crate::fakes::FakeTrainer::default();
    let dir = blocked_run(Some(&trainer));
    let lines: Vec<String> = std::fs::read_to_string(dir.path().join("text/train.jsonl"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(
        lines.iter().all(|l| l.len() / 4 <= 200),
        "each record fits the block as the trainer counts"
    );
    let texts = texts(&dir.path().join("text/train.jsonl"));
    let manual = manual();
    let (manual_parts, others): (Vec<_>, Vec<_>) =
        texts.iter().partition(|t| manual.contains(t.as_str()));
    assert!(manual_parts.len() > 1, "{manual_parts:?}");
    assert_eq!(
        manual_parts.iter().map(|t| t.as_str()).collect::<String>(),
        manual
    );
    assert_eq!(others, ["# Note\n\nKeys hang by the door.\n"]);
    let product = product(dir.path());
    assert_eq!(product["block"]["max_block"], 200);
    assert!(
        product["block"]["counted_by"]
            .as_str()
            .unwrap()
            .contains("trainer"),
        "{product:#}"
    );
}

/// Without a trainer the block is held by a stated conservative estimate,
/// and the dataset says that it is one.
#[test]
fn without_a_trainer_the_block_is_held_by_a_stated_estimate() {
    let dir = blocked_run(None);
    let texts = texts(&dir.path().join("text/train.jsonl"));
    assert!(texts.len() > 2, "{texts:?}");
    assert!(
        texts.iter().all(|t| t.len() <= 2 * 200),
        "at most two bytes a token"
    );
    assert_eq!(
        texts.concat(),
        format!("{}# Note\n\nKeys hang by the door.\n", manual())
    );
    let count = product(dir.path())["block"]["counted_by"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(count.contains("estimate"), "{count}");
}

// seed: replaced by each seed the test sweeps; the recipe needs one to be valid.
const EDITIONS: &str = "schema: splinter.recipe/v2
name: families
inputs:
  docs: { kind: files, path: documents }
models:
  student: \"brain:Qwen/Qwen3-4B\"
stages:
  - id: corpus
    uses: source.prepare
    inputs: { documents: $inputs.docs }
    with: { min_chars: 20 }
  - id: text
    uses: dataset.text
    inputs: { documents: $stages.corpus.corpus }
    with: { target: student, seed: 5, validation: { percent: 50 } }
";

/// Two editions of one letter and two other documents: whatever the draw,
/// the editions are on one side.
#[test]
fn editions_of_one_text_are_never_on_both_sides() {
    let letter = "I have received your favour of the tenth and enclose the bill of lading for the hogsheads of tobacco shipped on the brig Eliza, which should reach Havre within the month. Let me urge you to keep your accounts with great exactness, for the credit of a merchant rests upon the order of his books.";
    for seed in 1..=12 {
        let repo = Repo::new();
        repo.write("documents/a/letter.md", &format!("# Letter\n\n{letter}\n"));
        repo.write(
            "documents/b/letter-revised.md",
            &format!("# Letter, revised\n\n{letter}\n\nThe winter has been mild.\n"),
        );
        repo.write("documents/c/pump.md", "The pump runs at 1450 rpm under full load and its seals are replaced every two thousand hours.\n");
        repo.write("documents/d/valve.md", "The relief valve opens at six bar and its body is cast from bronze, as the drawing states.\n");
        let recipe = EDITIONS.replace("seed: 5", &format!("seed: {seed}"));
        let resolved = resolve(&repo.root, &recipe, connections()).unwrap();
        let backend = FakeBackend::with(Outcome::Pass);
        let services = Services {
            withdrawals: None,
            backend: &backend,
            trainer: None,
            models: None,
            variables: None,
            online: None,
            build: splinter_core::build::BuildInfo::this_executable(),
        };
        let dir = tempfile::tempdir().unwrap();
        Factory::open(&resolved, dir.path(), services, "test")
            .unwrap()
            .run()
            .unwrap();
        let side = |name: &str| {
            texts(&dir.path().join(format!("text/{name}.jsonl")))
                .iter()
                .filter(|t| t.contains("bill of lading"))
                .count()
        };
        let (train, validation) = (side("train"), side("validation"));
        assert!(
            (train, validation) == (2, 0) || (train, validation) == (0, 2),
            "seed {seed}: the editions are split {train}/{validation}"
        );
    }
}

/// A trainer that cannot read raw-text records, because its brain predates
/// them, refuses the dataset's lines in its own words: the stage fails with
/// them, naming nothing it did not see, and no user turn is made up to get
/// past it.
#[test]
fn a_trainer_that_refuses_the_records_fails_the_text_dataset_in_its_own_words() {
    let trainer = crate::fakes::FakeTrainer {
        refuses_to_measure: Some("this brain does not read raw-text records".into()),
        ..Default::default()
    };
    let repo = Repo::new();
    repo.write("documents/manual.md", &manual());
    let resolved = resolve(&repo.root, BLOCKED, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    let why = Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap_err()
        .to_string();
    assert!(why.contains("does not read raw-text records"), "{why}");
}

/// The trainer is asked the length of text records as they are written to
/// the dataset: no conversation, no user turn.
#[test]
fn the_trainer_measures_the_records_that_will_be_trained() {
    let trainer = crate::fakes::FakeTrainer::default();
    let _dir = blocked_run(Some(&trainer));
    let measured = trainer.measured.lock().unwrap();
    assert!(!measured.is_empty());
    assert!(
        measured.iter().all(|line| {
            let record: Value = serde_json::from_str(line).unwrap();
            record["text"].is_string() && record.get("messages").is_none()
        }),
        "{measured:?}"
    );
}
