// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets that leave the building
// in the formats other trainers and hubs read, with a card that says what is
// in them and under which terms, for its clients. If your team needs
// expertise in releasing fine-tuning datasets without leaking what a teacher
// alone was shown then you can procure our services by sending an email to
// info@swedishembedded.com.

//! `dataset.export`: a dataset leaves as portable files whose lines read back
//! to its records and carry nothing only a teacher saw, with a manifest that
//! combines the terms of what the data came from and counts what a format
//! could not hold, and a product no training stage can read.

use serde_json::Value;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};

use crate::fakes::{FakeBackend, Outcome};
use crate::projections::{answered_run_with, FROM_ANSWERS};
use crate::repo::{connections, Repo};
use crate::teacher_judge::{docs, recipe, FACTS, MODELS};

fn jsonl(path: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// Every record of a dataset is a line of each export, with the turns of
/// its record: the request is the instruction, the supervised answer the
/// output. Nothing the teacher alone was shown is in any line.
#[test]
fn each_export_line_reads_back_to_its_record() {
    let (dir, _) = answered_run_with(
        "  - id: exported
    uses: dataset.export
    inputs: { dataset: $stages.sft.dataset }
",
    );
    let out = dir.path().join("exported");
    let records = jsonl(&dir.path().join("sft/train.jsonl"));
    assert_eq!(records.len(), FACTS.len());
    let messages = jsonl(&out.join("messages-jsonl/train.jsonl"));
    let alpaca = jsonl(&out.join("alpaca/train.jsonl"));
    let sharegpt = jsonl(&out.join("sharegpt/train.jsonl"));
    for (n, record) in records.iter().enumerate() {
        let turns: Vec<(&str, &str)> = record["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
            .collect();
        let exported: Vec<(&str, &str)> = messages[n]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
            .collect();
        assert_eq!(exported, turns, "record {n}");
        let (_, request) = turns
            .iter()
            .rev()
            .find(|(role, _)| *role == "user")
            .unwrap();
        let (_, answer) = turns.last().unwrap();
        assert_eq!(alpaca[n]["instruction"], *request);
        assert_eq!(alpaca[n]["output"], *answer);
        let spoken: Vec<&str> = sharegpt[n]["conversations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["value"].as_str().unwrap())
            .collect();
        assert_eq!(spoken, turns.iter().map(|t| t.1).collect::<Vec<_>>());
    }
    // The evidence the teacher was shown is privileged: whatever the
    // dataset keeps of it for a trainer, no export line holds it.
    let evidence: Vec<&str> = FACTS.iter().map(|f| f.0).collect();
    for format in ["messages-jsonl", "alpaca", "sharegpt"] {
        let written = std::fs::read_to_string(out.join(format).join("train.jsonl")).unwrap();
        for fact in &evidence {
            assert!(!written.contains(fact), "{format} holds {fact}");
        }
    }
    assert!(!std::fs::read_to_string(out.join("README.md"))
        .unwrap()
        .contains(evidence[0]));
}

/// An export is a file product, never a training input.
#[test]
fn an_export_is_never_a_training_input() {
    // seed: the recipe is refused before anything runs; no draw is made.
    let stages = "  - id: exported
    uses: dataset.export
    inputs: { dataset: $stages.sft.dataset }
  - id: lora
    uses: model.train
    inputs: { dataset: $stages.exported.export }
    with: { base: student, method: lora, params: { rank: 8 }, seed: 1 }
";
    let repo = docs();
    let recipe = recipe(MODELS, &format!("{FROM_ANSWERS}{stages}")).replace("KIND", "recall");
    let err = resolve(&repo.root, &recipe, connections()).unwrap_err();
    assert!(
        err.to_string()
            .contains("input dataset takes Dataset, and it is bound to Files"),
        "{err}"
    );
}

// seed: no document is held out, so the draw decides nothing.
const TEXTS: &str = "schema: splinter.recipe/v2
name: exported-texts
inputs:
  docs: { kind: files, path: documents }
models:
  student: \"brain:org/student\"
stages:
  - id: corpus
    uses: source.prepare
    inputs: { documents: $inputs.docs }
    with: { usage_policy: noncommercial, min_chars: 20 }
  - id: text
    uses: dataset.text
    inputs: { documents: $stages.corpus.corpus }
    with: { target: student, seed: 3 }
  - id: exported
    uses: dataset.export
    inputs: { dataset: $stages.text.dataset }
    with: { formats: [text-jsonl, messages-jsonl, alpaca] }
";

/// The manifest names what an export came from and what it left out: the
/// terms are the combination of the documents', each format's records and
/// each reason a record was left out are counted.
#[test]
fn the_manifest_combines_the_terms_and_counts_what_was_left_out() {
    use splinter_core::terms::{combine_stated, UsagePolicy};
    let repo = Repo::new();
    repo.write(
        "documents/pump.md",
        "The pump runs at 1450 rpm under full load and its seals are replaced every two thousand hours.\n",
    );
    repo.write(
        "documents/valve.md",
        "The relief valve opens at six bar and its body is cast from bronze, as the drawing states.\n",
    );
    repo.write(
        "documents/manifest.jsonl",
        "{\"path\": \"pump.md\", \"usage_policy\": \"redistributable\"}\n",
    );
    let resolved = resolve(&repo.root, TEXTS, connections()).unwrap();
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
    let out = dir.path().join("exported");
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("export.json")).unwrap()).unwrap();

    let stated = |p: UsagePolicy| p.terms(p.as_str());
    let expected = combine_stated([
        Some(&stated(UsagePolicy::Redistributable)),
        Some(&stated(UsagePolicy::Noncommercial)),
    ])
    .unwrap();
    let mut documented: Vec<Value> = vec![serde_json::to_value(&expected).unwrap()];
    documented.push(manifest["terms"].clone());
    assert_eq!(documented[0], documented[1], "{manifest:#}");

    // A text is held by the text format alone: no turn is made up for it.
    assert_eq!(manifest["formats"]["text-jsonl"]["records"], 2);
    assert_eq!(manifest["formats"]["messages-jsonl"]["records"], 0);
    assert_eq!(manifest["formats"]["alpaca"]["records"], 0);
    for format in ["messages-jsonl", "alpaca"] {
        assert_eq!(
            manifest["formats"][format]["left_out"]["not_a_conversation"], 2,
            "{format}"
        );
    }
    let lines = jsonl(&out.join("text-jsonl/train.jsonl"));
    assert_eq!(lines.len(), 2);
    for line in &lines {
        assert_eq!(
            line.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["text"],
            "only the text is exported: {line}"
        );
    }
    assert!(manifest["formats"].get("sharegpt").is_none());
    let product = std::fs::read(dir.path().join("text/dataset.json")).unwrap();
    assert_eq!(
        manifest["dataset"],
        splinter_core::digest::Digest::of(&product).to_string()
    );
    assert_eq!(manifest["strengths"]["supplied"], 2);
    assert_eq!(manifest["sources"].as_array().unwrap().len(), 2);
    let card = std::fs::read_to_string(out.join("README.md")).unwrap();
    assert!(card.contains("redistributable + noncommercial"), "{card}");
}
