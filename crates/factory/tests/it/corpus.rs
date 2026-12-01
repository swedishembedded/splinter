// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements corpus preparation that makes an
// organisation's documents safe and fair to learn from, for its clients. If
// your team needs expertise in preparing document collections for model
// training, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A mixed corpus becomes partitioned, deduplicated, scrubbed documents with
//! terms (`source.prepare`, `source.split`), and every operation that reads
//! documents reads a plain tree and a prepared corpus alike.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::bindings::Bindings;
use splinter_factory::execute::Models;
use splinter_factory::machine_config::MachineConfig;
use splinter_factory::resolve::{resolve, resolve_bound};
use splinter_factory::run::{Factory, Services};

use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::{connections, Repo};

const FIRST: &str = "# On industry\n\nI have received your favour of the tenth and enclose the bill of lading for the hogsheads of tobacco shipped on the brig Eliza, which should reach Havre within the month. Let me urge you to keep your accounts with great exactness, for the credit of a merchant rests upon the order of his books, and a careless clerk has ruined more houses than any storm at sea.\n";

const SECOND_EDITION: &str = "# On industry, second edition\n\nI have received your favour of the tenth and enclose the bill of lading for the hogsheads of tobacco shipped on the brig Eliza, which should reach Havre within the month. Let me urge you to keep your accounts with great exactness, for the credit of a merchant rests upon the order of his books, and a careless clerk has ruined more houses than any storm at sea.\n\nI add that the winter has been mild.\n";

const PUMP: &str = "The pump runs at 1450 rpm under full load and its seals must be replaced every two thousand hours of operation, as the manufacturer's service notes require.\n";

const VALVE: &str = "# Valve\n\nThe relief valve opens at 6 bar. Service login: password=hunter2hunter2 for the maintenance panel.\n\nThe valve body is cast bronze.\n";

const MANIFEST: &str = r#"{"path": "letters/first.md", "title": "On industry", "author": "A. Merchant", "year": 1790, "language": "en", "type": "letter", "source_url": "https://example.invalid/letters/1", "usage_policy": "redistributable"}
{"path": "secret/forbidden.md", "usage_policy": "research_only", "training": "forbidden"}
{"path": "dua/clinical.md", "usage_policy": "restricted_DUA"}
{"path": "data/records.jsonl", "author": "Anon", "usage_policy": "noncommercial"}
"#;

/// About a dozen documents of every shape a corpus comes in: a letter, its
/// exact copy and its second edition, a text with a planted credential, a
/// JSON Lines file of three records, a text without metadata, one that
/// forbids training, one under a data use agreement, an empty-ish one and
/// a file that is no text; and the manifest, which is no document.
fn fixture(repo: &Repo) {
    repo.write("documents/letters/first.md", FIRST);
    repo.write("documents/reprint/first.md", FIRST);
    repo.write("documents/letters/first-second-edition.md", SECOND_EDITION);
    repo.write("documents/manuals/pump.txt", PUMP);
    repo.write("documents/manuals/valve.md", VALVE);
    repo.write(
        "documents/notes/readme",
        "Store the spare filters on the second shelf of the cold room, never near the boiler.\n",
    );
    repo.write(
        "documents/data/records.jsonl",
        "{\"text\": \"The kettle in the staff room boils a full litre in about three minutes.\", \"title\": \"Kettle\"}\n\
         {\"text\": \"The lift to the third floor is closed for inspection on the first Monday of each month.\"}\n\
         {\"text\": \"Visitors sign the book at the front desk and are given a badge to wear until they leave.\"}\n",
    );
    repo.write(
        "documents/secret/forbidden.md",
        "The terms of this archive do not allow anything to be trained on its contents.\n",
    );
    repo.write(
        "documents/dua/clinical.md",
        "Patients in the trial were seen weekly and their blood pressure was recorded at each visit.\n",
    );
    repo.write(
        "documents/plain/nometa.txt",
        "The canteen opens at half past seven and serves hot meals until two in the afternoon.\n",
    );
    repo.write("documents/tiny.txt", "ok\n");
    repo.write("documents/manifest.jsonl", MANIFEST);
    std::fs::write(
        repo.root.join("documents/image.bin"),
        [0xff, 0xfe, 0x00, 0x80],
    )
    .unwrap();
}

// seed: which side a family is on is the seed's draw; these values leave a
// document on every side of the fixture and nothing else depends on them.
const PREPARED: &str = "schema: splinter.recipe/v2
name: prepared
inputs:
  docs: { kind: files, path: documents }
stages:
  - id: corpus
    uses: source.prepare
    inputs: { documents: $inputs.docs }
    with: { usage_policy: noncommercial, min_chars: 20 }
  - id: train
    uses: source.split
    inputs: { corpus: $stages.corpus.corpus }
    with: { seed: 7, validation_percent: 30, transfer_percent: 30, side: train }
  - id: validation
    uses: source.split
    inputs: { corpus: $stages.corpus.corpus }
    with: { seed: 7, validation_percent: 30, transfer_percent: 30, side: validation }
  - id: transfer
    uses: source.split
    inputs: { corpus: $stages.corpus.corpus }
    with: { seed: 7, validation_percent: 30, transfer_percent: 30, side: transfer }
";

fn services<'a>(backend: &'a FakeBackend, models: Option<&'a dyn Models>) -> Services<'a> {
    Services {
        backend,
        trainer: None,
        models,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    }
}

/// Run `recipe` over the repository into a fresh run directory.
fn run(
    repo: &Repo,
    recipe: &str,
    models: Option<&dyn Models>,
) -> (tempfile::TempDir, Result<(), String>) {
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let dir = tempfile::tempdir().unwrap();
    let result = Factory::open(&resolved, dir.path(), services(&backend, models), "test")
        .unwrap()
        .run()
        .map(|_| ())
        .map_err(|e| e.to_string());
    (dir, result)
}

fn prepared(repo: &Repo) -> tempfile::TempDir {
    let (dir, result) = run(repo, PREPARED, None);
    result.unwrap();
    dir
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Each document record of the prepared corpus `stage`, by origin path.
fn records(run: &Path, stage: &str) -> BTreeMap<String, Value> {
    let index = json(&run.join(stage).join("items.json"));
    index["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            let record = json(
                &run.join(stage)
                    .join(item["path"].as_str().unwrap())
                    .join("document.json"),
            );
            (record["path"].as_str().unwrap().to_owned(), record)
        })
        .collect()
}

/// Every file under `dir`, by relative path.
fn tree(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let relative = path.strip_prefix(root).unwrap().to_string_lossy();
                out.insert(relative.into_owned(), std::fs::read(&path).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

#[test]
fn a_mixed_corpus_is_prepared_into_deduplicated_scrubbed_documents_with_terms() {
    let repo = Repo::new();
    fixture(&repo);
    let dir = prepared(&repo);
    let documents = records(dir.path(), "corpus");

    let paths: Vec<&str> = documents.keys().map(String::as_str).collect();
    assert_eq!(
        paths,
        [
            "data/records.jsonl#1",
            "data/records.jsonl#2",
            "data/records.jsonl#3",
            "dua/clinical.md",
            "letters/first-second-edition.md",
            "letters/first.md",
            "manuals/pump.txt",
            "manuals/valve.md",
            "notes/readme",
            "plain/nometa.txt",
        ],
        "the manifest, the copy and the three refused files are no documents"
    );

    let first = &documents["letters/first.md"];
    assert_eq!(first["duplicates"], serde_json::json!(["reprint/first.md"]));
    assert_eq!(first["title"], "On industry");
    assert_eq!(first["author"], "A. Merchant");
    assert_eq!(first["year"], 1790);
    assert_eq!(first["type"], "letter");
    assert_eq!(first["usage_policy"], "redistributable");
    assert_eq!(documents["data/records.jsonl#1"]["title"], "Kettle");
    assert_eq!(documents["data/records.jsonl#2"]["author"], "Anon");
    assert_eq!(
        documents["dua/clinical.md"]["usage_policy"],
        "restricted_DUA"
    );
    assert_eq!(
        documents["plain/nometa.txt"]["usage_policy"], "noncommercial",
        "a document that states no terms takes the preparation's"
    );

    // Two editions of one text are one family; nothing else shares one.
    assert_eq!(
        first["family"],
        documents["letters/first-second-edition.md"]["family"]
    );
    let families: BTreeSet<&str> = documents
        .values()
        .map(|d| d["family"].as_str().unwrap())
        .collect();
    assert_eq!(families.len(), documents.len() - 1);

    // The credential is gone from the stored text and counted.
    let valve = &documents["manuals/valve.md"];
    assert_eq!(valve["redactions"], serde_json::json!({ "credential": 1 }));
    let stored = std::fs::read_to_string(
        dir.path()
            .join("corpus")
            .join(valve["id"].as_str().unwrap())
            .join("text.md"),
    )
    .unwrap();
    assert!(!stored.contains("hunter2hunter2"), "{stored}");
    assert!(stored.contains("[REDACTED:credential]"), "{stored}");

    let report = json(&dir.path().join("corpus/corpus.json"));
    assert_eq!(report["schema"], "splinter.corpus/1");
    assert_eq!(report["redactions"], serde_json::json!({ "credential": 1 }));
    let rejected: BTreeMap<&str, &str> = report["rejected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r["path"].as_str().unwrap(), r["reason"].as_str().unwrap()))
        .collect();
    assert_eq!(
        rejected,
        BTreeMap::from([
            ("image.bin", "not_text"),
            ("secret/forbidden.md", "forbids_training"),
            ("tiny.txt", "too_short"),
        ])
    );

    // The same documents prepare to the same bytes.
    let again = prepared(&repo);
    // The product's own manifest names the run; the documents are the bytes.
    let (a, b) = (
        tree(&dir.path().join("corpus")),
        tree(&again.path().join("corpus")),
    );
    for name in ["manifest.json", "stage.json"] {
        assert!(a.contains_key(name), "{name}");
    }
    let content = |t: BTreeMap<String, Vec<u8>>| -> BTreeMap<String, Vec<u8>> {
        t.into_iter()
            .filter(|(name, _)| name != "manifest.json" && name != "stage.json")
            .collect()
    };
    assert!(
        content(a) == content(b),
        "the same documents prepare to other bytes"
    );
}

/// A prohibition on training binds the text, not the path it was found at:
/// a copy that forbids it takes every other copy of the same text out too.
#[test]
fn a_copy_that_forbids_training_binds_every_copy_of_its_text() {
    let repo = Repo::new();
    fixture(&repo);
    repo.write("documents/secret/pump-copy.txt", PUMP);
    repo.write(
        "documents/manifest.jsonl",
        &format!(
            "{MANIFEST}{}\n",
            r#"{"path": "secret/pump-copy.txt", "usage_policy": "research_only", "training": "forbidden"}"#
        ),
    );
    let dir = prepared(&repo);
    let report = json(&dir.path().join("corpus/corpus.json"));
    let forbidden: BTreeSet<&str> = report["rejected"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["reason"] == "forbids_training")
        .map(|r| r["path"].as_str().unwrap())
        .collect();
    assert!(
        forbidden.contains("manuals/pump.txt") && forbidden.contains("secret/pump-copy.txt"),
        "{forbidden:?}"
    );
    assert!(records(dir.path(), "train")
        .keys()
        .chain(records(dir.path(), "validation").keys())
        .chain(records(dir.path(), "transfer").keys())
        .all(|path| !path.contains("pump")));
}

/// The side of every document of the three split stages, by origin path.
fn sides(run: &Path) -> BTreeMap<String, &'static str> {
    let mut out = BTreeMap::new();
    for side in ["train", "validation", "transfer"] {
        for path in records(run, side).into_keys() {
            assert_eq!(
                out.insert(path.clone(), side),
                None,
                "{path} is on two sides"
            );
        }
        assert_eq!(json(&run.join(side).join("corpus.json"))["side"], side);
    }
    out
}

#[test]
fn whole_families_are_partitioned_and_a_new_document_moves_no_other() {
    let repo = Repo::new();
    fixture(&repo);
    let dir = prepared(&repo);
    let before = sides(dir.path());

    let all: BTreeSet<String> = records(dir.path(), "corpus").into_keys().collect();
    assert_eq!(before.keys().cloned().collect::<BTreeSet<_>>(), all);
    assert_eq!(
        before["letters/first.md"], before["letters/first-second-edition.md"],
        "two editions never straddle a split"
    );
    for side in ["train", "validation", "transfer"] {
        assert!(
            before.values().any(|s| *s == side),
            "the fixture reaches {side}: {before:?}"
        );
    }

    repo.write(
        "documents/extra/new.txt",
        "The loading bay is open to deliveries between six and ten in the morning only.\n",
    );
    let after = sides(prepared(&repo).path());
    assert_eq!(after.len(), before.len() + 1);
    for (path, side) in &before {
        assert_eq!(after[path], *side, "{path} moved");
    }
}

/// A teacher that proposes one recall task about the pump where the pump is
/// shown, and counts the requests it is asked.
struct Teacher(Arc<AtomicUsize>);

#[async_trait::async_trait]
impl ModelProvider for Teacher {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "teacher-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let shown = serde_json::to_string(&request.messages).unwrap_or_default();
        let tasks = if shown.contains("The pump runs at 1450 rpm") {
            serde_json::json!([{
                "instruction": "At what speed does the pump run under full load?",
                "reference": "1450 rpm",
                "subject": "pump",
                "evidence": [{ "section": 0, "quote": "The pump runs at 1450 rpm under full load" }],
            }])
        } else if shown.contains("Patients in the trial") {
            serde_json::json!([{
                "instruction": "How often were the patients in the trial seen?",
                "reference": "weekly",
                "subject": "trial",
                "evidence": [{ "section": 0, "quote": "Patients in the trial were seen weekly" }],
            }])
        } else {
            serde_json::json!([])
        };
        let reply = serde_json::json!({ "tasks": tasks });
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply.to_string())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Teachers {
    requests: Arc<AtomicUsize>,
    served: Mutex<Vec<String>>,
}

impl Teachers {
    fn new() -> Self {
        Self {
            requests: Arc::new(AtomicUsize::new(0)),
            served: Mutex::new(Vec::new()),
        }
    }
}

impl Models for Teachers {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        self.served.lock().unwrap().push(binding.reference());
        Ok(Model::new(
            Arc::new(Teacher(self.requests.clone())),
            "scripted/teacher-1",
        ))
    }
}

/// One recipe reading `documents` three ways: sections, tasks and a
/// continued-pretraining dataset.
fn readers(documents: &str, teacher: &str) -> String {
    // seed: the dataset stage states its seed; no document is held out.
    format!(
        "schema: splinter.recipe/v2
name: readers
inputs:
  docs: {{ kind: files, path: documents }}
models:
  teacher: \"{teacher}\"
  student: \"brain:org/student\"
stages:
  - id: corpus
    uses: source.prepare
    inputs: {{ documents: $inputs.docs }}
    with: {{ usage_policy: noncommercial, min_chars: 20 }}
  - {{ id: sections, uses: source.ingest, inputs: {{ documents: {documents} }} }}
  - id: tasks
    uses: task.generate
    inputs: {{ documents: {documents} }}
    with: {{ model: teacher, kinds: [recall] }}
  - id: text
    uses: dataset.text
    inputs: {{ documents: {documents} }}
    with: {{ target: student, seed: 3 }}
"
    )
}

/// What the three readers made of `recipe_documents`: the documents the sections
/// came from, the instructions of the tasks, and the texts of the dataset.
fn read(recipe_documents: &str) -> (BTreeSet<String>, Vec<String>, String) {
    let repo = Repo::new();
    fixture(&repo);
    let teachers = Teachers::new();
    let (dir, result) = run(
        &repo,
        &readers(recipe_documents, "brain:org/teacher"),
        Some(&teachers),
    );
    result.unwrap();
    let sections = json(&dir.path().join("sections/items.json"));
    let from: BTreeSet<String> = sections["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            json(
                &dir.path()
                    .join("sections")
                    .join(i["path"].as_str().unwrap())
                    .join("source.json"),
            )["document"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    let tasks = json(&dir.path().join("tasks/items.json"));
    let tasks = tasks["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            json(
                &dir.path()
                    .join("tasks")
                    .join(i["path"].as_str().unwrap())
                    .join("task.json"),
            )["instruction"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    let train = std::fs::read_to_string(dir.path().join("text/train.jsonl")).unwrap();
    (from, tasks, train)
}

#[test]
fn documents_are_read_the_same_from_a_plain_tree_and_a_prepared_corpus() {
    let (plain_sections, plain_tasks, plain_text) = read("$inputs.docs");
    let (prepared_sections, prepared_tasks, prepared_text) = read("$stages.corpus.corpus");

    // A metadata file is never a document, in either.
    for text in [&plain_text, &prepared_text] {
        assert!(!text.contains("usage_policy"), "{text}");
        assert!(text.contains("The pump runs at 1450 rpm"), "{text}");
    }
    assert!(plain_sections.iter().all(|d| !d.contains("manifest")));
    assert!(plain_sections.contains("data/records.jsonl#2"));
    assert!(plain_sections.contains("secret/forbidden.md"));

    // A prepared corpus holds the documents it admitted, scrubbed.
    assert!(!prepared_sections.contains("secret/forbidden.md"));
    assert!(!prepared_sections.contains("reprint/first.md"));
    assert!(prepared_sections.contains("manuals/valve.md"));
    assert!(plain_text.contains("hunter2hunter2"));
    assert!(!prepared_text.contains("hunter2hunter2"));

    // Both generate the pump's task from the pump's text.
    for tasks in [&plain_tasks, &prepared_tasks] {
        assert!(
            tasks.iter().any(|task| task.contains("the pump run")),
            "{tasks:?}"
        );
    }
}

/// Where the corpus holds a document under a data use agreement, a stage
/// that sends document text to a model that is not local is refused before
/// it asks anything; where nothing is restricted, or the model is local,
/// the run's report says which connection was sent document text.
#[test]
fn a_restricted_document_is_never_sent_to_a_model_that_is_not_local() {
    let repo = Repo::new();
    fixture(&repo);
    let recipe = "schema: splinter.recipe/v2
name: hosted
inputs:
  docs: { kind: files, path: documents }
models:
  teacher: \"hosted:org/teacher\"
stages:
  - id: corpus
    uses: source.prepare
    inputs: { documents: $inputs.docs }
    with: { usage_policy: noncommercial, min_chars: 20 }
  - id: tasks
    uses: task.generate
    inputs: { documents: $stages.corpus.corpus }
    with: { model: teacher, kinds: [recall] }
";
    let teachers = Teachers::new();
    let (_, refused) = run(&repo, recipe, Some(&teachers));
    let why = refused.unwrap_err();
    assert!(
        why.contains("dua/clinical.md") && why.contains("teacher") && why.contains("hosted"),
        "{why}"
    );
    assert_eq!(
        teachers.requests.load(Ordering::SeqCst),
        0,
        "nothing was sent"
    );
    assert!(teachers.served.lock().unwrap().is_empty());

    // The same corpus is sent to a local model, and the report says so.
    let local = recipe.replace("hosted:org/teacher", "brain:org/teacher");
    let teachers = Teachers::new();
    let (dir, result) = run(&repo, &local, Some(&teachers));
    result.unwrap();
    assert!(teachers.requests.load(Ordering::SeqCst) > 0);
    let report = std::fs::read_to_string(dir.path().join("report.md")).unwrap();
    assert!(
        report.contains("brain") && report.contains("document text"),
        "{report}"
    );

    // The tasks made of a restricted document carry its terms: a hosted
    // student is refused them, though the local teacher made them.
    let answered = format!(
        "{local}  - id: answered
    uses: answer.collect
    foreach: $stages.tasks.tasks
    inputs: {{ task: $item }}
    with: {{ model: student }}
"
    )
    .replace("models:\n", "models:\n  student: \"hosted:org/student\"\n");
    let teachers = Teachers::new();
    let (_, refused) = run(&repo, &answered, Some(&teachers));
    let why = refused.unwrap_err();
    assert!(why.contains("student") && why.contains("hosted"), "{why}");

    // Without the restricted document the hosted teacher is sent text.
    std::fs::remove_file(repo.root.join("documents/dua/clinical.md")).unwrap();
    let manifest: String = MANIFEST
        .lines()
        .filter(|l| !l.contains("clinical"))
        .map(|l| format!("{l}\n"))
        .collect();
    repo.write("documents/manifest.jsonl", &manifest);
    let teachers = Teachers::new();
    let (dir, result) = run(&repo, recipe, Some(&teachers));
    result.unwrap();
    let report = std::fs::read_to_string(dir.path().join("report.md")).unwrap();
    assert!(
        report.contains("hosted") && report.contains("document text"),
        "{report}"
    );
}

/// A directory bound at invocation (`--input`), not one of the repository's,
/// is read by `dataset.text` through the run's copy of it, as any other
/// document stage reads it.
#[test]
fn a_continued_pretraining_dataset_reads_documents_bound_at_invocation() {
    let outside = Repo::new();
    fixture(&outside);
    let mut bound = Bindings::default();
    bound
        .bind_input(&format!(
            "docs={}",
            outside.root.join("documents").display()
        ))
        .unwrap();
    // seed: a dataset stage states its seed; no document is held out.
    let recipe = "schema: splinter.recipe/v2
name: external
inputs:
  docs: { kind: files }
models:
  student: \"brain:org/student\"
stages:
  - id: text
    uses: dataset.text
    inputs: { documents: $inputs.docs }
    with: { target: student, seed: 3 }
";
    let repo = Repo::new();
    let resolved = resolve_bound(
        &repo.root,
        recipe,
        connections(),
        &MachineConfig::parse("schema: splinter.config/v1\n").unwrap(),
        &bound.bound_inputs(),
    )
    .unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let dir = tempfile::tempdir().unwrap();
    Factory::open(&resolved, dir.path(), services(&backend, None), "test")
        .unwrap()
        .run()
        .unwrap();
    let train = std::fs::read_to_string(dir.path().join("text/train.jsonl")).unwrap();
    assert!(train.contains("The pump runs at 1450 rpm"), "{train}");
    assert!(
        !train.contains("usage_policy"),
        "the manifest is no document"
    );
}

/// Document text under a data use agreement is never uploaded to a trainer
/// whose servers are not on this machine: not to count a record's tokens
/// (`dataset.text` with `max_block`), and not as the dataset a stage trains
/// on, whose terms carry the agreement. A local trainer takes it.
#[test]
fn a_restricted_document_is_never_uploaded_to_a_trainer_that_is_not_local() {
    use crate::fakes::FakeTrainer;

    let repo = Repo::new();
    fixture(&repo);
    // seed: the dataset and training stages state theirs; nothing else draws.
    let recipe = |block: &str| {
        format!(
            "schema: splinter.recipe/v2
name: trained
inputs:
  docs: {{ kind: files, path: documents }}
models:
  student: \"brain:org/student\"
stages:
  - id: corpus
    uses: source.prepare
    inputs: {{ documents: $inputs.docs }}
    with: {{ usage_policy: noncommercial, min_chars: 20 }}
  - id: text
    uses: dataset.text
    inputs: {{ documents: $stages.corpus.corpus }}
    with: {{ target: student, seed: 3{block} }}
  - id: cpt
    uses: model.train
    inputs: {{ dataset: $stages.text.dataset }}
    with: {{ base: student, method: lora, params: {{ steps: 2, rank: 4 }}, seed: 1 }}
"
        )
    };
    let attempt = |recipe: &str, trainer: &FakeTrainer| {
        let resolved = resolve(&repo.root, recipe, connections()).unwrap();
        let backend = FakeBackend::with(Outcome::Pass);
        let dir = tempfile::tempdir().unwrap();
        let mut services = services(&backend, None);
        services.trainer = Some(trainer);
        let result = Factory::open(&resolved, dir.path(), services, "test")
            .unwrap()
            .run()
            .map(|_| ())
            .map_err(|e| e.to_string());
        result
    };

    let away = FakeTrainer {
        away: true,
        ..FakeTrainer::default()
    };
    let counting = attempt(&recipe(", max_block: 4000"), &away).unwrap_err();
    assert!(
        counting.contains("dua/clinical.md") && counting.contains("fake-trainer"),
        "{counting}"
    );
    let training = attempt(&recipe(""), &away).unwrap_err();
    assert!(
        training.contains("restricted_DUA") && training.contains("fake-trainer"),
        "{training}"
    );
    assert!(away.trained.lock().unwrap().is_empty(), "nothing was sent");

    let local = FakeTrainer::default();
    attempt(&recipe(", max_block: 4000"), &local).unwrap();
    assert_eq!(local.trained.lock().unwrap().len(), 1);
}

/// A stage that cannot tell which terms its documents are under is refused
/// before it asks a hosted model anything: an unreadable manifest is no
/// licence to send.
#[test]
fn documents_whose_terms_cannot_be_read_are_not_sent_to_a_hosted_model() {
    let repo = Repo::new();
    fixture(&repo);
    repo.write("documents/manifest.jsonl", "{not json\n");
    let recipe = "schema: splinter.recipe/v2
name: unreadable
inputs:
  docs: { kind: files, path: documents }
models:
  teacher: \"hosted:org/teacher\"
stages:
  - id: tasks
    uses: task.generate
    inputs: { documents: $inputs.docs }
    with: { model: teacher, kinds: [recall] }
";
    let teachers = Teachers::new();
    let (_, refused) = run(&repo, recipe, Some(&teachers));
    let why = refused.unwrap_err();
    assert!(why.contains("cannot tell which terms"), "{why}");
    assert_eq!(teachers.requests.load(Ordering::SeqCst), 0);
}
