// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements starter repositories for learning
// campaigns that are proven to run, not only to parse, for its clients. If
// your team needs expertise in turning a learning recipe into a first
// working run, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Templates, executed: `init` writes each into an empty directory and every
//! recipe of it is then run end to end on the repository's fake services (a
//! scripted execution backend, a scripted trainer and scripted in-process
//! models), as its own comments tell a user to run it. What each stage of
//! the recipe made is read from the run directory, as a user reads it.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::Models;
use splinter_factory::resolve::resolve;
use splinter_factory::run::dataset::dataset_of;
use splinter_factory::run::eval::result_of;
use splinter_factory::run::tasks::tasks_of;
use splinter_factory::run::training::candidate_of;
use splinter_factory::run::{fork, status, verify, Factory, Services};
use splinter_factory::templates::init;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::connections;
use crate::teacher_judge::{exact_judge, Roles, Scripted};

/// The repository's fake services, with the models a recipe's typed calls use
/// when it has any.
struct Fakes {
    backend: FakeBackend,
    trainer: FakeTrainer,
    models: Option<Box<dyn Models>>,
}

impl Fakes {
    /// Candidates pass every task, the base fails them all, and the tasks
    /// named in `solved` are solved by whoever attempts them first (`times`
    /// attempts), so there is something to train on.
    fn new(solved: &[&str], times: usize) -> Self {
        let backend = FakeBackend {
            candidate: Some(Outcome::Pass),
            ..FakeBackend::with(Outcome::Fail)
        };
        for task in solved {
            backend.script(task, &vec![Outcome::Pass; times]);
        }
        Self {
            backend,
            trainer: FakeTrainer::default(),
            models: None,
        }
    }
}

/// A template written into a scratch directory.
fn written(template: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    init(template, dir.path()).unwrap();
    dir
}

/// Runs the recipe `text` of the repository `repo` into `out`.
fn run_text(repo: &Path, text: &str, out: &Path, fakes: &Fakes) {
    let resolved =
        resolve(repo, text, connections()).unwrap_or_else(|e| panic!("the recipe resolves: {e:?}"));
    let services = Services {
        backend: &fakes.backend,
        trainer: Some(&fakes.trainer),
        models: fakes.models.as_deref(),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, out, services, "template-test")
        .unwrap()
        .run()
        .unwrap_or_else(|e| panic!("{}: {e}", out.display()));
}

/// Runs the recipe file `recipe` of the repository `repo` into `out`.
fn run_recipe(repo: &Path, recipe: &str, out: &Path, fakes: &Fakes) {
    let text = std::fs::read_to_string(repo.join(recipe)).unwrap();
    run_text(repo, &text, out, fakes);
}

/// The `(id, uses)` of every stage of the recipe text.
fn stages_of(text: &str) -> Vec<(String, String)> {
    let recipe: Value = serde_yaml::from_str(text).unwrap();
    recipe["stages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                s["id"].as_str().unwrap().to_owned(),
                s["uses"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

/// What a finished run of `recipe` must hold: every stage committed a
/// product, the run verifies on its own, and what each kind of stage makes
/// is there to be read.
fn assert_run_of(recipe: &str, out: &Path) {
    let report = status(out).unwrap();
    for (id, uses) in stages_of(recipe) {
        let committed = report
            .iter()
            .filter(|s| {
                // A workflow's stages are committed under its stage's id.
                s.key == id
                    || s.key.starts_with(&format!("{id}/"))
                    || s.key.starts_with(&format!("{id}."))
            })
            .collect::<Vec<_>>();
        assert!(
            !committed.is_empty()
                && committed
                    .iter()
                    .all(|s| s.state == "completed" && s.product.is_some()),
            "stage {id} ({uses}) committed a product: {report:?}"
        );
        let view = out.join(&id);
        match uses.as_str() {
            "tasks.pin" => {
                assert!(
                    !tasks_of(&view).unwrap().tasks.is_empty(),
                    "{id} pins tasks"
                );
            }
            "dataset.project" => {
                let dataset = dataset_of(&view).unwrap();
                let train = std::fs::read_to_string(view.join("train.jsonl")).unwrap();
                assert!(
                    train.lines().count() >= 1,
                    "{id} wrote a record: {dataset:?}"
                );
            }
            "model.train" => {
                let candidate = candidate_of(&view).unwrap();
                assert!(
                    candidate
                        .artifacts
                        .iter()
                        .any(|a| a.path.ends_with(".safetensors")),
                    "{id} produced a candidate adapter"
                );
            }
            "evaluation" => {
                result_of(&view).unwrap_or_else(|e| panic!("{id} produced a result: {e}"));
            }
            "promotion" => {
                let release = out.join("release/release.json");
                assert!(release.is_file(), "{id} wrote {}", release.display());
            }
            "harness.search" => {
                for file in ["harness.yaml", "search.json"] {
                    assert!(view.join(file).is_file(), "{id} wrote {file}");
                }
            }
            _ => {}
        }
    }
    let problems = verify(out).unwrap();
    assert!(problems.is_empty(), "{problems:?}");
}

/// Runs the template's one recipe as its header says and checks the run.
fn runs_as_written(
    template: &str,
    recipe: &str,
    fakes: &Fakes,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let repo = written(template);
    let out = repo.path().join("runs").join(template);
    run_recipe(repo.path(), recipe, &out, fakes);
    let text = std::fs::read_to_string(repo.path().join(recipe)).unwrap();
    assert_run_of(&text, &out);
    (repo, out)
}

#[test]
fn agent_sft_runs_as_written() {
    runs_as_written(
        "agent-sft",
        "recipes/agent-sft.yaml",
        &Fakes::new(&["train/001-hello"], 4),
    );
}

#[test]
fn harness_search_runs_as_written() {
    runs_as_written(
        "harness-search",
        "recipes/harness-search.yaml",
        &Fakes::new(&["train/001-hello"], 4),
    );
}

#[test]
fn repository_practice_runs_as_written() {
    // Whoever attempts a seeded fault solves it: the tasks are the generator's.
    let fakes = Fakes {
        backend: FakeBackend {
            default: Some(Outcome::Pass),
            candidate: Some(Outcome::Pass),
            ..FakeBackend::default()
        },
        ..Fakes::new(&[], 0)
    };
    runs_as_written(
        "repository-practice",
        "recipes/repository-practice.yaml",
        &fakes,
    );
}

#[test]
fn generations_run_as_written_and_the_next_is_a_fork_naming_the_champion() {
    let fakes = Fakes::new(&["train/001-hello"], 4);
    let (repo, first) = runs_as_written("generations", "recipes/generation.yaml", &fakes);
    let release = |run: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(run.join("release/release.json")).unwrap()).unwrap()
    };
    let g1 = release(&first);
    assert!(
        g1["promoted"].is_string(),
        "the first generation promotes: {g1:#}"
    );

    // The recipe's own instructions for the next generation: name the
    // champion, make it the baseline, and fork the finished run.
    let text = std::fs::read_to_string(repo.path().join("recipes/generation.yaml")).unwrap();
    let next = text
        .replace(
            "models:\n",
            &format!("models:\n  champion: \"champion:{}\"\n", first.display()),
        )
        .replace("baseline: student", "baseline: champion");
    let second = repo.path().join("runs/g2");
    fork(&first, &second).unwrap();
    run_text(repo.path(), &next, &second, &fakes);
    assert_run_of(&next, &second);
    let g2 = release(&second);
    assert!(
        g2["champion"]["adapter"].is_string(),
        "the next generation holds a champion: {g2:#}"
    );
}

/// The author of outcome-first practice: proposes an outcome of the template's
/// documentation, then writes the request for the outcome it is shown.
struct Author;

#[async_trait::async_trait]
impl ModelProvider for Author {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "author-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let text = serde_json::to_string(&request.messages).unwrap_or_default();
        let reply = if text.contains("Propose up to four outcomes") {
            let outcome = |name: &str, start: &str, end: &str| {
                serde_json::json!({
                "title": format!("Tidy {name}"), "goal": format!("The team wants {name} in order, each line once."),
                "files": { name: start }, "target": { name: end }, "notes": ["sort the lines", "drop repeats"] })
            };
            serde_json::json!({ "outcomes": [
                outcome("roster.txt", "pear\napple\nfig\n", "apple\nfig\npear\n"),
                outcome("fruit.txt", "kiwi\nkiwi\nlime\n", "kiwi\nlime\n"),
                outcome("hosts.txt", "b.example\na.example\n", "a.example\nb.example\n"),
                outcome("tags.txt", "red\nblue\nred\ngreen\n", "blue\ngreen\nred\n"),
                outcome("users.txt", "zoe\nann\n", "ann\nzoe\n"),
                outcome("ports.txt", "80\n22\n80\n", "22\n80\n"),
                outcome("words.txt", "beta\nalpha\n", "alpha\nbeta\n"),
                outcome("dirs.txt", "/usr\n/etc\n/usr\n", "/etc\n/usr\n"),
            ] })
        } else {
            serde_json::json!({ "title": "Sort", "instruction":
                "Put the lines of the file in alphabetical order and keep every line exactly once." })
        };
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply.to_string())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

impl Models for Author {
    fn model(&self, _: &ModelBinding) -> Result<Model, String> {
        Ok(Model::new(Arc::new(Author), "scripted/author-1"))
    }
}

#[test]
fn learning_runs_as_written() {
    let repo = written("learning");
    let out = repo.path().join("runs/learning");
    let text = std::fs::read_to_string(repo.path().join("recipes/learn.yaml")).unwrap();
    let resolved = resolve(repo.path(), &text, connections()).unwrap();
    // Every attempt passes: the practice is reached, attempted and trained on.
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let services = Services {
        backend: &backend,
        trainer: Some(&trainer),
        models: Some(&Author),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(&resolved, &out, services, "template-test")
        .unwrap()
        .run()
        .unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    assert_run_of(&text, &out);
    // The practice it authored is a task of its own, graded against the target.
    let practice = std::fs::read_dir(out.join("practice.made/train"))
        .unwrap()
        .count();
    assert_eq!(practice, 8);
}

/// What the document template's four documents state: a quotation of the
/// passage, the question it answers, its subject and the reference.
const STATEMENTS: [(&str, &str, &str, &str); 12] = [
    (
        "the tool exits with status 2",
        "With what status does the example tool exit when it meets an unknown setting?",
        "example tool",
        "status 2",
    ),
    (
        "keeps the last 7 logs",
        "How many logs does the example tool keep?",
        "example tool",
        "the last 7 logs",
    ),
    (
        "was built in 1881",
        "In which year was the Harbour Light built?",
        "Harbour Light",
        "1881",
    ),
    (
        "stands 42 metres tall",
        "How tall does the Harbour Light stand?",
        "Harbour Light",
        "42 metres",
    ),
    (
        "flashes once every 12 seconds",
        "How often does the lamp of the Harbour Light flash?",
        "lamp",
        "every 12 seconds",
    ),
    (
        "leaves the central station at 07:15",
        "At what time does the coastal train leave the central station?",
        "coastal train",
        "07:15",
    ),
    (
        "A single ticket costs 14 euros.",
        "What does a single ticket on the coastal train cost?",
        "single ticket",
        "14 euros",
    ),
    (
        "Children under 6 travel free",
        "Up to what age do children travel free on the coastal train?",
        "children",
        "under 6",
    ),
    (
        "has 40 plots",
        "How many plots does the community garden have?",
        "community garden",
        "40 plots",
    ),
    (
        "rented for 25 euros a year",
        "What does it cost to rent a plot for a year?",
        "plot",
        "25 euros",
    ),
    (
        "between 06:00 and 09:00 only",
        "Between which hours is watering allowed in the community garden?",
        "watering",
        "06:00 and 09:00",
    ),
    (
        "turned every second Sunday",
        "How often is the compost heap turned?",
        "compost heap",
        "every second Sunday",
    ),
];

/// The seed of the template's recipe, which draws its retention tasks too.
// seed: the retention tasks are built from the recipe's stated seed.
const TEMPLATE_SEED: u64 = 2;

/// The teacher: proposes a recall task for each statement a request shows,
/// and answers a task shown the evidence it rests on.
fn document_teacher() -> Arc<Scripted> {
    Scripted::new(|shown| {
        if shown.contains("Reference material:") {
            return STATEMENTS
                .iter()
                .find(|(_, question, ..)| shown.contains(question))
                .map_or("Nobody can say.", |(.., reference)| reference)
                .to_owned();
        }
        if !shown.contains("each asking for one fact the sections state") {
            return serde_json::json!({ "tasks": [] }).to_string();
        }
        let tasks: Vec<Value> = STATEMENTS
            .iter()
            .filter_map(|(quote, question, subject, reference)| {
                let at = shown.find(quote)?;
                let position = shown[..at]
                    .matches("\"position\":")
                    .count()
                    .checked_sub(1)?;
                Some(serde_json::json!({
                    "instruction": question,
                    "subject": subject,
                    "reference": reference,
                    "evidence": [{ "section": position, "quote": quote }],
                }))
            })
            .collect();
        serde_json::json!({ "tasks": tasks }).to_string()
    })
}

/// A student that knows every third statement, is right every other time
/// about every third of the others, and works the retention tasks right; `all` knows them all.
fn document_student(all: bool) -> Arc<Scripted> {
    let anchors = anchor_replies(TEMPLATE_SEED, 24);
    let asked = std::sync::Mutex::new(std::collections::BTreeMap::<usize, usize>::new());
    Scripted::new(move |shown| {
        if let Some((_, reply)) = anchors.iter().find(|(q, _)| shown.contains(q.as_str())) {
            return reply.clone();
        }
        let Some(at) = STATEMENTS
            .iter()
            .position(|(_, question, ..)| shown.contains(question))
        else {
            return "Nobody can say.".into();
        };
        let times = {
            let mut asked = asked.lock().unwrap();
            let times = asked.entry(at).or_default();
            *times += 1;
            *times
        };
        if all || at % 3 == 2 || (at % 3 == 1 && times % 2 == 0) {
            STATEMENTS[at].3.to_owned()
        } else {
            "Nobody can say.".into()
        }
    })
}

/// The retention tasks `task.anchor` builds from `seed` and `count`, each
/// with the reply that is right for it.
fn anchor_replies(seed: u64, count: usize) -> Vec<(String, String)> {
    splinter_knowledge::rehearsal::form_tasks(seed, count)
        .into_iter()
        .map(|task| {
            let reference = task
                .privileged
                .iter()
                .find(|p| p.kind == splinter_core::experience::PrivilegedKind::Reference)
                .map(|p| p.content.clone())
                .unwrap_or_default();
            let reply = if task.task.kind == "arithmetic" {
                format!("The answer is {reference}")
            } else {
                vec!["item"; reference.parse().unwrap_or(0)].join("\n")
            };
            (task.instruction, reply)
        })
        .collect()
}

/// The student of the template's recipe and its candidate, served under the
/// name a trainer gives an adapter, beside the teacher and the judge.
struct DocumentClassroom {
    roles: Roles,
    candidate: Arc<Scripted>,
}

impl Models for DocumentClassroom {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        if binding.model.contains(":candidate:") {
            return Ok(Model::new(
                self.candidate.clone(),
                format!("scripted/{}", binding.model),
            ));
        }
        self.roles.model(binding)
    }
}

/// The template as `init` writes it, run on a classroom whose student knows
/// a third of what the documents state before it is trained and all of it after.
fn document_learning() -> (
    tempfile::TempDir,
    std::path::PathBuf,
    Vec<Option<std::path::PathBuf>>,
) {
    let repo = written("document-learning");
    let classroom = DocumentClassroom {
        roles: Roles::new([
            ("deepseek/deepseek-v4.1-flash", document_teacher()),
            ("inclusionai/ling-3.0-flash", exact_judge()),
            ("Qwen/Qwen3-4B", document_student(false)),
        ]),
        candidate: document_student(true),
    };
    let fakes = Fakes {
        models: Some(Box::new(classroom)),
        ..Fakes::new(&[], 0)
    };
    let out = repo.path().join("runs/document-learning");
    let recipe = "recipes/document-learning.yaml";
    run_recipe(repo.path(), recipe, &out, &fakes);
    let text = std::fs::read_to_string(repo.path().join(recipe)).unwrap();
    assert_run_of(&text, &out);
    let starts = fakes.trainer.starts.lock().unwrap().clone();
    (repo, out, starts)
}

/// The document template runs as its recipe says: every dataset is made, a
/// candidate is trained from the documents and then from the verified
/// answers, three paired evaluations decide it, and it is released.
#[test]
fn document_learning_runs_as_written_to_a_release() {
    let (_repo, out, starts) = document_learning();
    let read = |path: &str| -> Value {
        serde_json::from_slice(&std::fs::read(out.join(path)).unwrap())
            .unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    for dataset in ["sft", "cpt", "preference", "policy"] {
        let view = out.join(format!("learn.datasets.{dataset}"));
        assert!(
            dataset_of(&view).is_ok()
                && std::fs::read_to_string(view.join("train.jsonl"))
                    .unwrap()
                    .lines()
                    .count()
                    >= 1,
            "{dataset} holds records"
        );
    }
    for export in ["sft_export", "cpt_export"] {
        assert!(out
            .join(format!("learn.datasets.{export}/export.json"))
            .is_file());
    }
    for stage in ["learn.cpt_train", "learn.sft_train"] {
        assert!(candidate_of(&out.join(stage)).is_ok(), "{stage}");
    }
    // The supervised stage continues the adapter the documents trained.
    assert_eq!(starts.len(), 2, "{starts:?}");
    assert_eq!(starts[0], None);
    assert_eq!(
        std::fs::read(starts[1].clone().unwrap()).unwrap(),
        std::fs::read(out.join("learn.cpt_train/adapter.safetensors")).unwrap()
    );
    // Documents held out of training are the transfer side, and tasks were
    // made of them.
    let transfer = read("learn.corpus.transfer/corpus.json");
    assert_eq!(
        transfer["documents"].as_array().unwrap().len(),
        1,
        "{transfer:#}"
    );
    let decisions: Vec<String> = ["target", "transfer", "retention"]
        .iter()
        .map(|purpose| {
            let result = read(&format!("learn.assessment.{purpose}/result.json"));
            result["decision"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(decisions[0], "improved", "{decisions:?}");
    assert_eq!(
        decisions[2], "not_improved",
        "retention is held, not raised: {decisions:?}"
    );
    let release = read("learn.release/release.json");
    assert_eq!(release["promoted"], "learn.sft_train", "{release:#}");
}

/// Every string of `value`, one to a line.
fn strings_of(value: &Value, out: &mut String) {
    match value {
        Value::String(text) => {
            out.push_str(text);
            out.push('\n');
        }
        Value::Array(items) => items.iter().for_each(|item| strings_of(item, out)),
        Value::Object(fields) => fields.values().for_each(|item| strings_of(item, out)),
        _ => {}
    }
}

/// Nothing held out reaches what a model is trained on or handed: no exam
/// task's instruction and no sentence of a document held out as transfer is
/// in a supervised or continued-pretraining line, or in any export of them.
#[test]
fn nothing_held_out_reaches_a_training_line_or_an_export() {
    let (_repo, out, _) = document_learning();
    let files = |dir: &str| -> Vec<std::path::PathBuf> {
        let mut found = Vec::new();
        let mut pending = vec![out.join(dir)];
        while let Some(at) = pending.pop() {
            for entry in std::fs::read_dir(&at).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    pending.push(path);
                } else if path
                    .extension()
                    .is_some_and(|e| e == "jsonl" || e == "json")
                {
                    found.push(path);
                }
            }
        }
        found
    };
    // What a line says, not how JSON writes it: each line is parsed and its
    // strings are the text searched, so a sentence with a quote or a backslash
    // is held to the same check as any other.
    let mut lines = String::new();
    for path in ["sft", "cpt", "sft_export", "cpt_export"]
        .iter()
        .flat_map(|dataset| files(&format!("learn.datasets.{dataset}")))
    {
        let text = std::fs::read_to_string(&path).unwrap();
        let documents: Vec<&str> = if path.extension().is_some_and(|e| e == "jsonl") {
            text.lines()
                .filter(|line| !line.trim().is_empty())
                .collect()
        } else {
            vec![text.as_str()]
        };
        for document in documents {
            let value: Value = serde_json::from_str(document)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            strings_of(&value, &mut lines);
        }
    }
    assert!(lines.len() > 100, "the datasets hold lines");

    let exam = out.join("learn.tasks.exam");
    let index: Value =
        serde_json::from_slice(&std::fs::read(exam.join("items.json")).unwrap()).unwrap();
    let items = index["items"].as_array().unwrap();
    assert!(!items.is_empty(), "the run held an exam out");
    for item in items {
        let task: Value = serde_json::from_slice(
            &std::fs::read(exam.join(item["path"].as_str().unwrap()).join("task.json")).unwrap(),
        )
        .unwrap();
        let instruction = task["instruction"].as_str().unwrap();
        assert!(
            !lines.contains(instruction),
            "exam task {instruction:?} is in a training line or an export"
        );
    }
    let transfer = splinter_knowledge::corpus::read(
        &out.join("learn.corpus.transfer"),
        splinter_knowledge::corpus::TEXT_FIELD,
    )
    .unwrap();
    assert!(
        !transfer.documents.is_empty(),
        "the run held a document out"
    );
    for document in &transfer.documents {
        let sentences: Vec<&str> = document
            .text
            .split(['.', '\n'])
            .map(str::trim)
            .filter(|s| s.len() > 20)
            .collect();
        assert!(!sentences.is_empty(), "{}", document.path);
        for sentence in sentences {
            assert!(
                !lines.contains(sentence),
                "{}: {sentence:?} is in a training line or an export",
                document.path
            );
        }
    }
}

/// The template's own bindings file stops the run at the datasets and their
/// exports: no stage trains or measures, and the run needs no trainer.
#[test]
fn document_learning_bound_to_stop_at_datasets_needs_no_trainer() {
    let repo = written("document-learning");
    let file = std::fs::read_to_string(repo.path().join("bindings.example.yaml")).unwrap();
    let bindings = splinter_factory::bindings::Bindings::from_file(&file).unwrap();
    let recipe =
        std::fs::read_to_string(repo.path().join("recipes/document-learning.yaml")).unwrap();
    let bound = splinter_factory::bindings::apply(&recipe, &bindings).unwrap();
    let classroom = DocumentClassroom {
        roles: Roles::new([
            ("deepseek/deepseek-v4.1-flash", document_teacher()),
            ("inclusionai/ling-3.0-flash", exact_judge()),
            ("Qwen/Qwen3-4B", document_student(false)),
        ]),
        candidate: document_student(true),
    };
    let backend = FakeBackend::with(Outcome::Fail);
    let resolved = resolve(repo.path(), &bound, connections()).unwrap();
    let services = Services {
        backend: &backend,
        trainer: None,
        models: Some(&classroom),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let out = repo.path().join("runs/datasets");
    Factory::open(&resolved, &out, services, "template-test")
        .unwrap()
        .run()
        .unwrap();
    for stage in [
        "sft",
        "cpt",
        "preference",
        "policy",
        "sft_export",
        "cpt_export",
    ] {
        assert!(
            out.join(format!("learn.datasets.{stage}")).is_dir(),
            "{stage}"
        );
    }
    for stage in ["cpt_train", "sft_train", "assessment", "release"] {
        assert!(
            !std::fs::read_dir(&out).unwrap().flatten().any(|e| e
                .file_name()
                .to_string_lossy()
                .starts_with(&format!("learn.{stage}"))),
            "{stage} is not part of the run"
        );
    }
    assert!(verify(&out).unwrap().is_empty());
}
