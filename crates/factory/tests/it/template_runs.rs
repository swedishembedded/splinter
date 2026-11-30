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

/// A model that always gives one reply.
struct Reply(String);

#[async_trait::async_trait]
impl ModelProvider for Reply {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "scripted-1"
    }
    async fn complete(&self, _: CompletionRequest) -> anyhow::Result<ResponseStream> {
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(self.0.clone())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// The teacher (a hosted model) proposes one task about the guide's logging
/// section wherever it is shown, citing the section by its position among
/// those shown; the student (a brain model) answers `answer`.
struct Classroom {
    teacher: Arc<Teacher>,
    answer: Arc<Reply>,
}

struct Teacher;

#[async_trait::async_trait]
impl ModelProvider for Teacher {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "teacher-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let shown = serde_json::to_string(&request.messages).unwrap_or_default();
        let tasks = match shown.find(QUOTE) {
            Some(at) => {
                let position = shown[..at].matches("position\\\":").count() - 1;
                serde_json::json!([{
                    "instruction": "How many logs does the example tool keep?",
                    "subject": "example tool",
                    "reference": "the last 7 logs",
                    "evidence": [{ "section": position, "quote": QUOTE }],
                }])
            }
            None => serde_json::json!([]),
        };
        let reply = serde_json::json!({ "tasks": tasks }).to_string();
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

impl Models for Classroom {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        let provider: Arc<dyn ModelProvider> = if binding.model.contains("deepseek") {
            self.teacher.clone()
        } else {
            self.answer.clone()
        };
        Ok(Model::new(provider, "scripted/model-1"))
    }
}

/// The sentence of the template's guide the teacher's task is about.
const QUOTE: &str = "The example tool writes its log to example.log and keeps the last 7 logs";

fn classroom() -> Classroom {
    Classroom {
        teacher: Arc::new(Teacher),
        answer: Arc::new(Reply("It keeps the last 7 logs.".into())),
    }
}

/// The repository's fake services, with the models a recipe's typed calls use.
struct Fakes {
    backend: FakeBackend,
    trainer: FakeTrainer,
    models: Classroom,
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
            models: classroom(),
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
        models: Some(&fakes.models),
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
fn knowledge_learning_runs_as_written() {
    runs_as_written(
        "knowledge-learning",
        "recipes/knowledge-learning.yaml",
        &Fakes::new(&[], 0),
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
