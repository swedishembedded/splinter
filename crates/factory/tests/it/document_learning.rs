// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that teach a model what
// a set of documents says and release it only once it is measured to know
// more and to have forgotten nothing, for its clients. If your team needs
// expertise in continual learning from documents you can trust, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The training chain of document learning: a candidate continued by the
//! next training stage through a port (continued pretraining, then
//! supervised fine-tuning, with no release between), code-built retention
//! tasks `answer.collect` grades, a paired comparison of the base's and the
//! candidate's answers to the same tasks decided by the sign test, and a
//! promotion that releases a candidate only when it improved on what it was
//! trained for and lost nothing the base could do.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use splinter_core::experience::{PrivilegedKind, Task};
use splinter_core::factory::execution::ModelBinding;
use splinter_core::terms::UsagePolicy;
use splinter_factory::champion;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::recipe::ModelRef;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{fork, Factory, Services};
use splinter_knowledge::corpus::item_terms;
use splinter_knowledge::rehearsal::form_tasks;

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};
use crate::teacher_judge::{author, docs, json_of, recipe, Roles, Scripted, FACTS, MODELS};

/// The seed and size of the anchor tasks every recipe here builds.
const ANCHORS: &str = "{ seed: 7, count: 6 }";

/// The tasks `task.anchor` builds from [`ANCHORS`], by instruction, with the
/// reply that is right for each.
fn anchor_replies() -> Vec<(String, String)> {
    form_tasks(7, 6)
        .into_iter()
        .map(|task: Task| {
            let reference = task
                .privileged
                .iter()
                .find(|p| p.kind == PrivilegedKind::Reference)
                .map(|p| p.content.clone())
                .unwrap_or_default();
            let reply = if task.task.kind == "arithmetic" {
                format!("The answer is {reference}")
            } else {
                let lines: usize = reference.parse().unwrap();
                vec!["item"; lines].join("\n")
            };
            (task.instruction, reply)
        })
        .collect()
}

/// A student that knows the first `facts` of the manual's facts and, when
/// `anchors`, works the anchor tasks right.
fn student(facts: usize, anchors: bool) -> Arc<Scripted> {
    let replies = anchor_replies();
    Scripted::new(move |shown| {
        if anchors {
            if let Some((_, reply)) = replies.iter().find(|(q, _)| shown.contains(q.as_str())) {
                return reply.clone();
            }
        }
        FACTS[..facts]
            .iter()
            .find(|(_, question, ..)| shown.contains(question))
            .map_or("Nobody can say.", |(.., reference)| reference)
            .to_owned()
    })
}

/// The base student and a candidate, served under the name a trainer gives
/// an adapter, each its own scripted model.
struct Classroom {
    base: Roles,
    candidate: Arc<Scripted>,
}

impl Models for Classroom {
    fn model(
        &self,
        binding: &ModelBinding,
        thinking: Thinking,
    ) -> Result<splinter_agent::solve::Model, String> {
        if binding.model.contains(":candidate:") {
            return Ok(splinter_agent::solve::Model::new(
                self.candidate.clone(),
                format!("scripted/{}", binding.model),
            )
            .with_thinking(thinking.on));
        }
        self.base.model(binding, thinking)
    }
}

fn classroom(base: Arc<Scripted>, candidate: Arc<Scripted>) -> Classroom {
    Classroom {
        base: Roles::new([("org/author", author()), ("org/student", base)]),
        candidate,
    }
}

/// Runs `recipe` in `dir`, a run directory kept between calls.
fn run_in(
    repo: &Repo,
    recipe: &str,
    dir: &Path,
    models: &dyn Models,
    trainer: &FakeTrainer,
) -> Result<(), String> {
    let resolved = resolve(&repo.root, recipe, connections()).map_err(|e| format!("{e:?}"))?;
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(trainer),
        models: Some(models),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(&resolved, dir, services, "test").map_err(|e| e.to_string())?;
    let run = factory.run();
    run.map(|_| ()).map_err(|e| e.to_string())
}

// seed: the datasets and the training stages state theirs; nothing else draws.
const PRACTICE: &str = "  - id: practised
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
  - id: facts
    uses: dataset.project
    inputs: { answers: [$stages.practised.answers] }
    with: { target: student, seed: 13 }
  - id: text
    uses: dataset.text
    inputs: { documents: $inputs.docs }
    with: { target: student, seed: 3 }
  - id: cpt
    uses: model.train
    inputs: { dataset: $stages.text.dataset }
    with: { base: student, method: lora, params: { steps: 4, rank: 8 }, seed: 1 }
";

// seed: the training stage states its seed; the fake trainer draws nothing from it.
fn chained(steps: u32, rank: u32, start: &str) -> String {
    let stages = format!(
        "{PRACTICE}  - id: sft
    uses: model.train
    inputs: {{ dataset: $stages.facts.dataset{start} }}
    with: {{ base: student, method: lora, params: {{ steps: {steps}, rank: {rank} }}, seed: 2 }}
"
    );
    recipe(MODELS, &stages).replace("KIND", "recall")
}

const START_PORT: &str = ", start: $stages.cpt.model";

/// The second training stage is given the first's adapter to continue, and a
/// changed second stage trains again alone.
#[test]
fn a_candidate_continues_a_candidate_through_a_port() {
    let repo = docs();
    let dir = tempfile::tempdir().unwrap();
    let models = classroom(student(2, false), student(4, false));
    let trainer = FakeTrainer::default();
    run_in(
        &repo,
        &chained(6, 8, START_PORT),
        dir.path(),
        &models,
        &trainer,
    )
    .unwrap();

    let starts = trainer.starts.lock().unwrap().clone();
    assert_eq!(starts.len(), 2, "two trainings: {starts:?}");
    assert_eq!(starts[0], None, "the first starts from the base");
    let given = starts[1].clone().expect("the second continues an adapter");
    assert_eq!(
        std::fs::read(given).unwrap(),
        std::fs::read(dir.path().join("cpt/adapter.safetensors")).unwrap(),
        "it is the first stage's adapter"
    );

    // A run is locked to its recipe: the changed stage is a fork of it.
    let changed = tempfile::tempdir().unwrap();
    fork(dir.path(), changed.path()).unwrap();
    run_in(
        &repo,
        &chained(7, 8, START_PORT),
        changed.path(),
        &models,
        &trainer,
    )
    .unwrap();
    assert_eq!(
        trainer.starts.lock().unwrap().len(),
        3,
        "only the changed stage trained again"
    );
}

fn refusal(recipe: &str) -> String {
    let repo = docs();
    resolve(&repo.root, recipe, connections())
        .err()
        .map(|e| format!("{e:?}"))
        .unwrap_or_default()
}

/// A continued adapter keeps its rank in brain (a different rank is refused
/// there), and a stage that names the adapter twice is ambiguous.
#[test]
fn a_start_is_given_once_and_continued_at_its_own_rank() {
    let mismatch = refusal(&chained(6, 16, START_PORT));
    assert!(
        mismatch.contains("rank") && mismatch.contains("cpt"),
        "{mismatch}"
    );
    let twice = refusal(&chained(6, 8, START_PORT).replace(
        "params: { steps: 6, rank: 8 }, seed: 2",
        "params: { steps: 6, rank: 8 }, seed: 2, start: student",
    ));
    assert!(twice.contains("start"), "{twice}");
}

// seed: the anchor tasks are drawn from the seed they state.
fn anchored(replying: Arc<Scripted>) -> (tempfile::TempDir, Value) {
    let stages = format!(
        "  - id: anchor
    uses: task.anchor
    with: {ANCHORS}
  - id: answered
    uses: answer.collect
    foreach: $stages.anchor.tasks
    inputs: {{ task: $item }}
    with: {{ model: student }}
"
    );
    let repo = docs();
    let dir = tempfile::tempdir().unwrap();
    let models = classroom(replying, student(0, false));
    run_in(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        dir.path(),
        &models,
        &FakeTrainer::default(),
    )
    .unwrap();
    let index = json_of(&dir.path().join("answered/items.json"));
    (dir, index)
}

/// Anchor tasks are built by code, carry the kind that grades them and no
/// document's terms, and `answer.collect` grades them: a right reply passes,
/// a wrong one fails.
#[test]
fn anchor_tasks_are_graded_by_code() {
    let (dir, index) = anchored(student(0, true));
    let items = index["items"].as_array().unwrap();
    assert_eq!(items.len(), 6, "{index:#}");
    for item in items {
        let path = dir
            .path()
            .join("anchor")
            .join(item["path"].as_str().unwrap());
        assert!(path.join("kind.json").is_file(), "{}", path.display());
        assert_ne!(item_terms(&path).unwrap(), Some(UsagePolicy::RestrictedDua));
    }
    let passes = |dir: &Path, index: &Value| {
        index["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| {
                let item = dir.join("answered").join(item["path"].as_str().unwrap());
                json_of(&item.join("verdicts-0.json"))
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v["body"]["outcome"] == "pass")
            })
            .count()
    };
    assert_eq!(passes(dir.path(), &index), 6);
    let (dir, index) = anchored(student(0, false));
    assert_eq!(passes(dir.path(), &index), 0);
}

// seed: the anchor tasks are drawn from the seed they state.
/// The stages of an assessment: the training chain, the base's and the
/// candidate's answers to the exam and to the anchor tasks, and the paired
/// evaluations and the release decided over them.
fn assessed_stages(candidate_attempts: u32, promote: &str) -> String {
    format!(
        "{PRACTICE}  - id: sft
    uses: model.train
    inputs: {{ dataset: $stages.facts.dataset, start: $stages.cpt.model }}
    with: {{ base: student, method: lora, params: {{ steps: 6, rank: 8 }}, seed: 2 }}
  - id: anchor
    uses: task.anchor
    with: {ANCHORS}
  - id: base-target
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item }}
    with: {{ model: student, attempts: 8 }}
  - id: cand-target
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item, candidate: $stages.sft.model }}
    with: {{ model: student, attempts: {candidate_attempts} }}
  - id: base-anchor
    uses: answer.collect
    foreach: $stages.anchor.tasks
    inputs: {{ task: $item }}
    with: {{ model: student, attempts: 8 }}
  - id: cand-anchor
    uses: answer.collect
    foreach: $stages.anchor.tasks
    inputs: {{ task: $item, candidate: $stages.sft.model }}
    with: {{ model: student, attempts: 8 }}
  - id: eval-target
    uses: evaluation.paired
    inputs: {{ candidate: $stages.sft.model, baseline: $stages.base-target.answers, answers: $stages.cand-target.answers }}
    with: {{ decision: {{ alpha: 0.05, min_difference: 0.1 }}, purpose: target }}
  - id: eval-retention
    uses: evaluation.paired
    inputs: {{ candidate: $stages.sft.model, baseline: $stages.base-anchor.answers, answers: $stages.cand-anchor.answers }}
    with: {{ decision: {{ alpha: 0.05, min_difference: 0.1 }}, purpose: retention }}
  - id: release
    uses: promotion
    inputs: {{ evaluations: [$stages.eval-target.evaluation, $stages.eval-retention.evaluation] }}
    with: {{ {promote} }}
"
    )
}

fn assessed(
    base: Arc<Scripted>,
    candidate: Arc<Scripted>,
    candidate_attempts: u32,
    promote: &str,
) -> Repo {
    let stages = assessed_stages(candidate_attempts, promote);
    // The run directory is in the repository, where `champion:RUN` finds it.
    let repo = docs();
    let run = repo.root.join("runs/learned");
    std::fs::create_dir_all(&run).unwrap();
    let models = classroom(base, candidate);
    run_in(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &run,
        &models,
        &FakeTrainer::default(),
    )
    .unwrap();
    repo
}

fn decision(repo: &Repo, stage: &str) -> String {
    let result = json_of(
        &repo
            .root
            .join("runs/learned")
            .join(stage)
            .join("result.json"),
    );
    result["decision"].as_str().unwrap().to_owned()
}

/// Candidate answers that pass where the base's fail are an improvement, the
/// reverse is not, and a task is compared on the attempts both sides made.
#[test]
fn a_paired_evaluation_decides_by_the_sign_test_over_the_same_tasks() {
    let more = FACTS.len();
    let improved = assessed(student(2, true), student(more, true), 8, "promote: false");
    assert_eq!(decision(&improved, "eval-target"), "improved");
    assert_eq!(decision(&improved, "eval-retention"), "not_improved");
    let statistics =
        json_of(&improved.root.join("runs/learned/eval-target/result.json"))["statistics"].clone();
    assert_eq!(statistics["wins"], more - 2, "{statistics:#}");
    assert_eq!(statistics["losses"], 0, "{statistics:#}");

    let worse = assessed(student(more, true), student(2, true), 8, "promote: false");
    assert_eq!(decision(&worse, "eval-target"), "not_improved");

    // An attempt only the base made is left out; the tasks are compared on
    // the seven both made.
    let fewer = assessed(student(2, true), student(more, true), 7, "promote: false");
    assert_eq!(decision(&fewer, "eval-target"), "improved");
    let statistics =
        json_of(&fewer.root.join("runs/learned/eval-target/result.json"))["statistics"].clone();
    assert_eq!(statistics["unpaired_slots"], 0, "{statistics:#}");
    assert_eq!(statistics["paired_attempts"], 7 * more, "{statistics:#}");
}

/// The attempts of one task are not independent evidence: a candidate that
/// learned one fact, answered eight times, has one win, which no alpha the
/// run could state calls an improvement.
#[test]
fn the_attempts_of_one_task_cannot_decide_an_improvement() {
    let learned_one = assessed(student(1, true), student(2, true), 8, "promote: false");
    let result = json_of(
        &learned_one
            .root
            .join("runs/learned/eval-target/result.json"),
    );
    assert_eq!(result["statistics"]["wins"], 1, "{result:#}");
    assert_ne!(result["decision"], "improved", "{result:#}");
    assert_eq!(
        result["candidate"]["trials"],
        8 * FACTS.len(),
        "the arm still counts every attempt: {result:#}"
    );
}

/// An arm is the answers of the model it is named for: answers of the base
/// given as the candidate's, or the candidate's as the baseline's, are
/// refused rather than compared.
#[test]
fn swapped_arms_of_a_paired_evaluation_are_refused() {
    let swapped = |baseline: &str, answers: &str| {
        let stages = assessed_stages(8, "promote: false")
            .replace(
                "baseline: $stages.base-target.answers",
                &format!("baseline: $stages.{baseline}.answers"),
            )
            .replace(
                "answers: $stages.cand-target.answers",
                &format!("answers: $stages.{answers}.answers"),
            );
        let repo = docs();
        let run = repo.root.join("runs/swapped");
        std::fs::create_dir_all(&run).unwrap();
        run_in(
            &repo,
            &recipe(MODELS, &stages).replace("KIND", "recall"),
            &run,
            &classroom(student(2, true), student(4, true)),
            &FakeTrainer::default(),
        )
    };
    let why = swapped("cand-target", "base-target").unwrap_err();
    assert!(why.contains("wired wrongly"), "{why}");
    let why = swapped("cand-target", "cand-target").unwrap_err();
    assert!(why.contains("wired wrongly"), "{why}");
    swapped("base-target", "cand-target").unwrap();
}

/// Reading the material and not reading it are two conditions: arms that
/// differ in it are not compared, and arms that agree are.
#[test]
fn arms_that_differ_in_being_shown_the_material_are_refused() {
    let closed = "inputs: { task: $item, candidate: $stages.sft.model }\n    with: { model: student, attempts: 8 }";
    let compared = |base_open: bool, candidate_open: bool| {
        let open = |on: bool, text: &str| {
            if on {
                text.replacen("attempts: 8 }", "attempts: 8, open_book: true }", 1)
            } else {
                text.to_owned()
            }
        };
        let stages = assessed_stages(8, "promote: false");
        let (head, tail) = stages.split_once("  - id: base-target").unwrap();
        let (base, tail) = tail.split_once("  - id: cand-target").unwrap();
        let (candidate, rest) = tail.split_once("  - id: base-anchor").unwrap();
        assert!(candidate.contains(closed));
        let stages = format!(
            "{head}  - id: base-target{}  - id: cand-target{}  - id: base-anchor{rest}",
            open(base_open, base),
            open(candidate_open, candidate),
        );
        let repo = docs();
        let run = repo.root.join("runs/shown");
        std::fs::create_dir_all(&run).unwrap();
        run_in(
            &repo,
            &recipe(MODELS, &stages).replace("KIND", "recall"),
            &run,
            &classroom(student(2, true), student(4, true)),
            &FakeTrainer::default(),
        )
    };
    let why = compared(false, true).unwrap_err();
    assert!(why.contains("open-book"), "{why}");
    let why = compared(true, false).unwrap_err();
    assert!(why.contains("open-book"), "{why}");
    compared(true, true).unwrap();
    compared(false, false).unwrap();
}

/// A candidate is released when it improved on the target and did not
/// regress on retention, and `champion:RUN` serves it; one that lost what
/// the base could do is not released.
#[test]
fn a_candidate_is_released_only_when_it_improved_and_retained() {
    let repo = assessed(
        student(2, true),
        student(FACTS.len(), true),
        8,
        "promote: true, requires: [target, retention]",
    );
    let release = json_of(&repo.root.join("runs/learned/release/release.json"));
    assert_eq!(release["promoted"], "sft", "{release:#}");
    let served = champion::load(
        &repo.root,
        &"champion:runs/learned".parse::<ModelRef>().unwrap(),
        &splinter_factory::builtins::registry(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(served.adapter.unwrap()).unwrap(),
        std::fs::read(repo.root.join("runs/learned/sft/adapter.safetensors")).unwrap(),
        "the champion is the candidate's adapter"
    );

    let repo = assessed(
        student(2, true),
        student(FACTS.len(), false),
        8,
        "promote: true, requires: [target, retention]",
    );
    let release = json_of(&repo.root.join("runs/learned/release/release.json"));
    assert_eq!(release["promoted"], Value::Null, "{release:#}");
    let gates = &release["candidates"][0]["gates"];
    assert_eq!(gates["target"], "improved", "{release:#}");
    assert_eq!(gates["retention"], "regressed", "{release:#}");
}

/// `inner`, except that the first request `matching` shows is answered
/// `instead`: one attempt of one task goes otherwise than the rest.
fn once_otherwise(
    inner: Arc<Scripted>,
    matching: impl Fn(&str) -> bool + Send + Sync + 'static,
    instead: &'static str,
) -> Arc<Scripted> {
    let spent = AtomicBool::new(false);
    Scripted::new(move |shown| {
        if matching(shown) && !spent.swap(true, Ordering::SeqCst) {
            return instead.to_owned();
        }
        (inner.reply)(shown)
    })
}

/// What the candidate lost on retention is measured by the attempts it lost,
/// not by the tasks it lost an attempt at: a task answered right seven times
/// in eight, against eight in eight, is noise on one task of six, not
/// forgetting, and the release is not blocked by it.
#[test]
fn one_attempt_lost_on_a_retention_task_is_not_forgetting() {
    let more = FACTS.len();
    let first_anchor = anchor_replies().remove(0).0;
    let candidate = once_otherwise(
        student(more, true),
        move |shown| shown.contains(&first_anchor),
        "I do not know.",
    );
    let repo = assessed(
        student(2, true),
        candidate,
        8,
        "promote: true, requires: [target, retention]",
    );
    let result = json_of(&repo.root.join("runs/learned/eval-retention/result.json"));
    let statistics = &result["statistics"];
    assert_eq!(statistics["losses"], 1, "{statistics:#}");
    assert_eq!(statistics["unpaired_slots"], 0, "{statistics:#}");
    let release = json_of(&repo.root.join("runs/learned/release/release.json"));
    assert_eq!(
        release["candidates"][0]["gates"]["retention"], "retained",
        "{release:#}"
    );
    assert_eq!(release["promoted"], "sft", "{release:#}");
}

/// An attempt one arm left undecided leaves that attempt out, not the task:
/// the task is still paired on the attempts both arms decided.
#[test]
fn a_task_with_one_undecided_attempt_stays_paired_on_the_rest() {
    let more = FACTS.len();
    // An answer that offers the reference among alternatives is neither
    // right nor wrong by code.
    let hedged = format!("{} or 1200 rpm", FACTS[more - 1].3);
    let hedged: &'static str = Box::leak(hedged.into_boxed_str());
    let question = FACTS[more - 1].1;
    let candidate = once_otherwise(
        student(more, true),
        move |shown| shown.contains(question),
        hedged,
    );
    let repo = assessed(student(2, true), candidate, 8, "promote: false");
    let statistics =
        json_of(&repo.root.join("runs/learned/eval-target/result.json"))["statistics"].clone();
    assert_eq!(statistics["unpaired_slots"], 0, "{statistics:#}");
    assert_eq!(statistics["wins"], more - 2, "{statistics:#}");
}

/// A base that answers the facts it does not know at length, offering the
/// reference among alternatives, which code can neither pass nor fail, and
/// wrongly at every eighth request for it: the practice stage's one request
/// and the exam's eight leave at least one wrong, so every task is decided on
/// some attempt and on few.
fn long_winded_base(known: usize) -> Arc<Scripted> {
    let inner = student(known, true);
    let asked: Mutex<BTreeMap<&'static str, usize>> = Mutex::new(BTreeMap::new());
    Scripted::new(move |shown| {
        let unknown = FACTS[known..].iter().find(|(_, q, ..)| shown.contains(q));
        let Some((.., reference)) = unknown else {
            return (inner.reply)(shown);
        };
        let question = unknown.map(|f| f.1).unwrap_or_default();
        let mut asked = asked.lock().unwrap();
        let count = asked.entry(question).or_default();
        *count += 1;
        if (*count - 1).is_multiple_of(8) {
            "It is thirteen.".to_owned()
        } else {
            format!("{reference} or 1200 rpm")
        }
    })
}

/// What code cannot grade is mostly a long correct answer. A base that answers
/// seven attempts in eight so, against a candidate that answers tersely and
/// passes all eight, is compared on the one attempt both decided: a win on
/// every task that cannot be called an improvement, because the attempts left
/// out are most of what was asked.
#[test]
fn a_terse_candidate_does_not_win_over_attempts_the_base_left_undecided() {
    let more = FACTS.len();
    let repo = assessed(
        long_winded_base(2),
        student(more, true),
        8,
        "promote: true, requires: [target, retention]",
    );
    let result = json_of(&repo.root.join("runs/learned/eval-target/result.json"));
    let statistics = &result["statistics"];
    assert_eq!(statistics["unpaired_slots"], 0, "{statistics:#}");
    assert_eq!(statistics["wins"], more - 2, "{statistics:#}");
    let release = json_of(&repo.root.join("runs/learned/release/release.json"));
    assert_eq!(
        release["candidates"][0]["gates"]["target"], "inconclusive",
        "{release:#}"
    );
    assert_eq!(release["promoted"], Value::Null, "{release:#}");
    let share = statistics["unpaired_attempt_share"].as_f64().unwrap();
    assert!(share > 0.5, "{statistics:#}");
}

/// The ids of the tasks the `task.anchor` stage `with` makes.
// seed: the anchor tasks are drawn from the seed they state.
fn anchor_ids(with: &str) -> Vec<String> {
    let stages = format!("  - id: anchor\n    uses: task.anchor\n    with: {with}\n");
    let repo = docs();
    let dir = tempfile::tempdir().unwrap();
    run_in(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        dir.path(),
        &classroom(student(0, true), student(0, false)),
        &FakeTrainer::default(),
    )
    .unwrap();
    json_of(&dir.path().join("anchor/items.json"))["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap().to_owned())
        .collect()
}

/// A draw under a salt is a draw of its own from the same seed, and a draw may
/// leave out the tasks of another: what a run rehearses is never what it
/// measures retention on, whatever the arithmetic of two draws turns up.
#[test]
fn a_salted_anchor_draw_leaves_out_the_tasks_of_the_draw_it_excludes() {
    let measured = anchor_ids("{ seed: 7, count: 24 }");
    let salted = anchor_ids("{ seed: 7, count: 24, salt: replay }");
    assert_eq!(salted.len(), 24, "{salted:?}");
    assert_ne!(salted, measured, "the salt changes the draw");
    let excluded =
        anchor_ids("{ seed: 7, count: 24, salt: replay, exclude: { seed: 7, count: 24 } }");
    assert!(!excluded.is_empty());
    assert!(
        excluded.iter().all(|id| !measured.contains(id)),
        "{excluded:?} against {measured:?}"
    );
    // Excluding a draw from itself leaves nothing.
    assert!(anchor_ids("{ seed: 7, count: 24, exclude: { seed: 7, count: 24 } }").is_empty());
}

/// A replay that leaves out the retention anchors and still rehearses both
/// kinds leaves retention nothing it was not rehearsed on: the stage refuses
/// it, and accepts a draw that leaves a kind out.
#[test]
fn a_replay_draw_that_rehearses_every_anchor_kind_is_refused() {
    let anchor = splinter_factory::builtins::registry();
    let check = |with: serde_json::Value| anchor.get("task.anchor").unwrap().check(&with);
    // seed: the draw states its seed; the check never draws.
    let held_out = serde_json::json!({ "seed": 7, "count": 24 });
    let refused = check(serde_json::json!({
        "seed": 7, "count": 24, "salt": "replay",
        "kinds": ["arithmetic", "format"], "exclude": held_out,
    }))
    .unwrap_err();
    assert!(
        refused.contains("arithmetic") && refused.contains("format"),
        "{refused}"
    );
    assert!(check(serde_json::json!({
        "seed": 7, "count": 24, "salt": "replay", "kinds": ["arithmetic"], "exclude": held_out,
    }))
    .is_ok());
    // Without a draw held out, every kind is a draw like any other.
    assert!(check(serde_json::json!({
        "seed": 7, "count": 24, "kinds": ["arithmetic", "format"],
    }))
    .is_ok());
}

/// The kinds of the tasks the `task.anchor` stage `with` makes.
// seed: the anchor tasks are drawn from the seed they state.
fn anchor_kinds(with: &str) -> Vec<String> {
    let stages = format!("  - id: anchor\n    uses: task.anchor\n    with: {with}\n");
    let repo = docs();
    let dir = tempfile::tempdir().unwrap();
    run_in(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        dir.path(),
        &classroom(student(0, true), student(0, false)),
        &FakeTrainer::default(),
    )
    .unwrap();
    json_of(&dir.path().join("anchor/items.json"))["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            let task = json_of(
                &dir.path()
                    .join("anchor")
                    .join(item["path"].as_str().unwrap())
                    .join("task.json"),
            );
            task["task"]["kind"].as_str().unwrap().to_owned()
        })
        .collect()
}

/// A draw may be limited to some of the anchor kinds, so that a run can
/// rehearse one kind and leave the other to the retention it is measured on;
/// it still makes as many tasks as it is asked for.
#[test]
fn an_anchor_draw_limited_to_a_kind_makes_only_that_kind_and_as_many_as_asked() {
    let kinds = anchor_kinds("{ seed: 7, count: 12, kinds: [arithmetic] }");
    assert_eq!(kinds.len(), 12, "{kinds:?}");
    assert!(kinds.iter().all(|k| k == "arithmetic"), "{kinds:?}");
    let both = anchor_kinds("{ seed: 7, count: 12 }");
    assert!(both.iter().any(|k| k == "format"), "{both:?}");
}
