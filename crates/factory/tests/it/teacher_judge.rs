// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines in which a model's opinion
// enters a training set only where it has been measured against code, for its
// clients. If your team needs expertise in calibrated model judges and
// teacher-student distillation, you can procure our services by sending an
// email to info@swedishembedded.com.

//! One answering operation, three uses: a teacher's solve shown the evidence,
//! a judge that grades only what code cannot and only where it was measured
//! precise, and the answers of a trained candidate. A judged pass reaches a
//! training set only when the dataset says it may, and then names the
//! calibration it rests on; a document under a data use agreement is never
//! sent to a judge that is not local.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use splinter_agent::judge::{PRODUCER, VERSION};
use splinter_agent::solve::Model;
use splinter_core::annotation::Producer;
use splinter_core::digest::Digest;
use splinter_core::factory::execution::ModelBinding;
use splinter_eval::verifiers::calibration::Calibration;
use splinter_factory::execute::Models;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, RunManifest, Services};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

/// What a model is shown, as one text, and what it says to it.
type Reply = dyn Fn(&str) -> String + Send + Sync;

/// A model whose reply is a function of everything it was shown, and which
/// remembers what it was shown.
pub(crate) struct Scripted {
    reply: Box<Reply>,
    seen: Mutex<Vec<String>>,
}

impl Scripted {
    pub(crate) fn new(reply: impl Fn(&str) -> String + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            reply: Box::new(reply),
            seen: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn seen(&self) -> Vec<String> {
        self.seen.lock().unwrap().clone()
    }
}

/// Every string of `value`, one per line.
fn strings(value: &Value, out: &mut String) {
    match value {
        Value::String(text) => {
            out.push_str(text);
            out.push('\n');
        }
        Value::Array(items) => items.iter().for_each(|v| strings(v, out)),
        Value::Object(map) => map.values().for_each(|v| strings(v, out)),
        _ => {}
    }
}

#[async_trait::async_trait]
impl ModelProvider for Scripted {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "model-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let mut shown = String::new();
        strings(
            &serde_json::to_value(&request.messages).unwrap_or_default(),
            &mut shown,
        );
        self.seen.lock().unwrap().push(shown.clone());
        let reply = (self.reply)(&shown);
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// The models of a classroom by the name a role is bound to; a candidate
/// served from a model is the model's. The identity a model is known by is
/// its binding's.
pub(crate) struct Roles {
    models: BTreeMap<&'static str, Arc<Scripted>>,
    served: Mutex<Vec<String>>,
}

impl Roles {
    pub(crate) fn new(models: impl IntoIterator<Item = (&'static str, Arc<Scripted>)>) -> Self {
        Self {
            models: models.into_iter().collect(),
            served: Mutex::new(Vec::new()),
        }
    }

    fn served(&self) -> Vec<String> {
        self.served.lock().unwrap().clone()
    }
}

impl Models for Roles {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        self.served.lock().unwrap().push(binding.model.clone());
        let name = binding
            .model
            .split(":candidate:")
            .next()
            .unwrap_or_default();
        let provider = self
            .models
            .get(name)
            .ok_or_else(|| format!("no scripted model {name}"))?;
        Ok(Model::new(
            provider.clone(),
            format!("scripted/{}", binding.model),
        ))
    }
}

/// What a plant manual states, one sentence a section, with the question
/// each answers, its subject and the reference.
pub(crate) const FACTS: [(&str, &str, &str, &str); 4] = [
    (
        "The pump runs at 1450 rpm under full load.",
        "At what speed does the pump run under full load?",
        "pump",
        "1450 rpm",
    ),
    (
        "The pump seals must be replaced every 2000 hours of operation.",
        "How often must the pump seals be replaced?",
        "pump seals",
        "2000 hours",
    ),
    (
        "The relief valve opens at 6 bar.",
        "At what pressure does the relief valve open?",
        "relief valve",
        "6 bar",
    ),
    (
        "The intake filter is cleaned every Monday morning.",
        "When is the intake filter cleaned?",
        "intake filter",
        "every Monday morning",
    ),
];

fn manual() -> String {
    FACTS.map(|(fact, ..)| fact).join("\n\n") + "\n"
}

/// A generator that writes one recall task for each sentence it is shown.
pub(crate) fn author() -> Arc<Scripted> {
    Scripted::new(|shown| {
        let tasks: Vec<Value> = FACTS
            .iter()
            .filter(|(fact, ..)| shown.contains(fact))
            .enumerate()
            .map(|(position, (fact, question, subject, reference))| {
                json!({
                    "instruction": question,
                    "reference": reference,
                    "subject": subject,
                    "evidence": [{ "section": position, "quote": fact }],
                })
            })
            .collect();
        json!({ "tasks": tasks }).to_string()
    })
}

/// A generator that writes one counterexample task, which only a judge grades.
fn counter_author() -> Arc<Scripted> {
    Scripted::new(|_| {
        json!({ "tasks": [{
            "instruction": "Someone claims that the pump never runs faster than 900 rpm under full load. Give a counterexample.",
            "subject": "the pump",
            "reference": "The pump runs at 1450 rpm under full load.",
            "evidence": [{ "section": 0, "quote": "The pump runs at 1450 rpm under full load." }],
        }]})
        .to_string()
    })
}

/// A student that knows the answer to the first two questions only.
pub(crate) fn student() -> Arc<Scripted> {
    Scripted::new(|shown| {
        FACTS[..2]
            .iter()
            .find(|(_, question, ..)| shown.contains(question))
            .map_or("Nobody can say.", |(.., reference)| reference)
            .to_owned()
    })
}

/// The text between `after` and the next blank line of `shown`.
pub(crate) fn section<'a>(shown: &'a str, after: &str) -> &'a str {
    shown
        .split_once(after)
        .map_or("", |(_, rest)| {
            rest.split("\n\n").next().unwrap_or_default()
        })
        .trim()
}

/// A judge that passes an answer that holds its reference and fails any
/// other: right every time.
pub(crate) fn exact_judge() -> Arc<Scripted> {
    Scripted::new(|shown| {
        let (reference, answer) = (section(shown, "REFERENCE:"), section(shown, "ANSWER:"));
        if answer.contains(reference) {
            "PASS it says what the reference says".into()
        } else {
            "FAIL it does not".into()
        }
    })
}

/// A judge that passes everything.
fn generous_judge() -> Arc<Scripted> {
    Scripted::new(|_| "PASS it is fine".into())
}

pub(crate) fn docs() -> Repo {
    let repo = Repo::new();
    repo.write("docs/manual.txt", &manual());
    repo
}

/// A calibration of the judge bound to `org/judge`, as a person's
/// `judge calibrate` would write it, with the given precision on passes.
fn calibration_file(repo: &Repo, precision_pass: f64) -> Digest {
    let id = Digest::of(format!("measured {precision_pass}").as_bytes());
    let calibration = Calibration {
        id: id.clone(),
        producer: Producer {
            name: format!("{PRODUCER}:scripted/org/judge"),
            version: VERSION.into(),
        },
        n: 40,
        precision_pass: Some(precision_pass),
        precision_fail: Some(1.0),
        abstain_rate: Some(0.0),
    };
    repo.write(
        "calibration/calibration.json",
        &serde_json::to_string_pretty(&calibration).unwrap(),
    );
    id
}

pub(crate) const MODELS: &str = "models:
  author: \"hosted:org/author\"
  student: \"brain:org/student\"
  tutor: \"hosted:org/tutor\"
  judge: \"hosted:org/judge\"
";

/// A recipe over the manual (and a calibration, when stages name one).
pub(crate) fn recipe(models: &str, stages: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: teacher-judge
inputs:
  docs: {{ kind: files, path: docs }}
  calibration: {{ kind: files, path: calibration }}
{models}stages:
  - id: generated
    uses: task.generate
    inputs: {{ documents: $inputs.docs }}
    with: {{ model: author, kinds: [KIND] }}
{stages}"
    )
}

pub(crate) fn run(
    repo: &Repo,
    recipe: &str,
    roles: &Roles,
    trainer: Option<&FakeTrainer>,
) -> (tempfile::TempDir, Result<RunManifest, String>) {
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        backend: &backend,
        trainer: trainer.map(|t| t as &dyn splinter_factory::training::Trainer),
        models: Some(roles),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    let result = Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .map_err(|e| e.to_string());
    (dir, result)
}

pub(crate) fn json_of(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("{}: {e}", path.display());
    }))
    .unwrap()
}

/// The answer items of `stage` in the run at `dir`, by task id.
fn items(dir: &Path, stage: &str) -> Vec<(String, std::path::PathBuf)> {
    json_of(&dir.join(stage).join("items.json"))["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            (
                i["id"].as_str().unwrap().to_owned(),
                dir.join(stage).join(i["path"].as_str().unwrap()),
            )
        })
        .collect()
}

/// The verdict of the producer named `producer` on attempt 0 of the item.
fn verdict(item: &Path, producer: &str) -> String {
    let verdicts = json_of(&item.join("verdicts-0.json"));
    let found = verdicts
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["producer"]["name"] == producer)
        .unwrap_or_else(|| panic!("no verdict of {producer} in {verdicts:#}"));
    found["body"]["outcome"].as_str().unwrap().to_owned()
}

// seed: a dataset stage states its seed; one record has no split to draw.
const TAUGHT: &str = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher }
  - id: sft
    uses: dataset.project
    inputs: { answers: [$stages.taught.answers] }
    with: { target: student, seed: 13 }
";

/// A teacher is shown the task's evidence beside the instruction and is
/// recorded as a teacher; the student learns from its answer under the
/// instruction alone.
#[test]
fn a_teachers_answer_is_prompted_with_the_evidence_and_taught_without_it() {
    let repo = docs();
    let tutor = Scripted::new(|_| FACTS[0].3.to_owned());
    let roles = Roles::new([
        ("org/author", author()),
        ("org/tutor", tutor.clone()),
        ("org/student", student()),
    ]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, TAUGHT).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();

    // Every question the teacher was asked carried the material it rests on.
    let asked: Vec<String> = tutor.seen();
    assert_eq!(asked.len(), 4, "{asked:?}");
    for prompt in &asked {
        assert!(prompt.contains("Reference material:"), "{prompt}");
    }
    assert!(
        asked
            .iter()
            .any(|p| p.contains(FACTS[1].0) && p.contains(FACTS[1].1)),
        "the evidence of a task is shown beside its question"
    );

    let taught = items(dir.path(), "taught");
    assert_eq!(taught.len(), 4);
    for (_, item) in &taught {
        let experience = json_of(&item.join("experience-0.json"));
        assert_eq!(experience["provenance"]["teacher"], true, "{experience}");
        assert!(item.join("usage-0.json").is_file(), "tokens are recorded");
    }

    // The one answer that is right is an SFT record of the instruction
    // alone and the answer.
    let train = std::fs::read_to_string(dir.path().join("sft/train.jsonl")).unwrap();
    let records: Vec<Value> = train
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.len(), 1, "{train}");
    assert!(!train.contains("Reference material"), "{train}");
    let messages = records[0]["messages"].as_array().unwrap();
    assert!(
        messages
            .iter()
            .any(|m| m["role"] == "user" && m["content"] == FACTS[0].1),
        "{train}"
    );
    assert!(messages
        .iter()
        .any(|m| m["train"] == true && m["content"] == FACTS[0].3));
}

/// A reward dataset compares a student with itself: a teacher's solve, shown
/// the evidence, is no attempt of the policy and enters none.
#[test]
fn a_teachers_answer_never_enters_a_reward_dataset() {
    let repo = docs();
    let roles = Roles::new([
        ("org/author", author()),
        ("org/tutor", Scripted::new(|_| FACTS[0].3.to_owned())),
        ("org/student", student()),
    ]);
    // seed: a dataset stage states its seed; the records are not split.
    let stages = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, role: teacher }
  - id: practised
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
  - id: reward
    uses: dataset.project
    inputs: { answers: [$stages.taught.answers, $stages.practised.answers] }
    with: { objective: feedback, target: student, seed: 13 }
";
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, stages).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    let accepted = std::fs::read_to_string(dir.path().join("reward/accepted.jsonl")).unwrap();
    assert!(accepted.contains("practised"), "{accepted}");
    assert!(!accepted.contains("taught"), "{accepted}");
    let excluded = std::fs::read_to_string(dir.path().join("reward/excluded.jsonl")).unwrap();
    assert!(excluded.contains("teacher_solve"), "{excluded}");
}

const JUDGED: &str = "  - id: judged
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item, calibration: $inputs.calibration }
    with: { model: student, judge: judge, min_precision: 0.9 }
";

/// The verdict a judge gave the one counterexample answer, by the producer's
/// name, under a calibration whose precision on passes is `precision`.
fn judged_under(precision: f64) -> (tempfile::TempDir, String) {
    let repo = docs();
    calibration_file(&repo, precision);
    let roles = Roles::new([
        ("org/author", counter_author()),
        (
            "org/student",
            Scripted::new(|_| "The pump runs at 1450 rpm.".into()),
        ),
        ("org/judge", generous_judge()),
    ]);
    let (dir, result) = run(
        &repo,
        &recipe(MODELS, JUDGED).replace("KIND", "counterexample"),
        &roles,
        None,
    );
    result.unwrap();
    let name = format!("{PRODUCER}:scripted/org/judge+calibrated");
    let outcome = verdict(&items(dir.path(), "judged")[0].1, &name);
    (dir, outcome)
}

/// A kind only a judge grades is kept with the judge's verdict where the
/// judge was measured precise enough, and abstained on where it was not.
#[test]
fn a_judged_verdict_stands_only_above_the_calibrated_precision() {
    let (_, kept) = judged_under(0.95);
    assert_eq!(kept, "pass");
    let (_, abstained) = judged_under(0.5);
    assert_eq!(abstained, "abstain");
}

/// A judge is another model than the one it grades, whatever role names it:
/// validation refuses a judge bound to the student's model, to the teacher's,
/// and to the model of the answers it is calibrated on, before anything runs.
#[test]
fn a_judge_bound_to_the_model_it_grades_is_refused_by_validation() {
    let repo = docs();
    calibration_file(&repo, 0.95);
    let refused = |models: &str, stages: &str, mentions: &str| {
        let why = resolve(
            &repo.root,
            &recipe(models, stages).replace("KIND", "counterexample"),
            connections(),
        )
        .expect_err("validation refuses it")
        .to_string();
        assert!(why.contains("judge") && why.contains(mentions), "{why}");
    };
    // The student's own model under the judge's role.
    refused(
        &MODELS.replace("hosted:org/judge", "brain:org/student"),
        JUDGED,
        "model that answers",
    );
    // The teacher's model, which a stage that makes the teacher's answers
    // grades with.
    let teacher = "  - id: taught
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item, calibration: $inputs.calibration }
    with: { model: tutor, role: teacher, judge: judge, min_precision: 0.9 }
";
    refused(
        &MODELS.replace("hosted:org/judge", "hosted:org/tutor"),
        teacher,
        "model that answers",
    );
    // The model of the answers it is measured on.
    refused(
        &MODELS.replace("hosted:org/judge", "brain:org/student"),
        CALIBRATED,
        "answers it is measured on",
    );
}

// seed: a dataset stage states its seed; one record has no split to draw.
const JUDGED_SFT: &str = "  - id: sft
    uses: dataset.project
    inputs: { answers: [$stages.judged.answers] }
    with: { target: student, seed: 13 MIN }
";

/// A judge's opinion trains nothing unless the dataset says it may; then each
/// record names the calibration its verdict rests on.
#[test]
fn judged_passes_enter_an_sft_dataset_only_under_min_strength_judged() {
    let repo = docs();
    let id = calibration_file(&repo, 0.95);
    let roles = Roles::new([
        ("org/author", counter_author()),
        (
            "org/student",
            Scripted::new(|_| "The pump runs at 1450 rpm.".into()),
        ),
        ("org/judge", generous_judge()),
    ]);
    let default = recipe(
        MODELS,
        &format!("{JUDGED}{}", JUDGED_SFT.replace(" MIN", "")),
    )
    .replace("KIND", "counterexample");
    let (_, result) = run(&repo, &default, &roles, None);
    let why = result.unwrap_err();
    assert!(why.contains("no record"), "{why}");

    let judged = recipe(
        MODELS,
        &format!(
            "{JUDGED}{}",
            JUDGED_SFT.replace(" MIN", ", min_strength: judged")
        ),
    )
    .replace("KIND", "counterexample");
    let (dir, result) = run(&repo, &judged, &roles, None);
    result.unwrap();
    let train = std::fs::read_to_string(dir.path().join("sft/train.jsonl")).unwrap();
    assert_eq!(train.lines().count(), 1, "{train}");
    assert!(
        train.contains(&id.to_string()),
        "the record names {id}: {train}"
    );
    let supervision = std::fs::read_to_string(dir.path().join("sft/supervision.jsonl")).unwrap();
    assert!(supervision.contains(&id.to_string()), "{supervision}");
}

/// An answer stage bound to a candidate asks the candidate's adapter, served
/// from the stage's model, and another candidate is another stage.
#[test]
fn an_answer_stage_bound_to_a_candidate_asks_the_served_adapter() {
    let repo = docs();
    // seed: the dataset and the training stage state their seeds; nothing here draws.
    let stages = |rank: u32| {
        format!(
            "  - id: practised
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item }}
    with: {{ model: student }}
  - id: sft
    uses: dataset.project
    inputs: {{ answers: [$stages.practised.answers] }}
    with: {{ target: student, seed: 13 }}
  - id: lora
    uses: model.train
    inputs: {{ dataset: $stages.sft.dataset }}
    with: {{ base: student, method: lora, params: {{ rank: {rank} }}, seed: 1 }}
  - id: exam
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item, candidate: $stages.lora.model }}
    with: {{ model: student }}
"
        )
    };
    let attempt = |rank: u32| {
        let roles = Roles::new([("org/author", author()), ("org/student", student())]);
        let trainer = FakeTrainer::default();
        let (dir, result) = run(
            &repo,
            &recipe(MODELS, &stages(rank)).replace("KIND", "recall"),
            &roles,
            Some(&trainer),
        );
        (dir, result.unwrap(), roles)
    };
    let (dir, manifest, roles) = attempt(8);
    assert!(
        roles.served().iter().any(|m| m.contains(":candidate:")),
        "the stage reached its model through the adapter: {:?}",
        roles.served()
    );
    let exam = items(dir.path(), "exam");
    assert_eq!(exam.len(), 4);
    let solver = json_of(&exam[0].1.join("experience-0.json"))["provenance"]["solver"].clone();
    assert!(solver.as_str().unwrap().contains(":candidate:"), "{solver}");
    let practised = json_of(
        &items(dir.path(), "practised")[0]
            .1
            .join("experience-0.json"),
    );
    assert!(!practised["provenance"]["solver"]
        .as_str()
        .unwrap()
        .contains(":candidate:"));

    let (_, other, _) = attempt(16);
    let identity = |m: &RunManifest, key: &str| {
        m.stages
            .iter()
            .find(|s| s.key == key)
            .unwrap()
            .stage
            .clone()
    };
    assert_ne!(identity(&manifest, "exam"), identity(&other, "exam"));
}

// seed: the calibration states the seed of its draw; the answers are all taken.
const CALIBRATED: &str = "  - id: answered
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
  - id: calibrated
    uses: judge.calibrate
    inputs: { answers: [$stages.answered.answers] }
    with: { judge: judge, seed: 3, min_passes: 2, min_fails: 2 }
";

/// A judge is measured on the answers code already graded: its precision is
/// the share of its passes and of its fails that code agrees with.
#[test]
fn a_judge_is_calibrated_against_the_verdicts_of_code() {
    let measured = |judge: Arc<Scripted>| {
        let repo = docs();
        let roles = Roles::new([
            ("org/author", author()),
            ("org/student", student()),
            ("org/judge", judge),
        ]);
        let (dir, result) = run(
            &repo,
            &recipe(MODELS, CALIBRATED).replace("KIND", "recall"),
            &roles,
            None,
        );
        result.unwrap();
        let calibration = json_of(&dir.path().join("calibrated/calibration.json"));
        let lines = std::fs::read_to_string(dir.path().join("calibrated/measurements.jsonl"))
            .unwrap()
            .lines()
            .count();
        (calibration, lines)
    };
    let (exact, lines) = measured(exact_judge());
    assert_eq!(exact["n"], 4);
    assert_eq!(lines, 4);
    assert_eq!(exact["precision_pass"], 1.0);
    assert_eq!(exact["precision_fail"], 1.0);
    assert_eq!(
        exact["producer"]["name"],
        format!("{PRODUCER}:scripted/org/judge")
    );

    // A judge that passes everything is right on half its passes, and
    // never fails anything.
    let (generous, _) = measured(generous_judge());
    assert_eq!(generous["precision_pass"], 0.5);
    assert!(generous["precision_fail"].is_null(), "{generous}");
}

/// A calibration that rests on fewer passes or fails than stated is no
/// measurement: the stage is refused.
#[test]
fn a_calibration_without_enough_passes_and_fails_is_refused() {
    let repo = docs();
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", student()),
        ("org/judge", exact_judge()),
    ]);
    let stages = CALIBRATED.replace("min_passes: 2", "min_passes: 3");
    let (_, result) = run(
        &repo,
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &roles,
        None,
    );
    let why = result.unwrap_err();
    assert!(why.contains("passes") && why.contains('3'), "{why}");
}

/// A document under a data use agreement is never sent to a judge that is
/// not local, whether it grades the answers or is measured on them.
#[test]
fn a_restricted_documents_answers_are_never_sent_to_a_hosted_judge() {
    let repo = Repo::new();
    repo.write("docs/manual.txt", &manual());
    repo.write(
        "docs/manifest.jsonl",
        "{\"path\": \"manual.txt\", \"usage_policy\": \"restricted_DUA\"}\n",
    );
    calibration_file(&repo, 0.95);
    let local = MODELS
        .replace("hosted:org/author", "brain:org/author")
        .replace("hosted:org/tutor", "brain:org/tutor");
    let judge = generous_judge();
    let roles = Roles::new([
        ("org/author", author()),
        ("org/student", student()),
        ("org/judge", judge.clone()),
    ]);
    let calibrated = recipe(&local, CALIBRATED).replace("KIND", "recall");
    let (_, result) = run(&repo, &calibrated, &roles, None);
    let why = result.unwrap_err();
    assert!(why.contains("judge") && why.contains("hosted"), "{why}");
    assert!(judge.seen().is_empty(), "nothing was sent to the judge");

    let graded = recipe(&local, JUDGED).replace("KIND", "recall");
    let (_, result) = run(&repo, &graded, &roles, None);
    let why = result.unwrap_err();
    assert!(why.contains("judge") && why.contains("hosted"), "{why}");
    assert!(judge.seen().is_empty(), "nothing was sent to the judge");

    // A judge on this machine is sent it.
    let on_machine = local.replace("hosted:org/judge", "brain:org/judge");
    let (dir, result) = run(
        &repo,
        &recipe(&on_machine, CALIBRATED).replace("KIND", "recall"),
        &roles,
        None,
    );
    result.unwrap();
    assert!(!judge.seen().is_empty());
    assert!(dir.path().join("calibrated/calibration.json").is_file());
}
