// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate with one command, for
// its clients. If your team needs expertise in teaching models what your
// documents say, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The document-learning template, executed: `init` writes it, its recipe is
//! run end to end on the repository's fake services (scripted models and a
//! scripted trainer) as its own comments tell a user to run it, and what each
//! stage made is read from the run directory, as a user reads it: the
//! datasets, the candidate, the paired evaluations and the release; the
//! rehearsal of anchor tasks the supervised stage trains beside; and the end
//! of a run whose dataset is below the record floor.

use std::sync::Arc;

use serde_json::Value;
use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::Models;
use splinter_factory::resolve::resolve;
use splinter_factory::run::dataset::dataset_of;
use splinter_factory::run::training::candidate_of;
use splinter_factory::run::{verify, Factory, RunManifest, Services};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::connections;
use crate::teacher_judge::{exact_judge, Roles, Scripted};
use crate::template_runs::{assert_run_of, run_text, written, Fakes};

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
    document_student_on(all, true)
}

/// [`document_student`]; `anchors_pass` false fails every anchor task, the
/// retention ones and the ones the supervised stage would rehearse.
fn document_student_on(all: bool, anchors_pass: bool) -> Arc<Scripted> {
    let mut anchors = Vec::new();
    if anchors_pass {
        // The retention anchors and the anchor tasks the supervised stage rehearses.
        anchors = anchor_replies(TEMPLATE_SEED, 24);
        anchors.extend(anchor_replies(
            splinter_knowledge::rehearsal::salted_seed(TEMPLATE_SEED, "replay"),
            48,
        ));
    }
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
    let learned = document_learning_with(|recipe| recipe.to_owned());
    (learned.repo, learned.out, learned.starts)
}

/// A run of the document template and what its trainer was asked.
struct Learned {
    repo: tempfile::TempDir,
    out: std::path::PathBuf,
    manifest: RunManifest,
    /// The adapter each training request continued.
    starts: Vec<Option<std::path::PathBuf>>,
    /// The replayed record files and share of each training request.
    replayed: Vec<(usize, Option<f32>)>,
    /// How many training requests were made.
    trained: usize,
    /// The parameters of each training request.
    params: Vec<serde_json::Value>,
    /// The training records of each training request's own dataset.
    train_records: Vec<usize>,
}

/// [`document_learning`] over the template's recipe as `edit` changes it.
fn document_learning_with(edit: impl Fn(&str) -> String) -> Learned {
    document_learning_of(document_student_on(false, true), edit)
}

/// [`document_learning_with`] over a base that answers as `base` scripts.
fn document_learning_of(base: Arc<Scripted>, edit: impl Fn(&str) -> String) -> Learned {
    document_learning_judged(exact_judge(), base, edit)
}

/// [`document_learning_of`] with the judge the caller holds, to read what it was asked.
fn document_learning_judged(
    judge: Arc<Scripted>,
    base: Arc<Scripted>,
    edit: impl Fn(&str) -> String,
) -> Learned {
    let repo = written("document-learning");
    let classroom = DocumentClassroom {
        roles: Roles::new([
            ("deepseek/deepseek-v4.1-flash", document_teacher()),
            ("inclusionai/ling-3.0-flash", judge),
            ("Qwen/Qwen3-4B", base),
        ]),
        candidate: document_student(true),
    };
    let fakes = Fakes {
        models: Some(Box::new(classroom)),
        ..Fakes::new(&[], 0)
    };
    let out = repo.path().join("runs/document-learning");
    let recipe = "recipes/document-learning.yaml";
    let text = edit(&std::fs::read_to_string(repo.path().join(recipe)).unwrap());
    let manifest = run_text(repo.path(), &text, &out, &fakes);
    assert_run_of(&text, &out);
    let starts = fakes.trainer.starts.lock().unwrap().clone();
    let replayed = fakes.trainer.replayed.lock().unwrap().clone();
    let params = fakes.trainer.trained.lock().unwrap().clone();
    let train_records = fakes.trainer.train_records.lock().unwrap().clone();
    let trained = params.len();
    Learned {
        repo,
        out,
        manifest,
        starts,
        replayed,
        trained,
        params,
        train_records,
    }
}

/// The document template runs as its recipe says: every dataset is made, a
/// candidate is trained from the verified answers (continued pretraining is
/// off until it is measured to help), three paired evaluations decide it, and
/// it is released.
#[test]
fn document_learning_runs_as_written_to_a_release() {
    let (_repo, out, starts) = document_learning();
    let read = |path: &str| -> Value {
        serde_json::from_slice(&std::fs::read(out.join(path)).unwrap())
            .unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    for dataset in ["sft", "preference", "policy"] {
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
    assert!(out.join("learn.datasets.sft_export/export.json").is_file());
    assert!(candidate_of(&out.join("learn.sft_train")).is_ok());
    assert!(!out.join("learn.cpt_train").exists());
    assert_eq!(starts, [None], "one training request, from the base");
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

/// With continued pretraining asked for, the supervised stage continues the
/// adapter the documents trained, and the continued-pretraining dataset and
/// its export are made.
#[test]
fn continued_pretraining_asked_for_trains_first_and_the_supervised_stage_continues_it() {
    let learned = document_learning_with(with_continued_pretraining);
    let out = &learned.out;
    for dataset in ["cpt", "cpt_export"] {
        assert!(
            out.join(format!("learn.datasets.{dataset}")).is_dir(),
            "{dataset}"
        );
    }
    for stage in ["learn.cpt_train", "learn.sft_train"] {
        assert!(candidate_of(&out.join(stage)).is_ok(), "{stage}");
    }
    assert_eq!(learned.starts.len(), 2, "{:?}", learned.starts);
    assert_eq!(learned.starts[0], None);
    assert_eq!(
        std::fs::read(learned.starts[1].clone().unwrap()).unwrap(),
        std::fs::read(out.join("learn.cpt_train/adapter.safetensors")).unwrap()
    );
}

/// The template's recipe with continued pretraining asked for.
fn with_continued_pretraining(recipe: &str) -> String {
    recipe.replace("practice: true,", "practice: true, cpt: true,")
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
    let learned = document_learning_with(with_continued_pretraining);
    let out = learned.out;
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
    for stage in ["sft", "preference", "policy", "sft_export"] {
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

/// The supervised stage rehearses the base's own code-verified answers to
/// anchor tasks, at the share the workflow states, and the tasks it
/// rehearses are not the retention anchors the candidate is measured on.
#[test]
fn the_supervised_stage_rehearses_anchor_tasks_that_retention_does_not_ask() {
    let learned = document_learning_with(|recipe| recipe.to_owned());
    let (out, replayed) = (&learned.out, &learned.replayed);
    assert_eq!(replayed.len(), 1, "{replayed:?}");
    assert!(
        replayed[0].0 >= 1 && replayed[0].1 == Some(0.3),
        "{replayed:?}"
    );
    let replay = std::fs::read_to_string(out.join("learn.replay/train.jsonl")).unwrap();
    assert!(replay.lines().count() >= 1, "the base passed anchor tasks");
    let anchors = out.join("learn.assessment.anchor");
    let index: Value =
        serde_json::from_slice(&std::fs::read(anchors.join("items.json")).unwrap()).unwrap();
    for item in index["items"].as_array().unwrap() {
        let task: Value = serde_json::from_slice(
            &std::fs::read(
                anchors
                    .join(item["path"].as_str().unwrap())
                    .join("task.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let instruction = task["instruction"].as_str().unwrap();
        assert!(
            !replay.contains(instruction),
            "retention task {instruction:?} is rehearsed"
        );
    }
}

/// The replay rehearses one anchor kind and never the other, which retention
/// keeps apart: retention is reported for each kind, so that the loss on what
/// was never rehearsed is read on its own and not averaged with what was.
#[test]
fn the_replay_never_holds_the_kind_retention_keeps_apart_and_retention_is_reported_by_kind() {
    let learned = document_learning_with(|recipe| recipe.to_owned());
    let out = &learned.out;
    let kind_of = |stage: &str, path: &str| -> String {
        let task: Value = serde_json::from_slice(
            &std::fs::read(out.join(stage).join(path).join("task.json")).unwrap(),
        )
        .unwrap();
        task["task"]["kind"].as_str().unwrap().to_owned()
    };
    let index: Value =
        serde_json::from_slice(&std::fs::read(out.join("learn.replay_tasks/items.json")).unwrap())
            .unwrap();
    let rehearsed: std::collections::BTreeSet<String> = index["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| kind_of("learn.replay_tasks", item["path"].as_str().unwrap()))
        .collect();
    assert_eq!(
        rehearsed.iter().map(String::as_str).collect::<Vec<_>>(),
        ["arithmetic"],
        "the replay holds a kind retention keeps apart"
    );
    let retention: Value = serde_json::from_slice(
        &std::fs::read(out.join("learn.assessment.retention/result.json")).unwrap(),
    )
    .unwrap();
    let by_kind = &retention["statistics"]["by_kind"];
    for kind in ["arithmetic", "format"] {
        assert!(
            by_kind[kind]["tasks"].as_u64().unwrap() > 0
                && by_kind[kind]["pass_rate_difference"].is_number(),
            "{kind}: {by_kind:#}"
        );
    }
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("| format |"), "{report}");
}

/// Code decides fewer passes than a calibration needs: the run does not fail
/// for it. The judge is left uncalibrated, so every gate that reads the
/// calibration treats it as abstaining on both outcomes and it is never
/// asked; the run goes on through its datasets and assessments, and its
/// report says that the judge was not calibrated, on how many labels, and how
/// many it would need.
#[test]
fn too_few_code_decided_labels_leave_the_judge_uncalibrated_and_unasked_not_the_run_failed() {
    let judge = exact_judge();
    let learned =
        document_learning_judged(judge.clone(), document_student_on(false, true), |recipe| {
            recipe.replace("calibration_labels: 4", "calibration_labels: 1000")
        });
    assert!(
        judge.seen().is_empty(),
        "the uncalibrated judge was asked {} times",
        judge.seen().len()
    );
    assert_eq!(learned.trained, 1, "the run went on to train");
    assert!(learned
        .out
        .join("learn.assessment.retention/result.json")
        .is_file());
    let report = std::fs::read_to_string(learned.out.join("report.md")).unwrap();
    assert!(
        report.contains("judge was not calibrated") && report.contains("needs 1000 passes"),
        "{report}"
    );
}

/// A corpus whose supervised dataset holds fewer records than the floor ends
/// at its datasets and exports, as `train: false` does, and says how many
/// records it got and what the floor is: no trainer is asked and nothing is
/// measured, and the run is complete, not failed.
#[test]
fn a_run_below_the_record_floor_ends_at_its_datasets_and_says_why() {
    let base = document_student_on(false, true);
    let learned = document_learning_of(base.clone(), |recipe| {
        recipe.replace("min_records: 1,", "min_records: 1000,")
    });
    assert_eq!(learned.trained, 0, "no trainer was asked");
    // The floor is decided before the base is asked the anchor tasks the
    // supervised stage would have rehearsed.
    let replay = anchor_replies(
        splinter_knowledge::rehearsal::salted_seed(TEMPLATE_SEED, "replay"),
        48,
    );
    let asked = base.seen().iter().any(|shown| {
        replay
            .iter()
            .any(|(question, _)| shown.contains(question.as_str()))
    });
    assert!(
        !asked,
        "the base answered a replay task of a run that halts"
    );
    let sft = std::fs::read_to_string(learned.out.join("learn.datasets.sft/train.jsonl")).unwrap();
    let records = sft.lines().filter(|l| !l.trim().is_empty()).count();
    let halted = &learned.manifest.halted;
    assert_eq!(halted.len(), 1, "{halted:?}");
    assert_eq!(halted[0].stage, "learn.sft_floor");
    assert!(
        halted[0]
            .reason
            .contains(&format!("{records} training records"))
            && halted[0].reason.contains("1000"),
        "{}",
        halted[0].reason
    );
    for stage in ["learn.datasets.sft", "learn.datasets.sft_export"] {
        assert!(learned.out.join(stage).is_dir(), "{stage}");
    }
    for stage in [
        "learn.replay_answers",
        "learn.sft_train",
        "learn.assessment.target",
        "learn.release",
    ] {
        assert!(!learned.out.join(stage).exists(), "{stage} ran");
    }
    let report = std::fs::read_to_string(learned.out.join("report.md")).unwrap();
    assert!(report.contains("1000"), "{report}");
}

/// The record floor counts supervised records: continued pretraining reads
/// text in blocks, a few long ones, and a floor of records it cannot meet
/// would end a run that has what that stage needs.
#[test]
fn the_record_floor_counts_supervised_records_not_the_blocks_of_continued_pretraining() {
    let with_cpt = |floor: usize| {
        document_learning_with(move |recipe| {
            recipe.replace(
                "min_records: 1,",
                &format!("min_records: {floor}, cpt: true,"),
            )
        })
    };
    let lines = |learned: &Learned, stage: &str| {
        std::fs::read_to_string(learned.out.join(stage).join("train.jsonl"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
    };
    let probe = with_cpt(1);
    let (blocks, records) = (
        lines(&probe, "learn.datasets.cpt"),
        lines(&probe, "learn.datasets.sft"),
    );
    assert!(
        blocks < records,
        "the premise: {blocks} blocks, {records} records"
    );
    let learned = with_cpt(records);
    assert!(
        learned.manifest.halted.is_empty(),
        "{:?}",
        learned.manifest.halted
    );
    assert_eq!(
        learned.trained, 2,
        "continued pretraining and the supervised stage"
    );
}

/// A base that passes no anchor task leaves nothing to rehearse: the
/// supervised stage trains on its dataset alone, and the run says that the
/// replay was empty and why, as it does not fail.
#[test]
fn a_base_that_passes_no_anchor_task_trains_without_replay_and_says_so() {
    let learned = document_learning_of(document_student_on(false, false), |recipe| {
        recipe.to_owned()
    });
    assert_eq!(learned.trained, 1, "the supervised stage trained");
    assert_eq!(
        learned
            .replayed
            .iter()
            .map(|(files, _)| *files)
            .sum::<usize>(),
        0,
        "no record was rehearsed: {:?}",
        learned.replayed
    );
    assert!(
        learned.replayed.iter().all(|(_, share)| share.is_none()),
        "a share of nothing was still asked of the trainer: {:?}",
        learned.replayed
    );
    // Three epochs over the dataset alone, not over a dataset inflated by
    // the share of draws an empty replay would have taken.
    let epochs = 3;
    for (params, records) in learned.params.iter().zip(&learned.train_records) {
        assert_eq!(
            params["steps"].as_u64(),
            Some((epochs * records) as u64),
            "{params}"
        );
    }
    assert!(candidate_of(&learned.out.join("learn.sft_train")).is_ok());
    let report = std::fs::read_to_string(learned.out.join("report.md")).unwrap();
    assert!(
        report.contains("replay: none") && report.contains("No record: none of the"),
        "{report}"
    );
}
