// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate with one command, for
// its clients. If your team needs expertise in teaching models what your
// documents say, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the one command. The real binary, an empty home and a scripted
//! OpenAI-compatible endpoint with a scripted training service, started by
//! the test: `splinter run std:learning.documents@1` with the documents, three
//! models and nothing else (no recipe, no repository files but the
//! connections) learns the documents, measures the candidate against the base
//! and releases it; a run killed in the middle of the student's practice
//! resumes without asking for anything it already has; and
//! `--param train=false` makes the datasets and their exports with no
//! trainer at all.

#![allow(clippy::unwrap_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, Seen, SCRIPTED_KEY};
use splinter_model::scripted::jobs::JobScript;

/// Four documents on four unrelated things, two statements each, one
/// statement a line: the passage that states it, the question it answers,
/// its subject and the reference. The documents share nothing, so each is a
/// family of its own.
/// A statement of a document: the passage that states it, the question it
/// answers, its subject and the reference.
type Statement = (&'static str, &'static str, &'static str, &'static str);

const DOCUMENTS: [(&str, &str, [Statement; 2]); 4] = [
    (
        "bridge.md",
        "# The old bridge\n\nThe old bridge was completed in 1894.\nThe old bridge spans 210 metres.\n",
        [
            (
                "was completed in 1894",
                "In which year was the old bridge completed?",
                "old bridge",
                "1894",
            ),
            (
                "spans 210 metres",
                "How long does the old bridge span?",
                "old bridge",
                "210 metres",
            ),
        ],
    ),
    (
        "library.md",
        "# The town library\n\nThe library opens at 09:30 on weekdays.\nThe library holds 12000 books.\n",
        [
            (
                "opens at 09:30 on weekdays",
                "At what time does the library open on weekdays?",
                "library",
                "09:30",
            ),
            (
                "holds 12000 books",
                "How many books does the library hold?",
                "library",
                "12000 books",
            ),
        ],
    ),
    (
        "orchard.md",
        "# The orchard\n\nThe orchard has 85 apple trees.\nThe orchard is harvested in the first week of October.\n",
        [
            (
                "has 85 apple trees",
                "How many apple trees does the orchard have?",
                "orchard",
                "85 apple trees",
            ),
            (
                "is harvested in the first week of October",
                "When is the orchard harvested?",
                "orchard",
                "first week of October",
            ),
        ],
    ),
    (
        "observatory.md",
        "# The observatory\n\nThe observatory was founded by Marta Lindqvist.\nThe observatory telescope has a 60 centimetre mirror.\n",
        [
            (
                "was founded by Marta Lindqvist",
                "Who founded the observatory?",
                "observatory",
                "Marta Lindqvist",
            ),
            (
                "telescope has a 60 centimetre mirror",
                "How wide is the mirror of the observatory telescope?",
                "observatory telescope",
                "60 centimetre",
            ),
        ],
    ),
];

/// The draw that puts one of the four documents on the transfer side and
/// leaves the exam a task the base student cannot answer.
// seed: the partition of four documents and of their tasks is the draw's; the
// scripted student is written for it.
const SEED: u64 = 3;

/// The request of the base student the killed run is held at: after several
/// of its practice items are done and before the last is.
const HOLD_AT: usize = 10;

/// The retention tasks the assessment builds: the workflow's default count.
const ANCHORS: usize = 24;

/// The most anchor tasks the base is asked for the supervised stage to
/// rehearse: the workflow draws as many as its share of the training draws
/// needs over the supervised records, which a corpus of four documents keeps
/// well below this, and the scripted base answers this many.
const REPLAY_TASKS: usize = 48;

/// The parameters that fit a corpus of four documents. Its exam is a few
/// tasks, which the sign test decides at 0.4 (divided among three
/// comparisons) when the candidate answers all of them better, and not at the
/// default 0.05, which asks for five tasks.
const SMALL_CORPUS: [&str; 9] = [
    "practice=true",
    "cpt=true",
    "min_records=1",
    "alpha=0.4",
    "transfer_percent=25",
    "exam_percent=40",
    "calibration_labels=2",
    "training={rank: 4, steps: 3}",
    "assessment_attempts=4",
];

/// Every statement, in order.
fn statements() -> Vec<Statement> {
    DOCUMENTS
        .iter()
        .flat_map(|(_, _, statements)| statements.iter().copied())
        .collect()
}

/// How often the base student was asked each prompt, and how often it
/// answered: `(asked, answered)`.
type Tally = std::sync::Mutex<BTreeMap<String, (usize, usize)>>;

/// What a request to the endpoint asked: a request to the teacher to
/// propose tasks, to the teacher to answer one shown its evidence, to the
/// judge, to the student before training and to the candidate trained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Asked {
    Generation,
    Evidence,
    Judge,
    Student,
    Candidate,
}

fn kind_of(request: &Seen) -> Asked {
    match request.model.as_str() {
        "org/teacher" if request.last_user.contains("Reference material:") => Asked::Evidence,
        "org/teacher" => Asked::Generation,
        "org/judge" => Asked::Judge,
        "org/student" => Asked::Student,
        _ => Asked::Candidate,
    }
}

/// The text between `after` and the next blank line.
fn section<'a>(shown: &'a str, after: &str) -> &'a str {
    shown
        .split_once(after)
        .map_or("", |(_, rest)| {
            rest.split("\n\n").next().unwrap_or_default()
        })
        .trim()
}

/// The anchor tasks the run builds from its seed, each with the reply that is
/// right for it: the retention tasks, and the tasks the supervised stage
/// rehearses, drawn under their own salt.
fn anchor_replies() -> Vec<(String, String)> {
    let retention = splinter_knowledge::rehearsal::form_tasks(SEED, ANCHORS);
    let rehearsed = splinter_knowledge::rehearsal::form_tasks(
        splinter_knowledge::rehearsal::salted_seed(SEED, "replay"),
        REPLAY_TASKS,
    );
    retention
        .into_iter()
        .chain(rehearsed)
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

/// What a student that knows the statements `knows` says to `shown`: the
/// retention tasks are worked right, a statement it knows is answered, the
/// others are not.
fn student_reply(shown: &str, knows: impl FnOnce(usize) -> bool) -> String {
    if let Some((_, reply)) = anchor_replies().iter().find(|(q, _)| shown.contains(q)) {
        return reply.clone();
    }
    match statements().iter().position(|(_, q, ..)| shown.contains(q)) {
        Some(at) if knows(at) => statements()[at].3.to_owned(),
        _ => "Nobody can say.".into(),
    }
}

/// How the scripted endpoint answers: the teacher proposes a task for each
/// statement a request shows and answers one shown its evidence, the judge
/// compares an answer with the reference, the student knows some statements and is unsure of others and the trained
/// candidate knows them all. A gate can hold the
/// `n`th request to the student until it is released.
struct Script {
    asked: Arc<AtomicUsize>,
    /// How often the base student was asked each statement.
    times: std::sync::Mutex<BTreeMap<usize, usize>>,
    hold_at: Option<usize>,
    held: Arc<AtomicBool>,
    release: Arc<AtomicBool>,
    tally: Arc<Tally>,
}

impl Script {
    fn reply(&self, request: &Seen) -> String {
        let shown = request.last_user.as_str();
        match kind_of(request) {
            Asked::Generation => {
                if !shown.contains("each asking for one fact the sections state") {
                    return json!({ "tasks": [] }).to_string();
                }
                let tasks: Vec<Value> = statements()
                    .iter()
                    .filter_map(|(quote, question, subject, reference)| {
                        let at = shown.find(quote)?;
                        let position = shown[..at]
                            .matches("\"position\":")
                            .count()
                            .checked_sub(1)?;
                        Some(json!({
                            "instruction": question, "subject": subject, "reference": reference,
                            "evidence": [{ "section": position, "quote": quote }],
                        }))
                    })
                    .collect();
                json!({ "tasks": tasks }).to_string()
            }
            Asked::Evidence => statements()
                .iter()
                .find(|(_, q, ..)| shown.contains(q))
                .map_or("Nobody can say.", |(.., reference)| reference)
                .to_owned(),
            Asked::Judge => {
                if section(shown, "ANSWER:").contains(section(shown, "REFERENCE:")) {
                    "PASS it says what the reference says".into()
                } else {
                    "FAIL it does not".into()
                }
            }
            Asked::Student => {
                self.tally
                    .lock()
                    .unwrap()
                    .entry(shown.to_owned())
                    .or_default()
                    .0 += 1;
                self.hold();
                let reply = student_reply(shown, |at| self.base_knows(at));
                self.tally
                    .lock()
                    .unwrap()
                    .entry(shown.to_owned())
                    .or_default()
                    .1 += 1;
                reply
            }
            Asked::Candidate => student_reply(shown, |_| true),
        }
    }

    /// Whether the base student is right this time about statement `at`: it
    /// knows every fourth and is right every other time about the next.
    fn base_knows(&self, at: usize) -> bool {
        let mut times = self.times.lock().unwrap();
        let time = times.entry(at).or_default();
        *time += 1;
        at.is_multiple_of(4) || (at % 4 == 1 && time.is_multiple_of(2))
    }

    /// Holds the request the gate names, as a run's process is when it is
    /// killed, until the test lets go. (Every request after it would starve
    /// the teacher's: the models of this world share one server, and so one
    /// bound on the requests it is asked at once.)
    fn hold(&self) {
        let n = self.asked.fetch_add(1, Ordering::SeqCst) + 1;
        if self.hold_at == Some(n) {
            self.held.store(true, Ordering::SeqCst);
            let until = Instant::now() + Duration::from_secs(120);
            while !self.release.load(Ordering::SeqCst) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

/// A scratch home whose machine configuration reaches the scripted endpoint,
/// beside a directory of documents and what the scripted services keep.
pub(crate) struct World {
    pub(crate) root: PathBuf,
    pub(crate) endpoint: ScriptedEndpoint,
    held: Arc<AtomicBool>,
    release: Arc<AtomicBool>,
    tally: Arc<Tally>,
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

impl World {
    /// `hold_at`: hold the `n`th request of the base student.
    pub(crate) fn new(name: &str, hold_at: Option<usize>) -> Self {
        let root = std::env::temp_dir().join(format!(
            "splinter-documents-cli-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        for (file, text, _) in DOCUMENTS {
            write(&root.join("repository/documents").join(file), text);
        }
        let (store, adapters) = (root.join("artifacts"), root.join("adapters"));
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&adapters).unwrap();
        write(&root.join("brain.key"), SCRIPTED_KEY);
        let (held, release, tally) = (Arc::default(), Arc::default(), Arc::default());
        let script = Script {
            asked: Arc::default(),
            times: std::sync::Mutex::default(),
            hold_at,
            held: Arc::clone(&held),
            release: Arc::clone(&release),
            tally: Arc::clone(&tally),
        };
        let endpoint = ScriptedEndpoint::start(vec![
            Card::base("org/student"),
            Card::base("org/teacher"),
            Card::base("org/judge"),
        ])
        .with_training(JobScript::over(store))
        .serving_adapters(adapters)
        // As brain keeps a client's connection open: a client that pools its
        // connections finds each one again.
        .with_keep_alive()
        .with_reply(move |request| script.reply(request));
        let url = endpoint.url();
        let key_file = root.join("brain.key").display().to_string();
        // The machine's own configuration holds the connections and the file
        // each credential is read from.
        write(
            &root.join("home/.config/splinter/config.yaml"),
            &format!(
                "schema: splinter.config/v1\nconnections:\n  brain: {{ protocol: openai, url: \"{url}\", token: \"file:{key_file}\" }}\n  hosted: {{ protocol: openai, url: \"{url}\", token: \"file:{key_file}\" }}\n"
            ),
        );
        Self {
            root,
            endpoint,
            held,
            release,
            tally,
        }
    }

    /// `splinter ARGS` in the repository with an empty home, the scripted
    /// brain among its flags.
    fn splinter(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_splinter"));
        command
            .arg("--brain-endpoint")
            .arg(self.endpoint.url())
            .arg("--brain-key-file")
            .arg(self.root.join("brain.key"))
            .arg("--brain-artifact-store")
            .arg(self.root.join("artifacts"))
            .arg("--brain-adapter-dir")
            .arg(self.root.join("adapters"))
            .args(args)
            .env_clear()
            .env("HOME", self.root.join("home"))
            .current_dir(self.root.join("repository"));
        command
    }

    /// The arguments of the one command, the documents and the models.
    pub(crate) fn learn(&self, out: &Path, extra: &[String]) -> Vec<String> {
        let mut args: Vec<String> = [
            "run",
            "std:learning.documents@1",
            "--input",
            "documents=documents",
            "--model",
            "student=brain:org/student",
            "--model",
            "teacher=hosted:org/teacher",
            "--model",
            "judge=hosted:org/judge",
            "--out",
        ]
        .map(String::from)
        .into();
        args.push(out.display().to_string());
        args.extend(["--param".to_owned(), format!("seed={SEED}")]);
        for param in SMALL_CORPUS {
            args.extend(["--param".to_owned(), param.to_owned()]);
        }
        args.extend_from_slice(extra);
        args
    }

    /// How often the base student was asked each prompt and answered it.
    fn tally(&self) -> BTreeMap<String, (usize, usize)> {
        self.tally.lock().unwrap().clone()
    }

    /// How many requests of each kind the endpoint has seen.
    fn asked(&self) -> BTreeMap<Asked, usize> {
        let mut counts = BTreeMap::new();
        for request in self.endpoint.seen() {
            *counts.entry(kind_of(&request)).or_default() += 1;
        }
        counts
    }

    pub(crate) fn run(&self, args: &[String]) -> (i32, String) {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let output = self.splinter(&args).output().unwrap();
        let text = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        (output.status.code().unwrap_or(-1), text)
    }
}

impl Drop for World {
    fn drop(&mut self) {
        self.release.store(true, Ordering::SeqCst);
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn json_of(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("{}: {e}", path.display());
    }))
    .unwrap()
}

/// One command, from documents and three models to a released candidate that
/// answers more of what the documents say, with everything it was made of
/// kept in the run.
#[test]
fn one_command_learns_a_folder_of_documents_to_a_release() {
    let world = World::new("release", None);
    let out = world.root.join("learned");
    let (code, text) = world.run(&world.learn(&out, &[]));
    assert_eq!(code, 0, "{text}");

    for dataset in ["sft", "cpt", "preference", "policy"] {
        let train = out.join(format!("datasets.{dataset}/train.jsonl"));
        assert!(
            std::fs::read_to_string(&train).is_ok_and(|t| !t.is_empty()),
            "{dataset}: {}",
            train.display()
        );
    }
    assert!(out.join("datasets.sft_export/export.json").is_file());
    assert!(out.join("datasets.cpt_export/export.json").is_file());
    for purpose in ["target", "transfer", "retention"] {
        let result = json_of(&out.join(format!("assessment.{purpose}/result.json")));
        assert!(result["decision"].is_string(), "{purpose}: {result:#}");
    }
    assert_eq!(
        json_of(&out.join("assessment.target/result.json"))["decision"],
        "improved"
    );
    let release = json_of(&out.join("release/release.json"));
    assert_eq!(release["promoted"], "sft_train", "{release:#}");
    let asked = world.asked();
    assert!(
        asked[&Asked::Generation] > 0 && asked[&Asked::Evidence] > 0,
        "{asked:?}"
    );
    assert!(
        asked[&Asked::Candidate] > 0,
        "the candidate was asked: {asked:?}"
    );

    // The run verifies on its own, and says what it knows.
    let (code, text) = world.run(&["verify".into(), out.display().to_string()]);
    assert_eq!(code, 0, "{text}");
}

/// The prompts the base student answered whose items the run committed: an
/// item of a fanned-out stage is `_items/STAGE/ITEM`, holding the attempts of
/// one task in `out`, and it has an `outcome.json` once it is committed.
fn committed_prompts(out: &Path) -> BTreeSet<String> {
    let mut prompts = BTreeSet::new();
    let dirs = |path: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(path)
            .map(|entries| {
                entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect()
            })
            .unwrap_or_default()
    };
    for stage in dirs(&out.join("_items")) {
        for item in dirs(&stage) {
            if !item.join("outcome.json").is_file() {
                continue;
            }
            let files = std::fs::read_dir(item.join("out"))
                .into_iter()
                .flatten()
                .flatten();
            for file in files.map(|e| e.path()) {
                let name = file.file_name().unwrap().to_string_lossy().into_owned();
                if !(name.starts_with("experience-") && name.ends_with(".json")) {
                    continue;
                }
                let experience: Value =
                    serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
                let provenance = &experience["provenance"];
                let base_student = provenance["solver"]
                    .as_str()
                    .is_some_and(|s| s.contains("org/student"))
                    && provenance["teacher"] != true
                    && provenance["policy"].is_null();
                if let (true, Some(prompt)) = (base_student, experience["instruction"].as_str()) {
                    prompts.insert(prompt.to_owned());
                }
            }
        }
    }
    prompts
}

/// Kills `child` and waits for it.
fn kill(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// A run killed while the student practises, and resumed with no flag but its
/// directory, asks for nothing it already holds: the tasks are not proposed
/// again, and no prompt of the student whose attempts all answered before the
/// kill is asked again. (Stages that do not wait for the held request, the
/// candidate's among them, go on while it is held; what they asked is not
/// asked again either.)
#[test]
fn a_killed_run_resumes_without_repeating_an_item() {
    // The whole run once, to know how often the student is asked each prompt.
    let whole = World::new("whole", None);
    let (code, text) = whole.run(&whole.learn(&whole.root.join("learned"), &[]));
    assert_eq!(code, 0, "{text}");
    let total = whole.asked();
    let wanted = whole.tally();

    let world = World::new("killed", Some(HOLD_AT));
    let out = world.root.join("learned");
    let args = world.learn(&out, &[]);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut child = world
        .splinter(&args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let until = Instant::now() + Duration::from_secs(120);
    while !world.held.load(Ordering::SeqCst) {
        assert!(Instant::now() < until, "the run never reached the student");
        std::thread::sleep(Duration::from_millis(20));
    }
    // The tasks of every document are proposed (stages that need not wait
    // for the student run beside it); the student is held.
    while world.asked().get(&Asked::Generation) < total.get(&Asked::Generation) {
        assert!(Instant::now() < until, "the tasks were never all proposed");
        std::thread::sleep(Duration::from_millis(20));
    }
    // The tasks are committed once their stage is published: the requests
    // that proposed them are asked before their items are written, and a
    // stage runs all of its documents at once.
    while !out.join("tasks.flat").is_dir() {
        assert!(Instant::now() < until, "the tasks were never committed");
        std::thread::sleep(Duration::from_millis(20));
    }
    // Some item of the student has been committed while the held request
    // keeps the rest of the stage unfinished.
    while committed_prompts(&out).is_empty() {
        assert!(
            Instant::now() < until,
            "no item of the student was committed"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    kill(&mut child);
    let before = world.tally();
    world.release.store(true, Ordering::SeqCst);
    // What the run committed is read from its directory after the kill, not
    // guessed from the timing of the requests: only that is not asked again.
    let committed = committed_prompts(&out);
    assert!(
        !committed.is_empty() && committed.len() < wanted.len(),
        "the kill came while the student practised, with some of its prompts committed and some not: {} of {}",
        committed.len(),
        wanted.len()
    );

    let (code, text) = world.run(&["resume".into(), out.display().to_string()]);
    assert_eq!(code, 0, "{text}");
    assert_eq!(
        world.asked()[&Asked::Generation],
        total[&Asked::Generation],
        "the tasks were proposed once"
    );
    // A prompt whose item was committed before the kill is not asked again.
    // Every other prompt the run had begun is asked for all its attempts, those
    // it had answered included.
    let after = world.tally();
    for (prompt, (asked, _)) in &before {
        let (wanted, _) = wanted[prompt];
        let (asked_after, _) = after[prompt];
        if committed.contains(prompt) {
            assert_eq!(
                asked_after, *asked,
                "{prompt:?} was asked again after its item was committed"
            );
        } else {
            assert_eq!(asked_after, asked + wanted, "{prompt:?}");
        }
    }
    for (prompt, (wanted, _)) in &wanted {
        assert!(
            after[prompt].0 >= *wanted,
            "{prompt:?} was never asked in full"
        );
    }
    assert_eq!(
        json_of(&out.join("release/release.json"))["promoted"],
        "sft_train"
    );
}

/// A corpus whose supervised dataset is below `min_records` ends at its
/// datasets and exports, as `train=false` does, and the command says how many
/// records it got and the floor: it succeeds, and no candidate is asked.
#[test]
fn a_corpus_below_the_record_floor_ends_at_its_datasets_and_says_so() {
    let world = World::new("floor", None);
    let out = world.root.join("learned");
    let args: Vec<String> = world
        .learn(&out, &[])
        .into_iter()
        .map(|arg| {
            if arg == "min_records=1" {
                "min_records=1000".into()
            } else {
                arg
            }
        })
        .collect();
    let (code, text) = world.run(&args);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("stopped:") && text.contains("training records") && text.contains("1000"),
        "{text}"
    );
    assert!(out.join("datasets.sft_export/export.json").is_file());
    assert!(!out.join("release").exists());
    assert!(
        !world.asked().contains_key(&Asked::Candidate),
        "{:?}",
        world.asked()
    );
}

/// The same command with `--param train=false` makes every dataset and its
/// exports and stops: no trainer is asked, and no candidate exists.
#[test]
fn without_training_the_run_stops_at_the_datasets_and_needs_no_trainer() {
    let world = World::new("datasets", None);
    let out = world.root.join("datasets");
    // No brain at all: the models are reached through their connections.
    let mut args = world.learn(&out, &["--param".into(), "train=false".into()]);
    let at = args
        .iter()
        .position(|a| a == "training={rank: 4, steps: 3}")
        .unwrap();
    args.drain(at - 1..=at);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .args(&args)
        .env_clear()
        .env("HOME", world.root.join("home"))
        .current_dir(world.root.join("repository"))
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{text}");
    for dataset in ["sft", "preference", "policy"] {
        assert!(out
            .join(format!("datasets.{dataset}/train.jsonl"))
            .is_file());
    }
    assert!(out.join("datasets.sft_export/export.json").is_file());
    assert!(!out.join("release").exists() && !out.join("sft_train").exists());
    assert!(
        !text.contains("seed"),
        "the seed was given, so none is drawn: {text}"
    );
    // Every item of a stage asks through the connections of the stage's
    // models: none is found dead, so no request is asked again.
    assert!(
        !text.contains("failed transiently"),
        "a pooled connection outlived what drove it: {text}"
    );
    let (requests, connections) = (world.endpoint.seen().len(), world.endpoint.connections());
    // The requests of a stage are asked as many at once as the server has
    // slots, each on a connection of its own; what is asked after them finds
    // those connections again, so some are reused whatever the width.
    assert!(
        connections < requests,
        "{requests} requests over {connections} connections: not reused"
    );
}

/// A run directory inside the documents it learns from is refused before
/// anything is copied, and the command fails.
#[test]
fn a_run_directory_inside_the_documents_is_refused() {
    let world = World::new("inside", None);
    let out = world.root.join("repository/documents/run");
    let (code, text) = world.run(&world.learn(&out, &[]));
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("is inside"), "{text}");
    assert!(
        !out.join("staging").exists(),
        "nothing was copied into the run"
    );
}
