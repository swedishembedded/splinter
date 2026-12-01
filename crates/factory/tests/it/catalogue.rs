// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that turn any body of documents
// into verified closed-book tasks, at the scale of a whole archive, for its
// clients. If your team needs expertise in task synthesis you can trust, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Task kinds are data: a kind defined in a catalogue file of the repository
//! is proposed, admitted, answered and graded with no rebuild; a bad
//! catalogue is refused before anything runs. Generation scales by fan-out
//! over documents and by windows inside one: a long document is covered
//! window by window and its evidence still resolves against the whole
//! document; one changed document regenerates alone, a changed catalogue
//! regenerates every document; the collection of collections a fan-out makes
//! flattens into one, and tasks split into two sides that share no
//! near-duplicate.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_core::factory::items::{ItemIndex, ITEMS_FILE};
use splinter_factory::execute::Models;
use splinter_factory::resolve::resolve;
use splinter_factory::run::{fork, Factory, Services};
use sven_sdk::model::{CompletionRequest, Message, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::{connections, Repo};

/// The catalogue of the repository: one kind that exists nowhere else.
const PLANT: &str = "schema: splinter.task-catalogue/v1
name: plant
kinds:
  - name: setpoint
    brief: \"Write up to {count} questions, each asking for one pump speed the sections state. The reference is the speed with its unit.\"
    answer: text
    verifiers: [stated]
";

/// What the teacher is shown, and what it proposes about it.
type Proposer = dyn Fn(&str) -> Value + Send + Sync;

/// A model whose reply is a function of everything it was shown, and whose
/// context window, when it has one, is what a client reads from the server.
struct Scripted {
    reply: Arc<dyn Fn(&str) -> String + Send + Sync>,
    context_tokens: Option<u32>,
    /// What each request was estimated to cost, as a server's input gate
    /// counts it: a quarter of the characters, with a tenth over.
    estimates: Arc<Mutex<Vec<usize>>>,
    /// What the server says it holds when asked, as brain lists it on its
    /// models; the provider's own cache of it (`context_tokens`) may be empty
    /// still.
    served_context_tokens: Option<u32>,
    /// The context of a server that refuses a request over it, as the
    /// client's own gate does, though it advertises none.
    refuses_over: Option<u32>,
}

impl Scripted {
    fn new(reply: Arc<dyn Fn(&str) -> String + Send + Sync>) -> Self {
        Self {
            reply,
            context_tokens: None,
            estimates: Arc::default(),
            served_context_tokens: None,
            refuses_over: None,
        }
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
    fn catalog_context_window(&self) -> Option<u32> {
        self.context_tokens
    }
    async fn probe_context_window(&self) -> Option<u32> {
        self.served_context_tokens
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let shown = serde_json::to_string(&request.messages).unwrap_or_default();
        let tokens: usize = request.messages.iter().map(Message::approx_tokens).sum();
        self.estimates.lock().unwrap().push(tokens * 11 / 10);
        if let Some(context) = self
            .refuses_over
            .filter(|c| tokens * 11 / 10 > *c as usize - 256)
        {
            anyhow::bail!(
                "prompt (~{tokens} tokens) leaves no room for a response in this model's context \
                 (context {context} tokens, usable input budget {} tokens after reserving a minimal \
                 response); reduce context or raise the server's capacity",
                context - 256
            );
        }
        let reply = (self.reply)(&shown);
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// A teacher that proposes what `proposer` makes of each request, and
/// remembers each request it was sent; and a student that gives one answer.
struct Room {
    teacher: Arc<Scripted>,
    student: Arc<Scripted>,
    requests: Arc<Mutex<Vec<String>>>,
    estimates: Arc<Mutex<Vec<usize>>>,
}

impl Room {
    fn new(proposer: Arc<Proposer>, answer: &str) -> Self {
        Self::within(proposer, answer, None)
    }

    /// A room whose teacher serves a context of `context_tokens`.
    fn within(proposer: Arc<Proposer>, answer: &str, context_tokens: Option<u32>) -> Self {
        Self::serving(proposer, answer, |teacher| {
            teacher.context_tokens = context_tokens;
        })
    }

    /// A room whose teacher is set up by `setup`.
    fn serving(proposer: Arc<Proposer>, answer: &str, setup: impl FnOnce(&mut Scripted)) -> Self {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        let mut teacher = Scripted::new(Arc::new(move |shown| {
            seen.lock().unwrap().push(shown.to_owned());
            json!({ "tasks": proposer(shown) }).to_string()
        }));
        setup(&mut teacher);
        let answer = answer.to_owned();
        Self {
            estimates: Arc::clone(&teacher.estimates),
            teacher: Arc::new(teacher),
            student: Arc::new(Scripted::new(Arc::new(move |_| answer.clone()))),
            requests,
        }
    }

    /// How many requests showed `needle`.
    fn showing(&self, needle: &str) -> usize {
        let escaped = needle.replace('"', "\\\"");
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|shown| shown.contains(&escaped))
            .count()
    }
}

impl Models for Room {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        let provider = if binding.model == "org/teacher" {
            &self.teacher
        } else {
            &self.student
        };
        Ok(Model::new(provider.clone(), "scripted/model-1"))
    }
}

/// The sentence a document states of station `k`.
fn fact(k: usize) -> String {
    format!(
        "The pump at station {k} runs at {} rpm under full load.",
        1000 + 50 * k
    )
}

/// A plain text of one section per station in `stations`.
fn stations(stations: impl IntoIterator<Item = usize>) -> String {
    let facts: Vec<String> = stations.into_iter().map(fact).collect();
    facts.join("\n\n") + "\n"
}

/// The sections a request showed, by position: the input the typed call
/// carries inside the messages it sends.
fn shown_sections(shown: &str) -> Vec<String> {
    fn strings(value: &Value, into: &mut Vec<String>) {
        match value {
            Value::String(text) => into.push(text.clone()),
            Value::Array(items) => items.iter().for_each(|v| strings(v, into)),
            Value::Object(fields) => fields.values().for_each(|v| strings(v, into)),
            _ => {}
        }
    }
    let messages: Value = serde_json::from_str(shown).unwrap();
    let mut texts = Vec::new();
    strings(&messages, &mut texts);
    texts
        .iter()
        .filter_map(|text| {
            let from = text.find("\nInput:\n")? + "\nInput:\n".len();
            let input = serde_json::Deserializer::from_str(&text[from..])
                .into_iter::<Value>()
                .next()?
                .ok()?;
            Some(
                input["sections"]
                    .as_array()?
                    .iter()
                    .map(|s| s["text"].as_str().unwrap().to_owned())
                    .collect(),
            )
        })
        .next()
        .unwrap_or_default()
}

/// A teacher that writes one task for each station sentence it is shown,
/// citing the sentence by the position of the section that holds it.
fn pump_teacher() -> Arc<Proposer> {
    Arc::new(|shown| {
        let sections = shown_sections(shown);
        let tasks: Vec<Value> = (1..=99)
            .filter_map(|k| {
                let position = sections.iter().position(|s| s.contains(&fact(k)))?;
                Some(json!({
                    "instruction": format!("At what speed does the pump at station {k} run under full load?"),
                    "reference": format!("{} rpm", 1000 + 50 * k),
                    "subject": format!("pump at station {k}"),
                    "evidence": [{ "section": position, "quote": fact(k) }],
                }))
            })
            .collect();
        Value::Array(tasks)
    })
}

fn services<'a>(backend: &'a FakeBackend, room: &'a Room) -> Services<'a> {
    Services {
        backend,
        trainer: None,
        models: Some(room),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    }
}

/// `recipe` run over `repo` into `dir`.
fn run_in(repo: &Repo, recipe: &str, room: &Room, dir: &Path) -> Result<(), String> {
    let resolved = resolve(&repo.root, recipe, connections()).map_err(|e| e.0.join("\n"))?;
    let backend = FakeBackend::with(Outcome::Pass);
    let mut factory = Factory::open(&resolved, dir, services(&backend, room), "test")
        .map_err(|e| e.to_string())?;
    factory.run().map(|_| ()).map_err(|e| e.to_string())
}

fn run(repo: &Repo, recipe: &str, room: &Room) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    run_in(repo, recipe, room, dir.path()).unwrap();
    dir
}

fn json_of(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ids(product: &Path) -> Vec<String> {
    let index: ItemIndex = serde_json::from_value(json_of(&product.join(ITEMS_FILE))).unwrap();
    index.items.into_iter().map(|i| i.id).collect()
}

/// The generation and answering of the documents under `documents`, by the
/// catalogue `catalogue`.
fn single(catalogue: &str, extra: &str) -> String {
    format!(
        "schema: splinter.recipe/v2
name: single
inputs:
  docs: {{ kind: files, path: documents }}
models:
  teacher: \"brain:org/teacher\"
  student: \"brain:org/student\"
stages:
  - id: generated
    uses: task.generate
    inputs: {{ documents: $inputs.docs }}
    with: {{ model: teacher, catalogue: {catalogue}{extra} }}
  - id: answered
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item }}
    with: {{ model: student }}
"
    )
}

/// The stated verdict of the one answer to the one task generated from a
/// document of a single station, as the student answers `answer`.
fn setpoint_verdict(answer: &str) -> (Value, String) {
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", &stations([1]));
    let room = Room::new(pump_teacher(), answer);
    let dir = run(&repo, &single("catalogues/plant.yaml", ""), &room);
    let task = ids(&dir.path().join("generated")).remove(0);
    let kind = json_of(&dir.path().join("generated").join(&task).join("kind.json"));
    let verdicts = json_of(
        &dir.path()
            .join("answered")
            .join(&task)
            .join("verdicts-0.json"),
    );
    let stated = verdicts
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["producer"]["name"] == "splinter-lab/reference-stated:lenient")
        .expect("the kind's stated verdict");
    (kind, stated["body"]["outcome"].as_str().unwrap().to_owned())
}

#[test]
fn a_kind_defined_only_in_a_repository_catalogue_is_proposed_admitted_answered_and_graded() {
    let (kind, passed) = setpoint_verdict("It runs at 1050 rpm.");
    assert_eq!(kind["name"], "setpoint");
    assert_eq!(passed, "pass");
    assert_eq!(setpoint_verdict("It runs at 900 rpm.").1, "fail");
}

#[test]
fn the_standard_catalogue_holds_the_code_graded_kinds_and_the_judged_ones_worth_their_cost() {
    let text =
        splinter_factory::stdlib::read_file(Path::new("."), "std:catalogues/knowledge@1.yaml")
            .unwrap();
    let catalogue = splinter_knowledge::tasks::catalogue_file::parse(&text).unwrap();
    let kinds = |judged: bool| -> BTreeSet<&str> {
        catalogue
            .kinds()
            .filter(|k| k.needs_judge() == judged)
            .map(|k| k.name.as_str())
            .collect()
    };
    for graded_by_code in [
        "recall",
        "arithmetic",
        "format",
        "classify",
        "retrieve",
        "transform",
    ] {
        assert!(kinds(false).contains(graded_by_code), "{graded_by_code}");
    }
    for judged in [
        "explain",
        "combine",
        "counterexample",
        "multi-turn",
        "summary",
        "unanswerable",
        "false-premise",
    ] {
        assert!(kinds(true).contains(judged), "{judged}");
    }
    // Written for any documents, and asking for what code can check.
    for kind in ["summary", "unanswerable", "false-premise"] {
        let brief = &catalogue.get(kind).unwrap().brief;
        assert!(
            brief.contains("quote") && brief.contains("word for word"),
            "{brief}"
        );
        assert!(!brief.to_lowercase().contains("letter"), "{brief}");
    }
}

/// What `resolve` says of the recipe `single(catalogue, extra)` over a
/// repository whose catalogue file holds `text`.
fn refused(text: &str, extra: &str) -> String {
    let repo = Repo::new();
    repo.write("catalogues/mine.yaml", text);
    repo.write("documents/pumps.txt", &stations([1]));
    resolve(
        &repo.root,
        &single("catalogues/mine.yaml", extra),
        connections(),
    )
    .unwrap_err()
    .0
    .join("\n")
}

#[test]
fn an_unknown_kind_an_invalid_kind_and_a_catalogue_of_another_schema_are_refused() {
    let why = refused(PLANT, ", kinds: [setpoint, nonesuch]");
    assert!(why.contains("nonesuch"), "{why}");

    let other = PLANT.replace("splinter.task-catalogue/v1", "splinter.task-catalogue/v9");
    let why = refused(&other, "");
    assert!(why.contains("splinter.task-catalogue/v9"), "{why}");

    // Every problem of the file is reported at once.
    let broken = "schema: splinter.task-catalogue/v1
name: broken
include: [recall, nonesuch]
kinds:
  - { name: ungraded, brief: \"Ask.\", answer: text, verifiers: [] }
  - { name: runs-code, brief: \"Ask.\", answer: program, verifiers: [stated] }
";
    let why = refused(broken, "");
    for named in ["nonesuch", "ungraded", "runs-code"] {
        assert!(why.contains(named), "{named} is not reported in {why}");
    }
}

/// Seven sections, three to a request: three windows, each shown once, and
/// every task's evidence is where its quote is in the whole document.
#[test]
fn a_long_document_is_covered_window_by_window_and_its_evidence_resolves_in_the_whole() {
    let text = stations(1..=7);
    let recipe = single("catalogues/plant.yaml", ", sections_per_request: 3");
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", &text);
    let room = Room::new(pump_teacher(), "Any answer.");
    let dir = run(&repo, &recipe, &room);

    assert_eq!(room.requests.lock().unwrap().len(), 3, "one per window");
    let tasks = ids(&dir.path().join("generated"));
    assert_eq!(tasks.len(), 7, "every section was asked about: {tasks:?}");
    for k in 1..=7 {
        let task = tasks
            .iter()
            .find(|id| {
                let task = json_of(&dir.path().join("generated").join(id).join("task.json"));
                task["instruction"]
                    .as_str()
                    .unwrap()
                    .contains(&format!("station {k} "))
            })
            .unwrap_or_else(|| panic!("no task about station {k}"));
        let task = json_of(&dir.path().join("generated").join(task).join("task.json"));
        let (start, end) = (
            task["evidence"][0]["start"].as_u64().unwrap() as usize,
            task["evidence"][0]["end"].as_u64().unwrap() as usize,
        );
        assert_eq!(&text[start..end], fact(k), "the span is in the whole text");
    }

    // The most windows asked of a document are spread from its first to its last.
    let capped = single(
        "catalogues/plant.yaml",
        ", sections_per_request: 3, max_requests: 2",
    );
    let room = Room::new(pump_teacher(), "Any answer.");
    let dir = run(&repo, &capped, &room);
    assert_eq!(room.requests.lock().unwrap().len(), 2);
    assert_eq!(ids(&dir.path().join("generated")).len(), 4);
}

/// What follows each station's sentence in a long document: text a section
/// carries that the question is not about.
const LOG: &str = " The crew logs the vibration, the bearing temperature and the seal pressure at every shift change and files the sheet.";

/// A station's sentence followed by `LOG` repeated `n` times.
fn logged(k: usize, n: usize) -> String {
    format!("{}{}", fact(k), LOG.repeat(n))
}

/// The input budget a window must stay within: the context less the room
/// reserved for a reply.
fn input_budget(context_tokens: u32) -> usize {
    context_tokens as usize - 256
}

/// A model with a small context is never sent a request over its input
/// budget: the window shrinks below `sections_per_request`, and every section
/// of the document is still shown.
#[test]
fn a_window_is_sized_to_the_generators_context_and_every_section_is_still_covered() {
    let context = 6500;
    let text = (1..=7)
        .map(|k| logged(k, 26))
        .collect::<Vec<_>>()
        .join("\n\n");
    let recipe = single("catalogues/plant.yaml", ", sections_per_request: 3");
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", &text);
    let room = Room::within(pump_teacher(), "Any answer.", Some(context));
    let dir = run(&repo, &recipe, &room);

    let estimates = room.estimates.lock().unwrap().clone();
    assert!(estimates.len() > 3, "windows shrank: {estimates:?}");
    for estimate in &estimates {
        assert!(
            *estimate <= input_budget(context),
            "{estimate} tokens sent to a model with {} to spare",
            input_budget(context)
        );
    }
    assert_eq!(ids(&dir.path().join("generated")).len(), 7, "every section");
}

/// One section longer than the whole budget is cut at sentence boundaries,
/// not failed, and what a task cites still resolves in the whole document.
#[test]
fn a_section_over_the_budget_is_cut_and_its_evidence_resolves_in_the_whole_document() {
    let context = 6500;
    // A window shows few enough stations for the tasks a request asks for at
    // this context to cover each.
    let text = (1..=6).map(|k| logged(k, 30)).collect::<Vec<_>>().join(" ") + "\n";
    assert!(!text.trim().contains("\n\n"), "one section");
    let recipe = single("catalogues/plant.yaml", "");
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", &text);
    let room = Room::within(pump_teacher(), "Any answer.", Some(context));
    let dir = run(&repo, &recipe, &room);

    for estimate in room.estimates.lock().unwrap().iter() {
        assert!(*estimate <= input_budget(context), "{estimate}");
    }
    let tasks = ids(&dir.path().join("generated"));
    assert_eq!(tasks.len(), 6, "every station was asked about: {tasks:?}");
    for id in tasks {
        let task = json_of(&dir.path().join("generated").join(id).join("task.json"));
        let start = task["evidence"][0]["start"].as_u64().unwrap() as usize;
        let end = task["evidence"][0]["end"].as_u64().unwrap() as usize;
        assert!(fact_in(&text[start..end]), "{}", &text[start..end]);
    }
}

/// Whether `quoted` is the sentence of some station.
fn fact_in(quoted: &str) -> bool {
    (1..=99).any(|k| quoted == fact(k))
}

const FANNED: &str = "schema: splinter.recipe/v2
name: fanned
inputs:
  docs: { kind: files, path: documents }
models:
  teacher: \"brain:org/teacher\"
  student: \"brain:org/student\"
stages:
  - id: corpus
    uses: source.prepare
    inputs: { documents: $inputs.docs }
    with: { min_chars: 20 }
  - id: tasks
    uses: task.generate
    foreach: $stages.corpus.corpus
    inputs: { documents: [$item] }
    with: { model: teacher, catalogue: catalogues/plant.yaml }
  - id: flat
    uses: collection.flatten
    inputs: { collections: $stages.tasks.tasks }
  - id: answered
    uses: answer.collect
    foreach: $stages.flat.collection
    inputs: { task: $item }
    with: { model: student }
";

#[test]
fn over_a_fan_out_one_changed_document_regenerates_alone_and_a_changed_catalogue_regenerates_all() {
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    for k in 1..=3 {
        repo.write(&format!("documents/station-{k}.txt"), &stations([k]));
    }
    let room = Room::new(pump_teacher(), "Any answer.");
    let first = run(&repo, FANNED, &room);

    // One task per document, named by its document and itself, and each
    // answered and graded: the fan-out's collections are one collection.
    let flat = ids(&first.path().join("flat"));
    assert_eq!(flat.len(), 3, "{flat:?}");
    assert_eq!(flat.iter().collect::<BTreeSet<_>>().len(), 3);
    assert!(flat.iter().all(|id| id.contains("--")), "{flat:?}");
    assert_eq!(ids(&first.path().join("answered")), flat);
    let again = run(&repo, FANNED, &Room::new(pump_teacher(), "Any answer."));
    assert_eq!(ids(&again.path().join("flat")), flat, "ids are stable");
    for id in &flat {
        assert!(first
            .path()
            .join("answered")
            .join(id)
            .join("verdicts-0.json")
            .is_file());
        let kind = json_of(&first.path().join("flat").join(id).join("kind.json"));
        assert_eq!(kind["name"], "setpoint");
    }
    let asked = |room: &Room| -> Vec<usize> { (1..=3).map(|k| room.showing(&fact(k))).collect() };
    assert_eq!(asked(&room), [1, 1, 1]);

    // A document that changes is the only one asked about again.
    repo.write(
        "documents/station-2.txt",
        &(stations([2]) + "\nThe pump logs are kept in the east office.\n"),
    );
    let second = tempfile::tempdir().unwrap();
    fork(first.path(), second.path()).unwrap();
    run_in(&repo, FANNED, &room, second.path()).unwrap();
    assert_eq!(asked(&room), [1, 2, 1]);

    // A changed catalogue is a changed file every document is generated by.
    repo.write(
        "catalogues/plant.yaml",
        &PLANT.replace("one pump speed", "one speed of a pump"),
    );
    let third = tempfile::tempdir().unwrap();
    fork(second.path(), third.path()).unwrap();
    run_in(&repo, FANNED, &room, third.path()).unwrap();
    assert_eq!(asked(&room), [2, 3, 2]);
}

/// A document with a long name in a script that takes two bytes a letter
/// still gives tasks whose ids fit an item id (which is bounded in bytes),
/// through preparation, generation and flattening alike.
#[test]
fn a_long_non_ascii_file_name_still_names_valid_items() {
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    let name = format!("{}.txt", "\u{f6}".repeat(110));
    repo.write(&format!("documents/{name}"), &stations([1]));
    let dir = run(&repo, FANNED, &Room::new(pump_teacher(), "Any answer."));
    for stage in ["corpus", "tasks", "flat", "answered"] {
        let found = ids(&dir.path().join(stage));
        assert!(!found.is_empty(), "{stage} made no item");
        for id in found {
            assert!(
                splinter_core::factory::items::item_id(&id),
                "{stage}: {} bytes: {id}",
                id.len()
            );
        }
    }
}

/// A tasks collection of `instructions` (by item id), each a task of the
/// answered-closed-book fixture asking that.
fn tasks_of(repo: &Repo, instructions: &BTreeMap<String, String>) {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/it/fixtures/closed-book/recall.json");
    let task: Value = json_of(&fixture);
    for (id, instruction) in instructions {
        let mut task = task.clone();
        task["instruction"] = json!(instruction);
        repo.write(
            &format!("questions/{id}/task.json"),
            &serde_json::to_string_pretty(&task).unwrap(),
        );
    }
}

// seed: which side a task is on is the seed's draw; the pairs below are
// built so that this seed puts one of them on each side.
const SPLIT: &str = "schema: splinter.recipe/v2
name: split
inputs:
  tasks: { kind: files, path: questions }
stages:
  - id: train
    uses: task.split
    inputs: { tasks: $inputs.tasks }
    with: { seed: 5, percent: 50, side: train }
  - id: held
    uses: task.split
    inputs: { tasks: $inputs.tasks }
    with: { seed: 5, percent: 50, side: held_out }
";

/// Six questions each asked twice, by two tasks, and one other.
fn pairs() -> BTreeMap<String, String> {
    let mut tasks = BTreeMap::new();
    for k in 1..=6 {
        let question = format!("At what speed does the pump at station {k} run under full load?");
        tasks.insert(format!("a-{k:02}"), question.clone());
        tasks.insert(format!("b-{k:02}"), question);
    }
    tasks.insert("c-01".into(), "Which valve opens at six bar?".into());
    tasks
}

#[test]
fn the_sides_of_a_task_split_are_complementary_and_share_no_near_duplicate() {
    let room = Room::new(pump_teacher(), "");
    let sides = |tasks: &BTreeMap<String, String>| {
        let repo = Repo::new();
        tasks_of(&repo, tasks);
        let dir = run(&repo, SPLIT, &room);
        let held: ItemIndex =
            serde_json::from_value(json_of(&dir.path().join("held").join(ITEMS_FILE))).unwrap();
        (
            ids(&dir.path().join("train")),
            held.items.into_iter().map(|i| i.id).collect::<Vec<_>>(),
            held.rejected,
        )
    };
    let tasks = pairs();
    let (train, held, dropped) = sides(&tasks);

    // Every task is on one side, or dropped and listed with why.
    let mut every: Vec<String> = train.iter().chain(&held).cloned().collect();
    every.extend(dropped.iter().map(|d| d.id.clone()));
    every.sort();
    assert_eq!(every, tasks.keys().cloned().collect::<Vec<_>>());
    assert!(!dropped.is_empty() && !train.is_empty() && !held.is_empty());
    assert!(
        dropped.iter().all(|d| d.reason.contains("repeats")),
        "{dropped:?}"
    );

    // No question is asked on both sides.
    let asked =
        |side: &[String]| -> BTreeSet<&String> { side.iter().map(|id| &tasks[id]).collect() };
    assert!(asked(&train).is_disjoint(&asked(&held)));

    // A task that joins moves no other.
    let mut more = tasks.clone();
    more.insert(
        "d-01".into(),
        "Who keeps the pump logs of the east office?".into(),
    );
    let (train_more, held_more, _) = sides(&more);
    assert!(train.iter().all(|id| train_more.contains(id)));
    assert!(held.iter().all(|id| held_more.contains(id)));
}

/// A document of seven stations, each a section of about as many tokens as a
/// small window holds a few of.
fn long_document() -> String {
    (1..=7)
        .map(|k| logged(k, 120))
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn generated_from(text: &str, room: &Room) -> Result<tempfile::TempDir, String> {
    let recipe = single("catalogues/plant.yaml", ", sections_per_request: 3");
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", text);
    let dir = tempfile::tempdir().unwrap();
    run_in(&repo, &recipe, room, dir.path())?;
    Ok(dir)
}

/// A server lists the context it holds on its models, as brain does; a
/// provider built before the listing was read (the server was busy) does not
/// know it yet. The windows are sized to what the server says when asked,
/// as the client's own gate would refuse them.
#[test]
fn a_window_is_sized_to_the_context_the_server_lists_when_the_provider_has_not_learned_it() {
    let context = 6500;
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.served_context_tokens = Some(context);
        teacher.refuses_over = Some(context);
    });
    let dir = generated_from(&long_document(), &room).unwrap();
    for estimate in room.estimates.lock().unwrap().iter() {
        assert!(*estimate <= input_budget(context), "{estimate}");
    }
    assert_eq!(ids(&dir.path().join("generated")).len(), 7, "every section");
}

/// A server that holds less context than it states and refuses a request over
/// it has the window shown again over half the room, not the item failed.
#[test]
fn a_window_a_server_refuses_for_its_size_is_shown_again_over_half_the_room() {
    let context = 4500;
    // The provider states a context of 16000 tokens and the server holds
    // less, as a server started with a smaller `--ctx` than the model's does.
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(context);
    });
    let dir = generated_from(&long_document(), &room).unwrap();
    assert_eq!(ids(&dir.path().join("generated")).len(), 7, "every section");
    let estimates = room.estimates.lock().unwrap().clone();
    assert!(
        estimates.iter().any(|e| *e > input_budget(context)),
        "the first windows were too large for the server: {estimates:?}"
    );
}
