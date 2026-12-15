// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that run on any
// organisation's documents without a rewritten recipe, for its clients. If
// your team needs expertise in reproducible machine-learning runs over
// documents you cannot move, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Bindings: the values a recipe leaves to the person who runs it (a
//! parameter, a model role, a host directory for an input) given at
//! invocation. A bound recipe plans as the recipe stating the same values,
//! every problem with the bindings is reported at once, and an input bound
//! to a host path is copied into the run and pinned, never read in place.

use std::path::{Path, PathBuf};

use serde_json::Value;
use splinter_factory::bindings::{apply, Bindings};
use splinter_factory::graph;
use splinter_factory::machine_config::MachineConfig;
use splinter_factory::resolve::{resolve_bound, Resolved};
use splinter_factory::run::{started_with, Factory, RunError, Services};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::{connections, Repo};

/// A recipe that leaves a parameter, a role and its documents to its caller.
const BOUND: &str = "schema: splinter.recipe/v2
name: read
params:
  passages: { type: integer }
inputs:
  docs: { kind: files }
models: { judge: ~ }
stages:
  - { id: sections, uses: source.ingest, inputs: { documents: $inputs.docs } }
  - id: found
    uses: knowledge.query
    inputs: { sections: $stages.sections.sections }
    with: { questions: questions.yaml, passages: $params.passages }
";

/// The same recipe stating what `BOUND` is given, the documents in the
/// repository.
const STATED: &str = "schema: splinter.recipe/v2
name: read
params:
  passages: { type: integer, default: 2 }
inputs:
  docs: { kind: files, path: documents }
models: { judge: \"hosted:org/judge\" }
stages:
  - { id: sections, uses: source.ingest, inputs: { documents: $inputs.docs } }
  - id: found
    uses: knowledge.query
    inputs: { sections: $stages.sections.sections }
    with: { questions: questions.yaml, passages: $params.passages }
";

const POLICY: &str =
    "# Shop policy\n\nOrders ship on weekdays.\n\n## Refunds\n\nRefunds are paid within 14 days.\n";

fn machine() -> MachineConfig {
    MachineConfig::parse("schema: splinter.config/v1\n").unwrap()
}

fn bindings(docs: &Path) -> Bindings {
    let mut bound = Bindings::default();
    bound
        .bind_input(&format!("docs={}", docs.display()))
        .unwrap();
    bound.bind_model("judge=hosted:org/judge").unwrap();
    bound.bind_param("passages=2").unwrap();
    bound
}

/// `text` resolved in `repo` with the inputs `bound` names.
fn resolve_bound_text(repo: &Repo, text: &str, bound: &Bindings) -> Result<Resolved, String> {
    resolve_bound(
        &repo.root,
        text,
        connections(),
        &machine(),
        &bound.bound_inputs(),
    )
    .map_err(|e| e.to_string())
}

/// A directory outside the repository holding one document.
fn documents() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("policies")).unwrap();
    std::fs::write(dir.path().join("policies/policy.md"), POLICY).unwrap();
    dir
}

fn repository() -> Repo {
    let repo = Repo::new();
    repo.write("documents/policies/policy.md", POLICY);
    repo.write(
        "questions.yaml",
        "- How many days until refunds are paid?\n",
    );
    repo
}

#[test]
fn a_recipe_bound_at_invocation_plans_as_the_recipe_stating_the_same_values() {
    let repo = repository();
    let docs = documents();
    let bound = bindings(&docs.path().join("policies"));
    let text = apply(BOUND, &bound).unwrap();
    let from_flags = resolve_bound_text(&repo, &text, &bound).unwrap();
    let stated = resolve_bound_text(&repo, STATED, &Bindings::default()).unwrap();
    assert_eq!(from_flags.compiled.stages, stated.compiled.stages);
    assert_eq!(from_flags.compiled.models, stated.compiled.models);
    assert_eq!(from_flags.plan.stages, stated.plan.stages);
}

#[test]
fn flags_win_over_the_file_and_the_file_over_the_recipe() {
    let file = Bindings::from_file(
        "schema: splinter.bindings/v1\nparams: { passages: 1 }\nmodels: { judge: \"hosted:org/file\" }\n",
    )
    .unwrap();
    let mut flags = Bindings::default();
    flags.bind_param("passages=3").unwrap();
    let text = apply(BOUND, &file.over(flags)).unwrap_err();
    // The input is still unbound, so only that is reported: the values are fine.
    assert_eq!(text.0, ["input docs is not bound: give --input docs=PATH"]);

    let mut all = Bindings::from_file(
        "schema: splinter.bindings/v1\nparams: { passages: 1 }\nmodels: { judge: \"hosted:org/file\" }\n",
    )
    .unwrap();
    let mut flags = Bindings::default();
    flags.bind_param("passages=3").unwrap();
    flags.bind_input("docs=/somewhere").unwrap();
    all = all.over(flags);
    let recipe = graph::parse(&apply(BOUND, &all).unwrap()).unwrap();
    assert_eq!(recipe.params["passages"].default, Some(Value::from(3)));
    assert_eq!(
        recipe.models["judge"].as_ref().unwrap().to_string(),
        "hosted:org/file"
    );
}

#[test]
fn every_unknown_ill_typed_or_missing_binding_is_reported_at_once() {
    let mut wrong = Bindings::default();
    wrong.bind_param("passages=many").unwrap();
    wrong.bind_param("nope=1").unwrap();
    wrong.bind_model("ghost=hosted:org/x").unwrap();
    wrong.bind_input("pages=/somewhere").unwrap();
    let problems = apply(BOUND, &wrong).unwrap_err().0;
    assert_eq!(
        problems,
        [
            "the recipe has no parameter nope",
            "parameter passages takes an integer, and its value is \"many\"",
            "the recipe has no model role ghost",
            "the recipe has no input pages",
            "input docs is not bound: give --input docs=PATH",
        ]
    );

    let problems = apply(BOUND, &Bindings::default()).unwrap_err().0;
    assert_eq!(
        problems,
        [
            "parameter passages has no value: give --param passages=VALUE",
            "input docs is not bound: give --input docs=PATH",
        ]
    );

    // A library caller that resolves without applying is refused the same way.
    let unbound = STATED.replace(", path: documents", "");
    let refused = resolve_bound_text(&repository(), &unbound, &Bindings::default()).unwrap_err();
    assert!(
        refused.contains("input docs: no path is bound: give --input docs=PATH"),
        "{refused}"
    );

    let mut placed = Bindings::default();
    placed.bind_input("docs=/somewhere").unwrap();
    let problems = apply(STATED, &placed).unwrap_err().0;
    assert_eq!(
        problems,
        ["input docs is a repository path in the recipe (documents); only an input declared without a path is bound with --input"]
    );
}

/// What a run of `BOUND` is started with.
struct Started {
    run: tempfile::TempDir,
    /// The repository the run was started in, which a resume reads again.
    _repository: Repo,
}

fn services(backend: &FakeBackend) -> Services<'_> {
    Services {
        withdrawals: None,
        backend,
        trainer: None,
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    }
}

fn start(docs: &Path) -> Started {
    let repo = repository();
    let bound = bindings(docs);
    let text = apply(BOUND, &bound).unwrap();
    let resolved = resolve_bound_text(&repo, &text, &bound).unwrap();
    let run = tempfile::tempdir().unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    Factory::open(&resolved, run.path(), services(&backend), "test")
        .unwrap()
        .run()
        .unwrap();
    Started {
        run,
        _repository: repo,
    }
}

/// The run in `started` resolved again as a resume does: from what the run
/// recorded, with no flags.
fn resume(started: &Started) -> Result<Resolved, String> {
    let from = started_with(started.run.path()).unwrap();
    resolve_bound(
        &from.repository,
        &from.recipe,
        connections(),
        &machine(),
        &from.bound,
    )
    .map_err(|e| e.to_string())
}

fn open(started: &Started, resolved: &Resolved) -> Result<(), RunError> {
    let backend = FakeBackend::with(Outcome::Pass);
    let mut factory = Factory::open(resolved, started.run.path(), services(&backend), "test")?;
    factory.run().map(|_| ())
}

#[test]
fn an_external_directory_is_copied_pinned_and_recorded_with_the_run() {
    let docs = documents();
    let policies = docs.path().join("policies");
    let started = start(&policies);
    assert!(
        started
            .run
            .path()
            .join("sections/policies-policy.md--002/source.json")
            .is_file(),
        "the run reads the copy, named by the bound directory"
    );
    let origin: Value =
        serde_json::from_slice(&std::fs::read(started.run.path().join("origin.json")).unwrap())
            .unwrap();
    let canonical: PathBuf = std::fs::canonicalize(&policies).unwrap();
    assert_eq!(origin["inputs"]["docs"], serde_json::json!([canonical]));
    let lock: Value = serde_json::from_slice(
        &std::fs::read(started.run.path().join("recipe.lock.json")).unwrap(),
    )
    .unwrap();
    assert!(lock["files"]["input:docs"].is_string(), "{lock:#}");
    // A resume needs no flags, and finds nothing to do.
    open(&started, &resume(&started).unwrap()).unwrap();
}

#[test]
fn a_symbolic_link_in_an_external_directory_is_refused() {
    let docs = documents();
    std::os::unix::fs::symlink("/etc/hostname", docs.path().join("policies/link.md")).unwrap();
    let repo = repository();
    let bound = bindings(&docs.path().join("policies"));
    let text = apply(BOUND, &bound).unwrap();
    let refused = resolve_bound_text(&repo, &text, &bound).unwrap_err();
    assert!(
        refused.contains("input docs") && refused.contains("a symbolic link is not an input"),
        "{refused}"
    );
}

#[test]
fn a_resume_refuses_an_external_input_changed_after_the_start() {
    let docs = documents();
    let policies = docs.path().join("policies");
    let started = start(&policies);
    std::fs::write(
        policies.join("policy.md"),
        "# Shop policy\n\nEverything changed.\n",
    )
    .unwrap();
    let again = resume(&started).unwrap();
    match open(&started, &again) {
        Err(RunError::InputsChanged(changes)) => {
            assert_eq!(changes, ["input:docs changed"]);
        }
        other => panic!("expected InputsChanged, got {:?}", other.err()),
    }
}

#[test]
fn a_resume_continues_from_the_committed_copy_when_the_external_path_is_gone() {
    let docs = documents();
    let started = start(&docs.path().join("policies"));
    drop(docs);
    open(&started, &resume(&started).unwrap()).unwrap();
}

#[test]
fn an_input_inside_the_run_directory_is_refused() {
    let repo = repository();
    let run = tempfile::tempdir().unwrap();
    std::fs::create_dir(run.path().join("in")).unwrap();
    std::fs::write(run.path().join("in/policy.md"), POLICY).unwrap();
    let bound = bindings(&run.path().join("in"));
    let text = apply(BOUND, &bound).unwrap();
    let resolved = resolve_bound_text(&repo, &text, &bound).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let refused = Factory::open(&resolved, run.path(), services(&backend), "test")
        .err()
        .expect("refused")
        .to_string();
    assert!(refused.contains("inside the run directory"), "{refused}");
}

/// A run directory inside a bound input would have the input copied into the
/// run, which holds the copy: it is refused before any copying starts.
#[test]
fn a_run_directory_inside_an_input_is_refused() {
    let repo = repository();
    let docs = documents();
    let bound = bindings(&docs.path().join("policies"));
    let text = apply(BOUND, &bound).unwrap();
    let resolved = resolve_bound_text(&repo, &text, &bound).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let run = docs.path().join("policies/run");
    let refused = Factory::open(&resolved, &run, services(&backend), "test")
        .err()
        .expect("refused")
        .to_string();
    assert!(
        refused.contains("run directory") && refused.contains("is inside"),
        "{refused}"
    );
}

/// A recipe whose parameters are two seeds, one stated by a default, and
/// another integer that is no seed.
const SEEDED: &str = "schema: splinter.recipe/v2
name: seeded
params:
  seed: { type: integer }
  train_seed: { type: integer }
  fixed_seed: { type: integer, default: 3 }
  steps: { type: integer }
stages: []
";

/// A seed the person running did not state is drawn, so a run never repeats
/// by accident; the draw is written into the bound recipe, so the run
/// records it, and is reported, so passing it back reproduces the run. A
/// stated seed, a seed with a default and a parameter that is no seed are
/// left alone.
#[test]
fn a_seed_left_unstated_is_drawn_reported_and_recorded_in_the_bound_recipe() {
    let mut bound = Bindings::default();
    bound.bind_param("train_seed=9").unwrap();
    let mut next = 100;
    let drawn = bound
        .draw_seeds(SEEDED, || {
            next += 1;
            next
        })
        .unwrap();
    assert_eq!(drawn, [("seed".to_owned(), 101)]);
    assert_eq!(bound.params["seed"], 101);
    assert_eq!(bound.params["train_seed"], 9, "a stated seed stands");

    // Only the parameter that is no seed is still missing; the draw is in
    // the text the run locks.
    let problems = apply(SEEDED, &bound).unwrap_err().0.join("\n");
    assert_eq!(
        problems,
        "parameter steps has no value: give --param steps=VALUE"
    );
    bound.bind_param("steps=5").unwrap();
    let text = apply(SEEDED, &bound).unwrap();
    let recipe = graph::parse(&text).unwrap();
    assert_eq!(recipe.params["seed"].default, Some(Value::from(101)));
    assert_eq!(recipe.params["fixed_seed"].default, Some(Value::from(3)));
}

#[test]
fn bindings_written_as_a_document_read_back_as_the_same_bindings() {
    let docs = documents();
    let mut bound = bindings(docs.path());
    bound.bind_input("docs=/archive/other").unwrap();
    bound.bind_param("passages=7").unwrap();
    let text = bound.to_document();
    assert!(text.starts_with("schema: splinter.bindings/v1"), "{text}");
    assert_eq!(Bindings::from_file(&text).unwrap(), bound, "{text}");
    assert_eq!(
        Bindings::default().to_document().trim(),
        "schema: splinter.bindings/v1",
        "an empty section is left out"
    );
}

#[test]
fn a_reseeded_recipe_draws_every_seed_it_states_and_nothing_else() {
    // seed: the recipe states seeds so that reseeding has something to change.
    let recipe = r"schema: splinter.recipe/v2
name: r
params:
  seed: { type: integer, default: 3 }
  passages: { type: integer, default: 2 }
stages:
  - { id: a, uses: tasks.pin, with: { split: train } }
  - { id: b, uses: attempt.collect, with: { attempts: 1, seed: 11 } }
";
    let mut next = 100;
    let (text, drawn) = splinter_factory::bindings::reseed(recipe, || {
        next += 1;
        next
    })
    .unwrap();
    assert_eq!(
        drawn,
        [
            ("params.seed".to_owned(), 101),
            ("stages.b.seed".to_owned(), 102)
        ]
    );
    let parsed = graph::parse(&text).unwrap();
    assert_eq!(parsed.params["seed"].default, Some(Value::from(101)));
    assert_eq!(parsed.params["passages"].default, Some(Value::from(2)));
    assert_eq!(parsed.stages[1].params["seed"], Value::from(102));
    assert_eq!(parsed.stages[1].params["attempts"], Value::from(1));
    let unseeded = "schema: splinter.recipe/v2\nname: r\nstages:\n  - { id: a, uses: tasks.pin, with: { split: train } }\n";
    let refused = splinter_factory::bindings::reseed(unseeded, || 1).unwrap_err();
    assert!(refused.to_string().contains("no seed"), "{refused}");
}
