// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose first steps work on
// a machine nobody configured, for its clients. If your team needs expertise
// in making a new user's first run work, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: the factory's commands, run as a new user runs them - the real
//! binary, an empty home, no environment - in a task repository: a recipe
//! validates with the connections the repository ships; a model no
//! connections file reaches is refused naming the files read; a file that is
//! not a recipe says what it is; and every command given a run directory that
//! is not there says so, exits non-zero and creates nothing.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

/// An empty home holding a task repository of one task.
struct Repository {
    home: PathBuf,
    root: PathBuf,
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

impl Repository {
    fn new(name: &str) -> Self {
        let home = std::env::temp_dir().join(format!(
            "splinter-factory-cli-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&home);
        let root = home.join("bench");
        let task = root.join("tasks/demo/train/001-one");
        write(&task.join("task.toml"), "[task]\nname = \"demo/one\"\n");
        write(&task.join("instruction.md"), "Do it.\n");
        write(&task.join("tests/test.sh"), "exit 0\n");
        write(
            &root.join("collections/demo.yaml"),
            "schema: splinter.collection/v1\nname: demo\nroot: tasks/demo\n",
        );
        write(
            &root.join("environments/demo.yaml"),
            "schema: splinter.environment/v1\nnetwork: { mode: model-gateway-only }\n",
        );
        // seed: a recipe states its pass's seed; nothing runs here.
        write(
            &root.join("recipes/demo.yaml"),
            "schema: splinter.recipe/v2\nname: demo\n\
             inputs: { course: { kind: files, path: collections/demo.yaml } }\n\
             models: { teacher: \"hosted:some/model\" }\nstages:\n\
             \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n\
             \x20 - { id: hosted, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, \
             with: { agent: sven, model: teacher, environment: environments/demo.yaml, attempts: 1, seed: 1 } }\n",
        );
        Self { home, root }
    }

    /// `splinter args...` in the repository with this home and nothing else.
    fn run(&self, args: &[&str]) -> (i32, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args(args)
            .env_clear()
            .env("HOME", &self.home)
            .current_dir(&self.root)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        (output.status.code().unwrap_or(-1), text)
    }
}

impl Drop for Repository {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

#[test]
fn a_recipe_validates_with_the_connections_its_repository_ships() {
    let repo = Repository::new("connections");
    let (code, text) = repo.run(&["validate", "recipes/demo.yaml"]);
    assert_ne!(code, 0, "{text}");
    assert!(
        text.contains("hosted:some/model") && text.contains("connections.yaml"),
        "the refusal names where connections were looked for: {text}"
    );
    // A connection the repository ships resolves its models ...
    write(
        &repo.root.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    );
    let (code, text) = repo.run(&["validate", "recipes/demo.yaml"]);
    assert_eq!(code, 0, "{text}");
    // ... but a credential is the machine's to give: a repository that names
    // one is refused until this machine's configuration defines the connection.
    write(
        &repo.root.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\", token: \"file:/run/keys/key\" }\n",
    );
    let (code, text) = repo.run(&["validate", "recipes/demo.yaml"]);
    assert_ne!(code, 0, "{text}");
    assert!(
        text.contains("config.yaml"),
        "the refusal names the machine's file: {text}"
    );
    write(
        &repo.home.join(".config/splinter/config.yaml"),
        "schema: splinter.config/v1\nconnections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\", token: \"file:/run/keys/key\" }\n",
    );
    let (code, text) = repo.run(&["validate", "recipes/demo.yaml"]);
    assert_eq!(code, 0, "{text}");
}

#[test]
fn a_file_that_is_not_a_recipe_says_what_it_is() {
    let repo = Repository::new("not-a-recipe");
    let (code, text) = repo.run(&["validate", "collections/demo.yaml"]);
    assert_ne!(code, 0);
    assert!(
        text.contains("splinter.collection/v1 file, not a recipe"),
        "{text}"
    );
}

#[test]
fn a_run_directory_that_is_not_there_is_refused_and_nothing_is_created() {
    let repo = Repository::new("no-run");
    for command in [
        vec!["status", "runs/none"],
        vec!["inspect", "runs/none"],
        vec!["resume", "runs/none"],
        vec!["cancel", "runs/none"],
        vec!["report", "runs/none"],
        vec!["verify", "runs/none"],
        vec!["export", "runs/none", "--out", "x.tar.zst"],
        vec!["index", "runs/none"],
    ] {
        let (code, text) = repo.run(&command);
        assert_ne!(code, 0, "{command:?}: {text}");
        assert!(
            text.contains("runs/none does not exist"),
            "{command:?}: {text}"
        );
    }
    assert!(!repo.root.join("runs").exists(), "no command created a run");
}

#[test]
fn an_expanded_plan_shows_each_stage_with_its_parameters_and_sources() {
    let repo = Repository::new("expanded");
    write(
        &repo.root.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    );
    let (code, text) = repo.run(&["--json", "plan", "--expanded", "recipes/demo.yaml"]);
    assert_eq!(code, 0, "{text}");
    let plan: serde_json::Value = serde_json::from_str(&text).unwrap();
    let hosted = &plan["stages"][1];
    assert_eq!(hosted["key"], "hosted");
    assert_eq!(hosted["inputs"]["tasks"][0], "$stages.tasks.tasks");
    assert_eq!(hosted["params"]["attempts"], 1);
    assert_eq!(hosted["params"]["model"], "teacher");
}

#[test]
fn the_standard_workflows_are_listed_and_each_can_be_read() {
    let repo = Repository::new("workflows");
    let (code, text) = repo.run(&["--json", "workflows"]);
    assert_eq!(code, 0, "{text}");
    let listed: serde_json::Value = serde_json::from_str(&text).unwrap();
    let names: Vec<&str> = listed["workflows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"learning.sft@1"), "{names:?}");
    let (code, text) = repo.run(&["workflows", "std:learning.sft@1"]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("name: learning.sft"), "{text}");
    let (code, text) = repo.run(&["workflows", "no.such@1"]);
    assert_ne!(code, 0, "{text}");
}

#[test]
fn a_studys_cells_run_in_order_and_share_what_they_have_in_common() {
    let repo = Repository::new("study");
    for n in 2..=8 {
        let task = repo.root.join(format!("tasks/demo/train/00{n}-more"));
        write(
            &task.join("task.toml"),
            &format!("[task]\nname = \"demo/{n}\"\n"),
        );
        write(&task.join("instruction.md"), "Do it.\n");
        write(&task.join("tests/test.sh"), "exit 0\n");
    }
    // seed: the holdout's seed only fixes which tasks are on each side; the test
    // asserts reuse, which holds for any seed.
    write(
        &repo.root.join("recipes/split.yaml"),
        "schema: splinter.recipe/v2\nname: split\n\
         params: { side: { type: string, default: kept } }\n\
         inputs: { course: { kind: files, path: collections/demo.yaml } }\nstages:\n\
         \x20 - { id: all, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n\
         \x20 - { id: part, uses: tasks.pin, inputs: { collection: $inputs.course }, \
         with: { split: train, holdout: { percent: 50, seed: 3, side: $params.side } } }\n",
    );
    write(
        &repo.root.join("studies/sides.yaml"),
        "schema: splinter.study/v1\nname: sides\nrecipe: recipes/split.yaml\n\
         matrix: { side: { kept: { side: kept }, held: { side: held } } }\n",
    );
    let (code, text) = repo.run(&["study", "plan", "studies/sides.yaml"]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("kept") && text.contains("held"), "{text}");
    let out = repo.home.join("runs/sides");
    let out = out.to_str().unwrap();
    let (code, text) = repo.run(&["study", "run", "studies/sides.yaml", "--out", out]);
    assert_eq!(code, 0, "{text}");
    // The second cell reuses the stage both cells share and computes its own.
    let held = text.split("of split-held").nth(1).unwrap();
    assert!(
        held.lines()
            .any(|l| l.contains("all") && l.contains("reused")),
        "{text}"
    );
    assert!(
        held.lines()
            .any(|l| l.contains("part") && l.contains("computed")),
        "{text}"
    );
    let (code, text) = repo.run(&[
        "study",
        "run",
        "studies/sides.yaml",
        "--out",
        out,
        "--cell",
        "nope",
    ]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("its cells: kept, held"), "{text}");
}

/// Task folders kept outside the repository, under `dir`: two train tasks and
/// one eval task of the collection `outside`.
fn outside_collection(dir: &Path) {
    for (split, name) in [("train", "001-a"), ("train", "002-b"), ("eval", "003-c")] {
        let task = dir.join(format!("outside/{split}/{name}"));
        write(
            &task.join("task.toml"),
            &format!("[task]\nname = \"outside/{name}\"\n"),
        );
        write(&task.join("instruction.md"), "Do it.\n");
        write(&task.join("tests/test.sh"), "exit 0\n");
    }
}

/// A recipe that pins the train split of a collection bound at invocation.
const BOUND_PIN: &str = "schema: splinter.recipe/v2\nname: bound\n\
    params: { side: { type: string, default: kept } }\n\
    inputs: { pool: { kind: files } }\nstages:\n\
    \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.pool }, with: { split: train } }\n";

#[test]
fn a_collection_bound_at_invocation_is_pinned_from_the_runs_own_copy() {
    let repo = Repository::new("bound-pin");
    let outside = repo.home.join("elsewhere");
    outside_collection(&outside);
    write(&repo.root.join("recipes/bound.yaml"), BOUND_PIN);
    let pool = format!("pool={}", outside.join("outside").display());
    let out = repo.home.join("runs/bound");
    let (code, text) = repo.run(&[
        "run",
        "recipes/bound.yaml",
        "--input",
        &pool,
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{text}");
    let pinned = std::fs::read_to_string(out.join("tasks/collection.json")).unwrap();
    assert!(
        pinned.contains("001-a") && pinned.contains("002-b"),
        "{pinned}"
    );
    assert!(
        !pinned.contains("003-c"),
        "the eval task is not of the train split: {pinned}"
    );

    // The run reads its own copy: the host folders may go, and a resume is
    // answered from what the run pinned.
    std::fs::remove_dir_all(&outside).unwrap();
    let (code, text) = repo.run(&["resume", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
}

#[test]
fn a_study_binds_its_cells_inputs_and_refuses_a_parameter_a_cell_sets() {
    let repo = Repository::new("bound-study");
    let outside = repo.home.join("elsewhere");
    outside_collection(&outside);
    write(&repo.root.join("recipes/bound.yaml"), BOUND_PIN);
    write(
        &repo.root.join("studies/sides.yaml"),
        "schema: splinter.study/v1\nname: sides\nrecipe: recipes/bound.yaml\n\
         matrix: { side: { kept: { side: kept }, held: { side: held } } }\n",
    );
    let pool = format!("pool={}", outside.join("outside").display());
    let (code, text) = repo.run(&["study", "plan", "studies/sides.yaml"]);
    assert_ne!(
        code, 0,
        "an unbound input is a problem of every cell: {text}"
    );
    assert!(text.contains("pool"), "{text}");
    let (code, text) = repo.run(&["study", "plan", "studies/sides.yaml", "--input", &pool]);
    assert_eq!(code, 0, "{text}");
    let (code, text) = repo.run(&[
        "study",
        "plan",
        "studies/sides.yaml",
        "--input",
        &pool,
        "--param",
        "side=other",
    ]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("side"), "{text}");
    let out = repo.home.join("runs/sides");
    let (code, text) = repo.run(&[
        "study",
        "run",
        "studies/sides.yaml",
        "--out",
        out.to_str().unwrap(),
        "--input",
        &pool,
    ]);
    assert_eq!(code, 0, "{text}");
    assert!(
        out.join("kept").is_dir() && out.join("held").is_dir(),
        "{text}"
    );
}

#[test]
fn a_task_written_as_a_manifest_is_pinned_as_the_harbor_task_it_stands_for() {
    let repo = Repository::new("manifest");
    write(
        &repo.root.join("environments/edit/environment.yaml"),
        "schema: splinter.environment/v1\nimage: { dockerfile: Dockerfile }\n",
    );
    write(
        &repo.root.join("environments/edit/Dockerfile"),
        "FROM debian:trixie-slim\n",
    );
    write(
        &repo.root.join("tasks/demo/train/002-manifest.yaml"),
        "schema: splinter.task/v1\nenvironment: environments/edit/environment.yaml\n\
         instruction: Write hello to a.txt.\nexpected: { files: { a.txt: \"hello\\n\" } }\n",
    );
    write(
        &repo.root.join("recipes/pin.yaml"),
        "schema: splinter.recipe/v2\nname: pin\n\
         inputs: { course: { kind: files, path: collections/demo.yaml } }\nstages:\n\
         \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n",
    );
    let out = repo.home.join("runs/pin");
    let (code, text) = repo.run(&["run", "recipes/pin.yaml", "--out", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
    let task = out.join("tasks/train/002-manifest");
    assert!(task.join("task.toml").is_file(), "{text}");
    assert_eq!(
        std::fs::read_to_string(task.join("tests/expected/a.txt")).unwrap(),
        "hello\n"
    );
    assert!(out.join("tasks/train/001-one/task.toml").is_file());
}

#[test]
fn the_operator_sdk_is_written_where_asked_to_run_an_operator_outside_splinter() {
    let repo = Repository::new("operator-sdk");
    let out = repo.home.join("sdk");
    let (code, text) = repo.run(&["operator-sdk", "--out", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
    let module = std::fs::read_to_string(out.join("splinter_operator.py")).unwrap();
    assert!(module.contains("REQUEST_SCHEMA = \"splinter.operator-request/1\""));
}

#[test]
fn a_loop_is_planned_as_the_recipe_its_next_generations_run() {
    let repo = Repository::new("loop");
    // seed: a generation's seed is data the plan prints; nothing runs.
    write(
        &repo.root.join("lineage.yaml"),
        "schema: splinter.lineage/v1\nname: demo-loop\nrecipe: recipes/demo.yaml\n\
         from: { generation: 1, release: release, replay: [$stages.sft.dataset], held_out: [$stages.tasks.tasks] }\n\
         generation:\n  workflow: workflows/generation.yaml\n  seeds: { champion_seed: 41 }\n  seed_step: 10\n\
         \x20 retention: { plan: eval/held.yaml, profile: chat }\nstop: { generations: 3 }\n",
    );
    let (code, text) = repo.run(&["loop", "plan", "lineage.yaml", "--generations", "2"]);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("champion-g3: champion:.#release-g2"),
        "{text}"
    );
    assert!(text.contains("champion_seed: 51"), "{text}");
}

/// A recipe that leaves a parameter, a model role and its documents to
/// whoever runs it.
const UNBOUND: &str = "schema: splinter.recipe/v2\nname: read\n\
    params: { passages: { type: integer } }\n\
    inputs: { docs: { kind: files } }\n\
    models: { judge: ~ }\nstages:\n\
    \x20 - { id: sections, uses: source.ingest, inputs: { documents: $inputs.docs } }\n\
    \x20 - { id: found, uses: knowledge.query, inputs: { sections: $stages.sections.sections }, \
    with: { questions: questions.yaml, passages: $params.passages } }\n";

#[test]
fn a_recipe_is_bound_at_the_command_line_and_every_missing_binding_is_reported_together() {
    let repo = Repository::new("bindings");
    write(&repo.root.join("recipes/read.yaml"), UNBOUND);
    write(&repo.root.join("questions.yaml"), "- What is the policy?\n");
    write(
        &repo.root.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    );
    let docs = repo.home.join("documents");
    write(
        &docs.join("policy.md"),
        "# Policy\n\nOrders ship on weekdays.\n",
    );

    let (code, text) = repo.run(&["validate", "recipes/read.yaml"]);
    assert_ne!(code, 0, "{text}");
    for missing in ["parameter passages has no value", "input docs is not bound"] {
        assert!(text.contains(missing), "{missing:?} in {text}");
    }

    // A role needs a model only when a stage that runs uses it: no stage here
    // uses `judge`, so the plan needs only the parameter and the input.
    let docs = docs.to_string_lossy().into_owned();
    let input = format!("docs={docs}");
    let by_flags = [
        "plan",
        "recipes/read.yaml",
        "--expanded",
        "--input",
        input.as_str(),
        "--param",
        "passages=2",
    ];
    let (code, expanded) = repo.run(&by_flags);
    assert_eq!(code, 0, "{expanded}");
    assert!(expanded.contains("\"passages\": 2"), "{expanded}");

    // The same bindings from a file give the same plan; a flag beats the file.
    write(
        &repo.root.join("archive.yaml"),
        &format!(
            "schema: splinter.bindings/v1\ninputs: {{ docs: {docs} }}\n\
             models: {{ judge: \"hosted:some/model\" }}\nparams: {{ passages: 9 }}\n"
        ),
    );
    let (code, from_file) = repo.run(&[
        "plan",
        "recipes/read.yaml",
        "--expanded",
        "--bindings",
        "archive.yaml",
        "--param",
        "passages=2",
    ]);
    assert_eq!(code, 0, "{from_file}");
    assert_eq!(from_file, expanded);
}

#[test]
fn a_standard_workflow_is_planned_on_its_own_and_names_everything_it_still_needs() {
    let repo = Repository::new("standard");
    let (code, text) = repo.run(&["plan", "std:learning.sft@1"]);
    assert_ne!(code, 0, "{text}");
    // A model role left open is refused when the recipe compiles, and only
    // if a stage that runs uses it, so binding names the rest.
    for missing in [
        "input collection is not bound",
        "input attempts is not bound",
        "input exams is not bound",
        "parameter exam_plan has no value",
    ] {
        assert!(text.contains(missing), "{missing:?} in {text}");
    }
    // A seed that is not given is drawn, never a stated default, so it is
    // not among what is missing.
    assert!(!text.contains("holdout_seed has no value"), "{text}");
    let (code, text) = repo.run(&["plan", "std:nothing@1"]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("no standard workflow nothing@1"), "{text}");
}

/// A plan or a validation only checks a recipe: the seed it had to draw is
/// not the one a later run draws, so it says the seed is drawn when the run
/// starts and names none.
#[test]
fn a_plan_does_not_claim_a_seed_the_run_will_not_use() {
    let repo = Repository::new("seeded-plan");
    write(
        &repo.root.join("recipes/seeded.yaml"),
        "schema: splinter.recipe/v2\nname: seeded\nparams:\n  seed: { type: integer }\nstages: []\n",
    );
    for command in ["plan", "validate"] {
        let (code, text) = repo.run(&[command, "recipes/seeded.yaml"]);
        assert_eq!(code, 0, "{text}");
        assert!(
            text.contains("no --param seed given: a seed is drawn when the run starts"),
            "{text}"
        );
        assert!(!text.contains("using seed"), "{text}");
    }
}

#[test]
fn a_run_reads_back_through_query_as_json_and_yaml() {
    let repo = Repository::new("query");
    write(
        &repo.root.join("recipes/pin.yaml"),
        "schema: splinter.recipe/v2\nname: pin\n\
         inputs: { course: { kind: files, path: collections/demo.yaml } }\nstages:\n\
         \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n",
    );
    let out = repo.home.join("runs/pin");
    let run = out.to_str().unwrap();
    let (code, text) = repo.run(&["run", "recipes/pin.yaml", "--out", run]);
    assert_eq!(code, 0, "{text}");

    let runs_root = repo.home.join("runs");
    let (code, text) = repo.run(&["--json", "query", "runs", runs_root.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
    let runs: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(runs[0]["recipe"], "pin");
    assert_eq!(runs[0]["stages"]["completed"], 1);
    assert_eq!(
        runs[0]["read_from"], "database",
        "its controller ran on this host"
    );

    let (code, text) = repo.run(&["--yaml", "query", "stages", run]);
    assert_eq!(code, 0, "{text}");
    let stages: serde_json::Value = serde_yaml::from_str(&text).unwrap();
    assert_eq!(stages[0]["key"], "tasks");
    assert_eq!(stages[0]["origin"]["origin"], "ran");
    // A reader on another host reads the run's files, and says so.
    let (code, text) = repo.run(&["--job-owner", "elsewhere", "query", "stages", run]);
    assert_eq!(code, 0, "{text}");
    assert!(text.starts_with("(read from its files"), "{text}");

    // Not an attempt stage, a path outside the run, a filter that does not
    // parse: each refused, never an empty answer.
    for args in [
        vec!["query", "trials", run, "--stage", "tasks"],
        vec!["query", "trials", run, "--stage", "../pin"],
        vec![
            "query",
            "trials",
            run,
            "--stage",
            "tasks",
            "--arm",
            "candidate",
        ],
        vec![
            "query",
            "trials",
            run,
            "--stage",
            "tasks",
            "--filter",
            "grade=maybe",
        ],
    ] {
        let (code, text) = repo.run(&args);
        assert_ne!(code, 0, "{args:?}: {text}");
    }
    let (code, text) = repo.run(&["query", "events", run, "--limit", "2"]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("next line 2"), "{text}");

    // Two runs compared: the runs and the seed back, and no evaluation to
    // pair; one run alone is refused by the grammar.
    let again = repo.home.join("runs/pin-again");
    let (code, text) = repo.run(&["run", "recipes/pin.yaml", "--out", again.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
    // seed: the intervals' seed is echoed back; with no evaluation nothing draws from it.
    let (code, text) = repo.run(&[
        "--json",
        "query",
        "compare",
        run,
        again.to_str().unwrap(),
        "--seed",
        "4",
    ]);
    assert_eq!(code, 0, "{text}");
    let compared: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(compared["seed"], 4);
    assert_eq!(compared["runs"][1], again.to_str().unwrap());
    assert_eq!(compared["evaluations"], serde_json::json!([]));
    let (code, _) = repo.run(&["query", "compare", run]);
    assert_ne!(code, 0);

    // A view saved in the project, listed, and run over the runs in it.
    let (code, text) = repo.run(&["run", "recipes/pin.yaml", "--out", "runs/inside"]);
    assert_eq!(code, 0, "{text}");
    let (code, text) = repo.run(&[
        "query", "view", "save", "pins", "--kind", "stages", "--sort", "-key", "--column", "key",
        "--column", "state",
    ]);
    assert_eq!(code, 0, "{text}");
    assert!(repo.root.join("views/pins.yaml").is_file());
    let (code, text) = repo.run(&["--json", "query", "view", "list"]);
    assert_eq!(code, 0, "{text}");
    let listed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(listed[0]["name"], "pins");
    let (code, text) = repo.run(&["--json", "query", "view", "run", "pins", "--page-size", "1"]);
    assert_eq!(code, 0, "{text}");
    let rows: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(rows["columns"], serde_json::json!(["key", "state"]));
    assert_eq!(
        rows["rows"]["items"][0]["cells"],
        serde_json::json!(["tasks", "completed"])
    );
    let (code, text) = repo.run(&[
        "query", "view", "save", "bad", "--kind", "stages", "--column", "colour",
    ]);
    assert_ne!(code, 0, "{text}");
    assert!(!repo.root.join("views/bad.yaml").exists());

    // The campaign readers: a loop directory, a study's arms, a probe.
    // seed: the intervals' seed, given so the drawn one is not printed; nothing is evaluated.
    let (code, text) = repo.run(&[
        "--json",
        "query",
        "loop",
        runs_root.to_str().unwrap(),
        "--seed",
        "1",
    ]);
    assert_eq!(code, 0, "{text}");
    let generations: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(generations["generations"], serde_json::json!([]));
    write(
        &repo.root.join("studies/pins.yaml"),
        "schema: splinter.study/v1\nname: pins\nrecipe: recipes/pin.yaml\n\
         matrix: { arm: { a: {}, b: {} } }\n",
    );
    let (code, text) = repo.run(&[
        "--json",
        "query",
        "study",
        "studies/pins.yaml",
        "--out",
        runs_root.to_str().unwrap(),
        "--seed",
        "1",
    ]);
    assert_eq!(code, 0, "{text}");
    let arms: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(arms["arms"][0]["cell"], "a");
    assert_eq!(arms["arms"][1]["run"], serde_json::Value::Null);
    let (code, text) = repo.run(&["query", "probe", run]);
    assert_ne!(code, 0, "a run that forked nothing is not a probe: {text}");

    // Nothing is excluded that the run does not hold as a trial.
    let (code, text) = repo.run(&[
        "derive",
        "exclude",
        run,
        "--stage",
        "tasks",
        "--slot",
        "tasks/x/0",
        "--reason",
        "r",
    ]);
    assert_ne!(code, 0, "{text}");
    assert!(!repo.root.join("reviews/decisions.jsonl").exists());
    // seed: the continuation's seed, given so none is drawn; the request is refused first.
    let derived = repo.home.join("runs/derived");
    let (code, text) = repo.run(&[
        "derive",
        "corrections",
        run,
        "--stage",
        "tasks",
        "--slot",
        "tasks/x/0",
        "--teacher",
        "teacher",
        "--instruction",
        "prompts/locate.md",
        "--output-schema",
        "schemas/fork.json",
        "--seed",
        "3",
        "--out",
        derived.to_str().unwrap(),
    ]);
    assert_ne!(code, 0, "{text}");
    assert!(!derived.exists(), "nothing is forked for a refused request");
}

/// A run carried out with `--serve-status` serves its state while its
/// controller runs and records where; the request is kept for later
/// controllers, an address beyond loopback needs plaintext allowed, an
/// export leaves the token out, and `--no-serve-status` forgets it.
#[test]
fn a_served_run_records_its_endpoint_and_its_token_stays_home() {
    use std::os::unix::fs::PermissionsExt;
    let repo = Repository::new("served");
    write(
        &repo.root.join("recipes/pin.yaml"),
        "schema: splinter.recipe/v2\nname: pin\n\
         inputs: { course: { kind: files, path: collections/demo.yaml } }\nstages:\n\
         \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n",
    );
    let out = repo.home.join("runs/pin");
    let run = out.to_str().unwrap();
    let (code, text) = repo.run(&["run", "recipes/pin.yaml", "--out", run, "--serve-status"]);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("serving the run's status at http://127.0.0.1:"),
        "{text}"
    );
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join("state/endpoint.json")).unwrap()).unwrap();
    assert_eq!(record["requested"]["address"], "127.0.0.1:0");
    assert!(
        record["serving"].is_null(),
        "its controller ended: {record}"
    );
    let token = out.join("state/endpoint.token");
    let mode = std::fs::metadata(&token).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);

    // A later controller serves it without being asked.
    let (code, text) = repo.run(&["resume", run]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("serving the run's status"), "{text}");

    // Beyond loopback it serves TLS, under an authority published beside
    // the token; plaintext there only when allowed.
    let (code, text) = repo.run(&["resume", run, "--serve-status", "0.0.0.0:0"]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("status at https://"), "{text}");
    assert!(out.join("state/endpoint.ca.pem").is_file());
    let (code, text) = repo.run(&[
        "resume",
        run,
        "--serve-status",
        "0.0.0.0:0",
        "--allow-plaintext-status",
    ]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("status at http://"), "{text}");
    assert!(!out.join("state/endpoint.ca.pem").exists());
    let (code, text) = repo.run(&["resume", run, "--serve-status", "0.0.0.0:0"]);
    assert_eq!(code, 0, "{text}");

    let bundle = repo.home.join("pin.tar.zst");
    let (code, text) = repo.run(&["export", run, "--out", bundle.to_str().unwrap()]);
    assert_eq!(code, 0, "{text}");
    let listing = std::process::Command::new("tar")
        .args(["--zstd", "-tf"])
        .arg(&bundle)
        .output()
        .unwrap();
    let listing = String::from_utf8_lossy(&listing.stdout);
    assert!(listing.contains("state/events.jsonl"), "{listing}");
    assert!(!listing.contains("endpoint"), "{listing}");

    let (code, text) = repo.run(&["resume", run, "--no-serve-status"]);
    assert_eq!(code, 0, "{text}");
    assert!(!text.contains("serving the run's status"), "{text}");
    assert!(!out.join("state/endpoint.json").exists());
}
