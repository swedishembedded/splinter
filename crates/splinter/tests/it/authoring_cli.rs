// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning projects a person starts from
// nothing and fills with tasks of their own, for its clients. If your team
// needs expertise in authoring verifiable agent tasks, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a project starts empty. `splinter init DIR` without a template
//! writes a project file and only what a first task needs, refuses to write
//! over a project, and leaves `init --template` as it was. Run as a new user
//! runs it: the real binary, an empty home, no environment.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// An empty home.
pub(crate) struct Home(pub(crate) PathBuf);

impl Home {
    pub(crate) fn new(name: &str) -> Self {
        let home = std::env::temp_dir().join(format!(
            "splinter-authoring-cli-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        Self(home)
    }

    /// `splinter args...` in `dir` with this home and nothing else: its exit
    /// code and what it printed on either stream.
    pub(crate) fn run_in(&self, dir: &Path, args: &[&str]) -> (i32, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args(args)
            .env_clear()
            .env("HOME", &self.0)
            .current_dir(dir)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        (output.status.code().unwrap_or(-1), text)
    }

    /// `splinter --json args...` in `dir`: its exit code and its output as
    /// JSON.
    pub(crate) fn json_in(&self, dir: &Path, args: &[&str]) -> (i32, Value) {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
            .args(&all)
            .env_clear()
            .env("HOME", &self.0)
            .current_dir(dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
            panic!(
                "{args:?} printed no JSON ({e}): {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
        (output.status.code().unwrap_or(-1), value)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn an_empty_project_holds_a_project_file_and_what_a_first_task_needs() {
    let home = Home::new("empty");
    let (code, out) = home.json_in(&home.0, &["init", "project"]);
    assert_eq!(code, 0, "{out}");
    let project = home.0.join("project");
    let text = std::fs::read_to_string(project.join("splinter.yaml")).unwrap();
    assert!(text.contains("schema: splinter.project/v1"), "{text}");
    for dir in ["capabilities", "tasks"] {
        assert!(project.join(dir).is_dir(), "{dir} is made");
    }
    for file in [
        "collections/tasks.yaml",
        "environments/default.yaml",
        "environments/Dockerfile",
    ] {
        assert!(project.join(file).is_file(), "{file} is written");
    }
    assert!(!project.join("recipes").exists(), "no recipe is written");
    assert_eq!(out["template"], Value::Null, "{out}");

    // The project reads as one, and a second init writes over nothing.
    let (code, status) = home.json_in(&project, &["project", "status"]);
    assert_eq!(code, 0, "{status}");
    assert_eq!(status["runs"], serde_json::json!([]), "{status}");
    let (code, text) = home.run_in(&home.0, &["init", "project"]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("splinter.yaml"), "{text}");
}

#[test]
fn a_template_is_still_written_by_name() {
    let home = Home::new("template");
    let (code, text) = home.run_in(&home.0, &["init", "--template", "agent-sft", "repo"]);
    assert_eq!(code, 0, "{text}");
    assert!(home.0.join("repo/recipes/agent-sft.yaml").is_file());
    assert!(!home.0.join("repo/splinter.yaml").exists());
}

/// An empty project in `home`, at `home/project`.
pub(crate) fn empty_project(home: &Home) -> PathBuf {
    let (code, text) = home.run_in(&home.0, &["init", "project"]);
    assert_eq!(code, 0, "{text}");
    home.0.join("project")
}

#[test]
fn a_task_is_written_from_flags_or_a_spec_and_never_over_another() {
    let home = Home::new("new-task");
    let project = empty_project(&home);
    std::fs::write(home.0.join("solve.sh"), "echo hello > hello.txt\n").unwrap();
    std::fs::write(home.0.join("notes.txt"), "draft\n").unwrap();
    let solve = home.0.join("solve.sh");
    let notes = format!("notes.txt={}", home.0.join("notes.txt").display());
    let (code, made) = home.json_in(
        &project,
        &[
            "tasks",
            "new",
            "train/001-hello",
            "--instruction",
            "Write hello into hello.txt.",
            "--family",
            "files",
            "--file",
            &notes,
            "--verify",
            "grep -qx hello /app/hello.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt",
            "--solution",
            solve.to_str().unwrap(),
            "--tool",
            "lookup=lookup-server --stdio",
            "--agent-timeout",
            "120",
        ],
    );
    assert_eq!(code, 0, "{made}");
    assert_eq!(made["task"], "train/001-hello");
    assert!(
        made["revision"]["revision"].as_str().unwrap().len() > 16,
        "{made}"
    );
    assert_eq!(made["snapshot"]["tasks"], 1);
    let text = std::fs::read_to_string(project.join("tasks/train/001-hello.yaml")).unwrap();
    for part in [
        "schema: splinter.task/v1",
        "lookup-server",
        "draft",
        "agent_seconds: 120",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }

    // The same task again is refused; the file stays as it was.
    let (code, again) = home.run_in(
        &project,
        &[
            "tasks",
            "new",
            "train/001-hello",
            "--instruction",
            "Other.",
            "--expect",
            &notes,
        ],
    );
    assert_ne!(code, 0, "{again}");
    assert!(again.contains("already there"), "{again}");
    assert_eq!(
        std::fs::read_to_string(project.join("tasks/train/001-hello.yaml")).unwrap(),
        text
    );

    // A whole file is a task too; one that is no manifest is refused.
    let spec = home.0.join("spec.yaml");
    std::fs::write(
        &spec,
        "schema: splinter.task/v1\nenvironment: environments/default.yaml\n\
         instruction: Leave the notes as they are.\n\
         initial: { files: { notes.txt: \"a\\n\" } }\nexpected: { files: { notes.txt: \"a\\n\" } }\n",
    )
    .unwrap();
    let (code, text) = home.run_in(
        &project,
        &[
            "tasks",
            "new",
            "eval/001-keep",
            "--spec",
            spec.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "{text}");
    std::fs::write(&spec, "schema: splinter.recipe/v2\n").unwrap();
    let (code, text) = home.run_in(
        &project,
        &[
            "tasks",
            "new",
            "eval/002-bad",
            "--spec",
            spec.to_str().unwrap(),
        ],
    );
    assert_ne!(code, 0, "{text}");
    assert!(!project.join("tasks/eval/002-bad.yaml").exists());
}

#[test]
fn a_task_is_validated_from_its_files_and_never_passed_without_its_attempts() {
    let home = Home::new("validate");
    let project = empty_project(&home);
    let unverified = project.join("tasks/train/002-unverified");
    for (file, text) in [
        ("task.toml", "[task]\nname = \"unverified\"\n"),
        ("instruction.md", "Do it.\n"),
        ("environment/Dockerfile", "FROM ubuntu:24.04\n"),
    ] {
        let path = unverified.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let (code, out) = home.json_in(&project, &["tasks", "validate", "train/002-unverified"]);
    assert_eq!(code, 1, "{out}");
    let checks = &out["validations"][0]["checks"];
    assert_eq!(out["validations"][0]["valid"], false, "{out}");
    let files = checks
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "files")
        .unwrap();
    assert_eq!(files["outcome"], "failed", "{out}");
    assert_eq!(
        out["runs"],
        serde_json::json!([]),
        "nothing is attempted: {out}"
    );

    // A task whose files hold is attempted on the worker; with none on this
    // machine its executed checks are not run, and it is not valid.
    std::fs::write(home.0.join("expected.txt"), "hello\n").unwrap();
    let expected = format!("hello.txt={}", home.0.join("expected.txt").display());
    let (code, text) = home.run_in(
        &project,
        &[
            "tasks",
            "new",
            "train/001-hello",
            "--instruction",
            "Write hello into hello.txt.",
            "--expect",
            &expected,
        ],
    );
    assert_eq!(code, 0, "{text}");
    // seed: no worker runs here, so nothing draws from it.
    let (code, out) = home.json_in(
        &project,
        &["tasks", "validate", "train/001-hello", "--seed", "3"],
    );
    assert_eq!(code, 1, "{out}");
    let validation = &out["validations"][0];
    assert_eq!(validation["valid"], false, "{out}");
    let verifier = validation["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "verifier-runs")
        .unwrap();
    assert_eq!(verifier["outcome"], "not-run", "{out}");
    assert!(
        verifier["detail"]
            .as_str()
            .unwrap()
            .contains("no execution worker"),
        "{out}"
    );

    let records = std::fs::read_to_string(project.join("records/task-validations.jsonl")).unwrap();
    assert_eq!(records.lines().count(), 2, "{records}");
}

#[test]
fn what_the_worker_prints_never_reaches_a_json_answer() {
    let home = Home::new("worker-noise");
    let project = empty_project(&home);
    std::fs::write(home.0.join("expected.txt"), "hello\n").unwrap();
    std::fs::write(home.0.join("solve.sh"), "echo hello > hello.txt\n").unwrap();
    let expected = format!("hello.txt={}", home.0.join("expected.txt").display());
    let solve = home.0.join("solve.sh");
    let (code, text) = home.run_in(
        &project,
        &[
            "tasks",
            "new",
            "train/001-hello",
            "--instruction",
            "Write hello into hello.txt.",
            "--expect",
            &expected,
            "--solution",
            solve.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "{text}");
    // A worker that draws its progress on its standard output, as the
    // execution worker does, and then fails.
    let worker = home.0.join("worker.sh");
    std::fs::write(
        &worker,
        "#!/bin/sh\n[ \"$1\" = --version ] && { echo stand-in 1; exit 0; }\n\
         echo '  1/1 Mean: 0.000 progress'\nexit 3\n",
    )
    .unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    // seed: the stand-in worker draws nothing.
    let (code, out) = home.json_in(
        &project,
        &[
            "--harbor-worker",
            worker.to_str().unwrap(),
            "tasks",
            "validate",
            "train/001-hello",
            "--seed",
            "3",
        ],
    );
    assert_eq!(code, 1, "{out}");
    assert_eq!(out["validations"][0]["valid"], false, "{out}");
}

#[test]
fn chosen_tasks_run_without_a_recipe_and_the_run_keeps_the_one_generated() {
    let home = Home::new("run");
    let project = empty_project(&home);
    std::fs::write(
        project.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    )
    .unwrap();
    std::fs::write(home.0.join("expected.txt"), "hello\n").unwrap();
    let expected = format!("hello.txt={}", home.0.join("expected.txt").display());
    for id in ["train/001-hello", "train/002-again"] {
        let (code, text) = home.run_in(
            &project,
            &[
                "tasks",
                "new",
                id,
                "--instruction",
                "Write hello into hello.txt.",
                "--expect",
                &expected,
            ],
        );
        assert_eq!(code, 0, "{text}");
    }
    // seed: no worker runs here, so nothing draws from it.
    let run = [
        "tasks",
        "run",
        "train/001-hello",
        "--model",
        "policy=hosted:org/model",
        "--agent",
        "sven",
        "--attempts",
        "2",
        "--seed",
        "9",
    ];
    let mut planned = run.to_vec();
    planned.push("--plan");
    let (code, plan) = home.json_in(&project, &planned);
    assert_eq!(code, 0, "{plan}");
    let recipe = plan["plan"]["recipe"].as_str().unwrap();
    assert!(
        recipe.contains("train/001-hello") && !recipe.contains("002-again"),
        "{recipe}"
    );
    assert!(
        recipe.contains("attempt.collect") && recipe.contains("seed: 9"),
        "{recipe}"
    );
    assert_eq!(
        plan["plan"]["stages"].as_array().unwrap().len(),
        2,
        "{plan}"
    );
    let dir = PathBuf::from(plan["plan"]["run"].as_str().unwrap());
    assert!(!dir.exists(), "a plan runs nothing and writes nothing");
    assert!(plan.get("started").is_none(), "{plan}");

    // Carried out here, with no worker on the machine: the run starts,
    // keeps its recipe, and stops saying why.
    let mut waited = run.to_vec();
    waited.push("--wait");
    let (code, out) = home.json_in(&project, &waited);
    assert_eq!(code, 1, "{out}");
    assert_eq!(out["started"]["started"], "stopped", "{out}");
    assert!(
        out["started"]["why"]
            .as_str()
            .unwrap()
            .contains("no execution worker"),
        "{out}"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("recipe.yaml")).unwrap(),
        recipe
    );

    // Tasks of two collections, or one the project lacks, are refused.
    let (code, text) = home.run_in(
        &project,
        &["tasks", "run", "train/404", "--agent", "sven", "--plan"],
    );
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("train/404"), "{text}");
}

#[test]
fn capabilities_are_listed_shown_and_unmeasured_until_evaluated() {
    let home = Home::new("capability");
    let project = empty_project(&home);
    let (code, out) = home.json_in(&project, &["capability", "list"]);
    assert_eq!((code, out), (0, serde_json::json!([])));
    std::fs::write(
        project.join("capabilities/greeting.yaml"),
        "schema: splinter.capability/v1\ndescription: Greet as asked.\n\
         tasks: [collections/tasks.yaml]\nobjectives: [sft]\nevaluations: [collections/tasks.yaml]\n\
         acceptance: { min_pass_rate: 0.9 }\n",
    )
    .unwrap();
    std::fs::write(
        project.join("capabilities/odd.yaml"),
        "schema: splinter.capability/v1\ndescription: Odd.\nevaluations: [collections/none.yaml]\n",
    )
    .unwrap();
    let (code, listed) = home.json_in(&project, &["capability", "list"]);
    assert_eq!(code, 0, "{listed}");
    assert_eq!(listed[0]["name"], "greeting");
    assert_eq!(listed[1]["name"], "odd");
    assert!(
        listed[1]["error"].as_str().unwrap().contains("none.yaml"),
        "{listed}"
    );
    let (code, shown) = home.run_in(&project, &["capability", "show", "greeting"]);
    assert_eq!(code, 0, "{shown}");
    assert!(shown.contains("at least 0.9"), "{shown}");

    // seed: no evaluation exists to draw from it.
    let (code, status) = home.json_in(
        &project,
        &["capability", "status", "greeting", "--seed", "2"],
    );
    assert_eq!(code, 0, "{status}");
    assert_eq!(status[0]["status"], "not-measured", "{status}");
    assert_eq!(status[0]["seed"], 2);
    let (code, text) = home.run_in(&project, &["capability", "status", "odd"]);
    assert_ne!(code, 0, "{text}");
}

#[test]
fn a_candidate_is_evaluated_on_its_capability_from_a_generated_recipe() {
    let home = Home::new("evaluate");
    let project = splinter_app::demo::build(&home.0.join("demo"))
        .unwrap()
        .root;
    for (name, include) in [("held", "eval/001-held"), ("kept", "eval/002-held")] {
        std::fs::write(
            project.join(format!("collections/{name}.yaml")),
            format!("schema: splinter.collection/v1\nname: {name}\nroot: tasks/vim\ninclude: [{include}]\n"),
        )
        .unwrap();
    }
    std::fs::create_dir_all(project.join("capabilities")).unwrap();
    std::fs::write(
        project.join("capabilities/vim.yaml"),
        "schema: splinter.capability/v1\ndescription: Edit with vim.\n\
         evaluations: [collections/held.yaml]\nacceptance: { min_pass_rate: 0.9 }\n\
         retention: { collections: [collections/kept.yaml], max_drop: 0.1 }\n",
    )
    .unwrap();

    // seed: the plans' seed, stated so two plans can be compared; nothing runs.
    let planned = [
        "capability",
        "evaluate",
        "vim",
        "--candidate",
        "runs/vim#lora-r8",
        "--promote",
        "--environment",
        "environments/vim.yaml",
        "--seed",
        "4",
        "--max-turns",
        "4",
        "--max-completion-tokens",
        "4096",
        "--plan",
    ];
    let (code, plan) = home.json_in(&project, &planned);
    assert_eq!(code, 0, "{plan}");
    let stages: Vec<&str> = plan["evaluations"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["stage"].as_str())
        .collect();
    assert_eq!(stages, ["held-out", "retention"], "{plan}");
    assert_eq!(
        plan["promotion"], "release-2",
        "the run's own release stage stays: {plan}"
    );
    assert_eq!(plan["baseline"], "student", "{plan}");
    let recipe = plan["recipe"].as_str().unwrap();
    assert!(
        recipe.contains("capability: vim") && recipe.contains("turns: 4"),
        "{recipe}"
    );
    let run = std::path::PathBuf::from(plan["run"].as_str().unwrap());
    assert!(run.ends_with("runs/vim-evaluated"), "{plan}");
    assert!(!run.exists(), "a plan starts no run");
    for written in plan["plans"].as_array().unwrap() {
        let path = project.join(written["path"].as_str().unwrap());
        assert!(
            path.starts_with(project.join("evaluations/vim")),
            "{path:?}"
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            written["text"].as_str().unwrap(),
            "the plan the recipe names is in the project"
        );
    }
    let (code, again) = home.json_in(&project, &planned);
    assert_eq!(
        (code, &again["recipe"]),
        (0, &plan["recipe"]),
        "the same request plans the same"
    );

    // What is not a candidate, or a purpose nothing measures, is refused.
    let (code, text) = home.run_in(
        &project,
        &[
            "capability",
            "evaluate",
            "vim",
            "--candidate",
            "runs/vim#sft",
            "--plan",
        ],
    );
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("model.train"), "{text}");
    let (code, text) = home.run_in(
        &project,
        &[
            "capability",
            "evaluate",
            "vim",
            "--candidate",
            "runs/vim#lora-r8",
            "--promote",
            "--requires",
            "transfer",
            "--plan",
        ],
    );
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("transfer"), "{text}");
}

#[test]
fn tasks_are_imported_as_proposals_then_admitted_or_rejected_and_variants_planned() {
    let home = Home::new("import");
    let project = empty_project(&home);
    let source = home.0.join("harbor");
    for name in ["sort", "count"] {
        let dir = source.join(name);
        std::fs::create_dir_all(dir.join("tests")).unwrap();
        std::fs::write(
            dir.join("task.toml"),
            format!("[task]\nname = \"{name}\"\n"),
        )
        .unwrap();
        std::fs::write(dir.join("instruction.md"), format!("Do {name}.\n")).unwrap();
        std::fs::write(
            dir.join("tests/test.sh"),
            "echo 1 > /logs/verifier/reward.txt\n",
        )
        .unwrap();
    }
    let (code, proposed) = home.json_in(&project, &["tasks", "import", source.to_str().unwrap()]);
    assert_eq!(code, 0, "{proposed}");
    let proposed = proposed["proposed"].as_array().unwrap().clone();
    assert_eq!(proposed.len(), 2);
    let digest = |id: &str| {
        proposed.iter().find(|p| p["id"] == id).unwrap()["proposal"]
            .as_str()
            .unwrap()
            .split_once(':')
            .unwrap()
            .1[..12]
            .to_owned()
    };
    let (code, listed) = home.run_in(&project, &["tasks", "proposals"]);
    assert_eq!(code, 0, "{listed}");
    assert!(
        listed.contains("proposed") && listed.contains("records/proposals/"),
        "{listed}"
    );

    let (code, admitted) = home.json_in(
        &project,
        &["tasks", "admit", &digest("sort"), "--as", "train/001-sort"],
    );
    assert_eq!(code, 0, "{admitted}");
    assert_eq!(admitted["snapshot"]["tasks"], 1);
    assert!(project.join("tasks/train/001-sort/task.toml").is_file());
    let (code, text) = home.run_in(
        &project,
        &["tasks", "reject", &digest("count"), "--reason", "too easy"],
    );
    assert_eq!(code, 0, "{text}");
    let (code, text) = home.run_in(
        &project,
        &["tasks", "reject", &digest("sort"), "--reason", "late"],
    );
    assert_ne!(code, 0, "an admission stands: {text}");
    let (_, waiting) = home.json_in(&project, &["tasks", "proposals"]);
    assert!(
        waiting["proposals"].as_array().unwrap().is_empty(),
        "{waiting}"
    );
    let (_, all) = home.json_in(&project, &["tasks", "proposals", "--all"]);
    assert_eq!(all["proposals"].as_array().unwrap().len(), 2);

    // Variants of a task written as one file: planned from a generated
    // recipe whose variants stage is proposed once it ends.
    std::fs::write(
        project.join("connections.yaml"),
        "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
    )
    .unwrap();
    std::fs::write(home.0.join("expected.txt"), "hello\n").unwrap();
    let expected = format!("hello.txt={}", home.0.join("expected.txt").display());
    let (code, text) = home.run_in(
        &project,
        &[
            "tasks",
            "new",
            "train/002-hello",
            "--instruction",
            "Write hello into hello.txt.",
            "--expect",
            &expected,
            "--family",
            "greetings",
        ],
    );
    assert_eq!(code, 0, "{text}");
    let (code, plan) = home.json_in(
        &project,
        &[
            "tasks",
            "vary",
            "train/002-hello",
            "--author",
            "hosted:org/author",
            "--plan",
        ],
    );
    assert_eq!(code, 0, "{plan}");
    let plan = &plan["plan"];
    assert_eq!(plan["stage"], "variants");
    let recipe = plan["recipe"].as_str().unwrap();
    assert!(
        recipe.contains("tasks/train/002-hello.yaml") && recipe.contains("family: greetings"),
        "{recipe}"
    );
    assert!(
        !PathBuf::from(plan["run"].as_str().unwrap()).exists(),
        "nothing ran"
    );
}
