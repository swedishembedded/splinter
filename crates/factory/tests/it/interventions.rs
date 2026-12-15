// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the loop from a failed agent attempt to a
// verified corrected one, for its clients. If your team needs expertise in
// turning agent failures into training data you can procure our services by
// sending an email to info@swedishembedded.com.

//! A briefed correction: the tasks the student left unsolved
//! (`attempts.failures`), a teacher's brief for each (an `agent` stage), and
//! the student again on those tasks with its brief beside the instruction
//! (`hint: brief`). What it then solves is learned under the task's own
//! instruction; a trial that repeats its brief is excluded, as a hinted
//! trial that quotes its solution is. Knowledge-backed correction and
//! decomposition are this, with the teacher asked for passages or a plan.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_core::factory::items::{ItemIndex, ITEMS_FILE};
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::resolve::{resolve, Resolved};
use splinter_factory::run::{Factory, RunError, Services};
use splinter_factory::view::dataset_of;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

/// A teacher that briefs each task by what its request is about; the brief
/// for the second task says a line the fixture trial's own reply says.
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
        let text = serde_json::to_string(&request.messages).unwrap_or_default();
        let brief = if text.contains("train/002-second") {
            "Use the A command, which\nenters Insert mode at the end of the current line"
        } else {
            "Remember to save the file with :wq before you finish the job"
        };
        let reply = serde_json::json!({ "brief": brief }).to_string();
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Teachers;

impl Models for Teachers {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(Arc::new(Teacher), "scripted/teacher-1"))
    }
}

// seed: a recipe must state every seed; the fake backend's outcomes are scripted, so none draws.
const RECIPE: &str = "schema: splinter.recipe/v2
name: briefed
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  student: \"brain:Qwen/Qwen3-4B\"
  teacher: \"hosted:deepseek/deepseek-v4.1-flash\"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 2, seed: 11 }
  - id: failures
    uses: attempts.failures
    inputs: { tasks: $stages.tasks.tasks, attempts: [$stages.local.attempts] }
  - id: briefs
    uses: agent
    foreach: $stages.failures.failures
    inputs: { input: $item }
    with: { instruction: prompts/brief.md, output_schema: schemas/brief.json, model: teacher }
  - id: corrected
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts],
              briefs: $stages.briefs.output }
    with: { agent: sven, model: student, hint: brief, environment: environments/vim.yaml,
            attempts: 2, seed: 12 }
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts, $stages.corrected.attempts] }
    with: { target: student, seed: 13 }
";

fn repo() -> Repo {
    let repo = Repo::new();
    repo.write(
        "prompts/brief.md",
        "Brief the student on the task it failed.",
    );
    repo.write(
        "schemas/brief.json",
        r#"{"type": "object", "properties": {"brief": {"type": "string"}},
            "required": ["brief"], "additionalProperties": false}"#,
    );
    repo
}

fn run(resolved: &Resolved, dir: &Path, backend: &FakeBackend) -> Result<(), RunError> {
    let trainer = FakeTrainer::default();
    let services = Services {
        withdrawals: None,
        backend,
        trainer: Some(&trainer),
        models: Some(&Teachers),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(resolved, dir, services, "test")?;
    let ran = factory.run().map(|_| ());
    drop(factory);
    ran
}

#[test]
fn a_briefed_correction_learns_the_task_without_its_brief_and_never_a_trial_that_repeats_it() {
    let repo = repo();
    let original =
        std::fs::read_to_string(repo.root.join("tasks/vim/train/001-first/instruction.md"))
            .unwrap();
    let backend = FakeBackend {
        echo_instruction: true,
        instructions: Mutex::new(Vec::new()),
        ..FakeBackend::with(Outcome::Fail)
    };
    for task in ["train/001-first", "train/002-second"] {
        backend.script(
            task,
            &[Outcome::Fail, Outcome::Fail, Outcome::Pass, Outcome::Pass],
        );
    }
    let dir = tempfile::tempdir().unwrap();
    run(
        &resolve(&repo.root, RECIPE, connections()).unwrap(),
        dir.path(),
        &backend,
    )
    .unwrap();

    // Every task the student left unsolved, with its instruction and attempt.
    let failures: ItemIndex = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("failures").join(ITEMS_FILE)).unwrap(),
    )
    .unwrap();
    let ids: Vec<&str> = failures.items.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids, ["train--001-first", "train--002-second"]);
    let attempt =
        std::fs::read_to_string(dir.path().join("failures/train--001-first/attempt.md")).unwrap();
    assert!(attempt.starts_with("# The failed attempt"), "{attempt}");
    assert!(
        attempt.contains("## step 1 (user)"),
        "steps are named by id: {attempt}"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("failures/train--001-first/instruction.md"))
            .unwrap(),
        original
    );

    // The corrected attempts were shown their briefs beside the instruction.
    let instructions = backend.instructions.lock().unwrap().clone();
    let briefed: Vec<&String> = instructions
        .iter()
        .filter(|i| i.contains("<briefing>"))
        .collect();
    assert_eq!(briefed.len(), 4, "{instructions:?}");
    assert!(briefed
        .iter()
        .any(|i| i.starts_with(&original) && i.contains("save the file with :wq")));

    // Learned under the task's own instruction; the trials that repeat their
    // brief are not learned.
    let dataset = dataset_of(&dir.path().join("sft")).unwrap();
    assert_eq!(
        dataset.exclusions.get("hint_repeated"),
        Some(&2),
        "{:?}",
        dataset.exclusions
    );
    let train = std::fs::read_to_string(dir.path().join("sft/train.jsonl")).unwrap();
    assert_eq!(train.lines().count(), 2, "both successes of the first task");
    assert!(
        !train.contains("save the file with :wq"),
        "no brief in a record"
    );
}

#[test]
fn briefs_are_shown_only_by_a_pass_that_says_so() {
    let repo = repo();
    let refused = |recipe: String| {
        resolve(&repo.root, &recipe, connections())
            .unwrap_err()
            .0
            .join("\n")
    };
    let unbound = refused(RECIPE.replace(",\n              briefs: $stages.briefs.output }", " }"));
    assert!(unbound.contains("bind `briefs`"), "{unbound}");
    let unshown = refused(RECIPE.replace("hint: brief, ", ""));
    assert!(
        unshown.contains("only a pass with hint: brief"),
        "{unshown}"
    );
}

#[test]
fn a_hint_is_trusted_only_where_its_solution_passes_the_tasks_verifier() {
    let repo = repo();
    repo.write(
        "tasks/vim/train/001-first/solution/solve.sh",
        "#!/bin/sh\nprintf 'Hello world' > main.txt\n",
    );
    // seed: a recipe must state every seed; the fake backend's outcomes are scripted, so none draws.
    let recipe = "schema: splinter.recipe/v2
name: regraded
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  student: \"brain:Qwen/Qwen3-4B\"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 2, seed: 11 }
  - id: oracle
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts] }
    with: { agent: oracle, environment: environments/vim.yaml, seed: 12 }
  - id: hinted
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts],
              solved_by: [$stages.oracle.attempts] }
    with: { agent: sven, model: student, hint: solution, environment: environments/vim.yaml,
            attempts: 2, seed: 13 }
";
    let backend = FakeBackend::with(Outcome::Fail);
    // The student fails both; the reference solution of the second fails its
    // own verifier, so only the first is worth a hint.
    backend.script(
        "train/001-first",
        &[
            Outcome::Fail,
            Outcome::Fail,
            Outcome::Pass,
            Outcome::Pass,
            Outcome::Pass,
        ],
    );
    backend.script(
        "train/002-second",
        &[Outcome::Fail, Outcome::Fail, Outcome::Fail],
    );
    let dir = tempfile::tempdir().unwrap();
    run(
        &resolve(&repo.root, recipe, connections()).unwrap(),
        dir.path(),
        &backend,
    )
    .unwrap();
    let hinted: Vec<String> = backend
        .executed()
        .iter()
        .filter(|s| s.slot.pass == "hinted")
        .map(|s| s.task.id.clone())
        .collect();
    assert_eq!(hinted, ["train/001-first", "train/001-first"]);
}

/// A teacher that locates where each failed attempt went wrong: after its
/// first step, with a word of guidance; it counts what it was asked.
struct Locator(Arc<AtomicUsize>);

#[async_trait::async_trait]
impl ModelProvider for Locator {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "locator-1"
    }
    async fn complete(&self, _: CompletionRequest) -> anyhow::Result<ResponseStream> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let reply = serde_json::json!({
            "keep_through": 1,
            "guidance": "Check the file before you finish the job"
        })
        .to_string();
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// The locating teacher; `.0` counts the failures it was asked to locate.
#[derive(Default)]
struct Locators(Arc<AtomicUsize>);

impl Models for Locators {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(
            Arc::new(Locator(self.0.clone())),
            "scripted/locator-1",
        ))
    }
}

// seed: a recipe must state every seed; the fake backend's outcomes are scripted, so none draws.
const FORKED: &str = "schema: splinter.recipe/v2
name: forked
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  student: \"brain:Qwen/Qwen3-4B\"
  teacher: \"hosted:deepseek/deepseek-v4.1-flash\"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 1, seed: 11,
            tasks: [train/001-first] }
  - id: failures
    uses: attempts.failures
    inputs: { tasks: $stages.tasks.tasks, attempts: [$stages.local.attempts] }
  - id: located
    uses: agent
    foreach: $stages.failures.failures
    inputs: { input: $item }
    with: { instruction: prompts/locate.md, output_schema: schemas/fork.json, model: teacher }
  - id: fork
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, continue_from: $stages.local.attempts,
              briefs: $stages.located.output }
    with: { agent: sven, model: teacher, environment: environments/vim.yaml, attempts: 1, seed: 12 }
";

#[test]
fn a_fork_correction_continues_each_failed_attempt_from_its_located_step() {
    let repo = repo();
    repo.write(
        "prompts/locate.md",
        "Name the last step before the attempt went wrong.",
    );
    repo.write(
        "schemas/fork.json",
        r#"{"type": "object", "properties": {"keep_through": {"type": "integer"},
            "guidance": {"type": "string"}}, "required": ["keep_through"]}"#,
    );
    let backend = FakeBackend::with(Outcome::Fail);
    for task in ["train/001-first", "train/002-second"] {
        backend.script(task, &[Outcome::Fail, Outcome::Pass]);
    }
    let dir = tempfile::tempdir().unwrap();
    let trainer = FakeTrainer::default();
    let locators = Locators::default();
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: Some(&locators),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let resolved = resolve(&repo.root, FORKED, connections()).unwrap();
    Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();
    let forked: Vec<_> = backend
        .executed()
        .into_iter()
        .filter(|s| s.slot.pass == "fork")
        .collect();
    assert_eq!(
        forked.len(),
        1,
        "only the task the student attempted and failed"
    );
    for spec in &forked {
        let continuation = spec.agent.continuation.as_ref().expect("a continuation");
        assert_eq!(
            continuation.trace.path,
            format!("forks/{}.json", spec.task.id.replace('/', "--"))
        );
        assert_eq!(
            continuation.prompt,
            "Check the file before you finish the job"
        );
    }
    assert!(backend
        .executed()
        .iter()
        .filter(|s| s.slot.pass == "local")
        .all(|s| s.agent.continuation.is_none()));
}

/// The fork correction above, derived from a finished run's chosen trial
/// instead of written into its recipe.
// seed: a recipe must state every seed; the fake backend's outcomes are scripted, so none draws.
const PLAIN: &str = "schema: splinter.recipe/v2
name: plain
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  student: \"brain:Qwen/Qwen3-4B\"
  teacher: \"hosted:deepseek/deepseek-v4.1-flash\"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 1, seed: 11 }
";

#[test]
fn a_chosen_failed_trial_is_continued_in_a_fork_of_its_run_by_the_fork_correction_stages() {
    use splinter_factory::derive::{corrections, CorrectionRequest, Counterfactual};
    let repo = repo();
    repo.write(
        "prompts/locate.md",
        "Name the last step before it went wrong.",
    );
    repo.write(
        "schemas/fork.json",
        r#"{"type": "object", "properties": {"keep_through": {"type": "integer"},
            "guidance": {"type": "string"}}, "required": ["keep_through"]}"#,
    );
    let backend = FakeBackend::with(Outcome::Fail);
    for task in ["train/001-first", "train/002-second"] {
        backend.script(task, &[Outcome::Fail, Outcome::Pass]);
    }
    let trainer = FakeTrainer::default();
    let locators = Locators::default();
    let services = || Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: Some(&locators),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let source = tempfile::tempdir().unwrap();
    let resolved = resolve(&repo.root, PLAIN, connections()).unwrap();
    Factory::open(&resolved, source.path(), services(), "test")
        .unwrap()
        .run()
        .unwrap();
    let before = splinter_factory::tree::tree_digest(source.path()).unwrap();

    // seed: the continuation's seed; the fake backend's outcomes are scripted.
    let request = CorrectionRequest {
        stage: "local".into(),
        slots: vec!["local/train/001-first/0".into()],
        teacher: "teacher".into(),
        instruction: "prompts/locate.md".into(),
        output_schema: "schemas/fork.json".into(),
        model: Some("teacher".into()),
        seed: 12,
        counterfactual: None,
    };
    let resolve_text =
        |root: &Path, text: &str, _: &splinter_factory::external_input::BoundInputs| {
            resolve(root, text, connections()).map_err(|e| e.0.join("; "))
        };
    let out = tempfile::tempdir().unwrap();
    let derived = out.path().join("corrected");
    let made = corrections(
        source.path(),
        &derived,
        &request,
        resolve_text,
        |resolved, dir| {
            Factory::open(resolved, dir, services(), "test")
                .and_then(|mut f| f.run())
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
    )
    .unwrap();
    assert_eq!(made.run, derived);
    assert_eq!(made.trials.len(), 1);
    assert_eq!(made.trials[0].slot, "local/train/001-first/0");
    assert_eq!(made.stage, "local-corrected");
    // Both tasks failed; the teacher locates the fork point of the chosen
    // trial's task alone.
    let failures: ItemIndex = serde_json::from_str(
        &std::fs::read_to_string(derived.join("local-corrected-failures").join(ITEMS_FILE))
            .unwrap(),
    )
    .unwrap();
    let located: Vec<&str> = failures.items.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(located, ["train--001-first"]);
    assert_eq!(locators.0.load(Ordering::SeqCst), 1);
    // The chosen trial alone is continued, from its located step.
    let forked: Vec<_> = backend
        .executed()
        .into_iter()
        .filter(|s| s.slot.pass == made.stage)
        .collect();
    assert_eq!(forked.len(), 1, "{forked:?}");
    assert_eq!(forked[0].task.id, "train/001-first");
    let continuation = forked[0]
        .agent
        .continuation
        .as_ref()
        .expect("a continuation");
    assert_eq!(
        continuation.prompt,
        "Check the file before you finish the job"
    );
    // Its provenance is kept with the derived run; the source is untouched.
    let derivation: serde_json::Value = serde_json::from_slice(
        &std::fs::read(derived.join(splinter_factory::derive::DERIVATION_FILE)).unwrap(),
    )
    .unwrap();
    assert_eq!(derivation["kind"], "corrections");
    assert_eq!(derivation["trials"][0]["slot"], "local/train/001-first/0");
    assert_eq!(
        splinter_factory::tree::tree_digest(source.path()).unwrap(),
        before
    );

    // Refused before anything is forked: a slot that is not a failed trial,
    // and a counterfactual with nothing that solved the later steps alone.
    for wrong in [
        CorrectionRequest {
            slots: vec!["local/train/009-none/0".into()],
            ..request.clone()
        },
        CorrectionRequest {
            counterfactual: Some(Counterfactual {
                target: "student".into(),
                solved_alone: Vec::new(),
                // seed: the dataset's seed; the request is refused before anything draws.
                seed: 13,
            }),
            ..request.clone()
        },
    ] {
        let dir = out.path().join("refused");
        assert!(corrections(source.path(), &dir, &wrong, resolve_text, |_, _| Ok(())).is_err());
        assert!(!dir.exists());
    }
}

#[test]
fn a_fork_correction_is_refused_where_it_cannot_continue() {
    let repo = repo();
    repo.write("prompts/locate.md", "Locate.");
    repo.write("schemas/fork.json", r#"{"type": "object"}"#);
    let refused = |recipe: String| {
        resolve(&repo.root, &recipe, connections())
            .unwrap_err()
            .0
            .join("\n")
    };
    let hinted = refused(FORKED.replace(
        "model: teacher, environment",
        "model: teacher, hint: solution, environment",
    ));
    assert!(hinted.contains("takes no hint"), "{hinted}");
    let pointless = refused(FORKED.replace(
        "continue_from: $stages.local.attempts,\n              briefs: $stages.located.output }",
        "continue_from: $stages.local.attempts }",
    ));
    assert!(pointless.contains("fork points"), "{pointless}");
}

/// A task one attempt solved and another failed is a failure only when the stage asks for it: the policy
/// that solves a task one time in two is continued from its other failure as well.
#[test]
fn a_task_solved_by_another_attempt_is_a_failure_when_the_stage_includes_solved() {
    let forks = |include_solved: bool| {
        let repo = repo();
        repo.write(
            "prompts/locate.md",
            "Name the last step before the attempt went wrong.",
        );
        repo.write(
            "schemas/fork.json",
            r#"{"type": "object", "properties": {"keep_through": {"type": "integer"},
                "guidance": {"type": "string"}}, "required": ["keep_through"]}"#,
        );
        let recipe = FORKED.replace("attempts: 1, seed: 11", "attempts: 2, seed: 11").replace(
            "    uses: attempts.failures\n",
            &format!("    uses: attempts.failures\n    with: {{ include_solved: {include_solved} }}\n"),
        );
        let backend = FakeBackend::with(Outcome::Fail);
        backend.script("train/001-first", &[Outcome::Fail, Outcome::Pass]);
        let dir = tempfile::tempdir().unwrap();
        let trainer = FakeTrainer::default();
        let locators = Locators::default();
        let services = Services {
            withdrawals: None,
            backend: &backend,
            trainer: Some(&trainer),
            models: Some(&locators),
            variables: None,
            online: None,
            build: splinter_core::build::BuildInfo::this_executable(),
        };
        let resolved = resolve(&repo.root, &recipe, connections()).unwrap();
        Factory::open(&resolved, dir.path(), services, "test")
            .unwrap()
            .run()
            .unwrap();
        backend
            .executed()
            .into_iter()
            .filter(|s| s.slot.pass == "fork")
            .count()
    };
    assert_eq!(forks(false), 0, "the task was solved once");
    assert_eq!(forks(true), 1, "its failed attempt is continued");
}

#[test]
fn a_counterfactual_of_continued_attempts_needs_them_shown_to_solve_the_task_alone() {
    let repo = repo();
    repo.write("prompts/locate.md", "Locate.");
    repo.write("schemas/fork.json", r#"{"type": "object"}"#);
    // seed: a recipe must state every seed; nothing here runs.
    let project = |inputs: &str, with: &str| {
        format!(
            "{FORKED}  - id: replayed\n    uses: attempt.collect\n    inputs: {{ tasks: $stages.tasks.tasks }}\n    \
             with: {{ agent: oracle, environment: environments/vim.yaml, attempts: 1, seed: 13 }}\n  \
             - id: sft\n    uses: dataset.project\n    inputs: {{ {inputs} }}\n    with: {{ target: student, seed: 14{with} }}\n"
        )
    };
    let refused = |recipe: String| {
        resolve(&repo.root, &recipe, connections())
            .unwrap_err()
            .to_string()
    };
    // Without the failed attempt in context, nothing but a run of the later steps says they stand alone.
    let unchecked = refused(project(
        "attempts: [$stages.fork.attempts]",
        ", continued: counterfactual",
    ));
    assert!(unchecked.contains("needs `solved_alone`"), "{unchecked}");
    // An attempt that continues no other has no later steps to tell from earlier ones.
    let not_continued = refused(project(
        "attempts: [$stages.local.attempts], solved_alone: [$stages.replayed.attempts]",
        ", continued: counterfactual",
    ));
    assert!(
        not_continued.contains("none of its attempts continues another"),
        "{not_continued}"
    );
    let unread = refused(project(
        "attempts: [$stages.fork.attempts], solved_alone: [$stages.replayed.attempts]",
        "",
    ));
    assert!(unread.contains("solved_alone is read only"), "{unread}");
    resolve(
        &repo.root,
        &project(
            "attempts: [$stages.fork.attempts], solved_alone: [$stages.replayed.attempts]",
            ", continued: counterfactual",
        ),
        connections(),
    )
    .unwrap();
}
