// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories whose recipes plan the
// same way release after release, for its clients. If your team needs
// expertise in reproducible machine-learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What every committed recipe plans into, and every built-in operation's
//! contract, pinned: the stages of each template's recipes and of the
//! reference recipe (operation, revision, inputs, parameters, fan-out and
//! the work `splinter plan` shows), each operation's descriptor, and what
//! the built-in operations' checks refuse. A change to any of them is a
//! change of what a recipe means and shows here as one.

use std::path::Path;

use serde_json::{json, Value};
use splinter_factory::resolve::resolve;
use splinter_factory::templates::{init, TEMPLATES};

use crate::repo::{connections, Repo, RECIPE};

const GOLDEN: &str = include_str!("fixtures/plans.golden.json");

/// The plan of the recipe `text` of `repository`, with the repository's own
/// commit (which `init` makes anew each time) written as `REVISION`.
fn planned(repository: &Path, text: &str) -> Value {
    let resolved = resolve(repository, text, connections())
        .unwrap_or_else(|e| panic!("{}: the recipe resolves: {e:?}", repository.display()));
    let plan = serde_json::to_string(&resolved.plan).unwrap();
    let head = std::process::Command::new("git")
        .arg("-C")
        .arg(repository)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
    let plan = match head {
        Some(commit) if !commit.is_empty() => plan.replace(&commit, "REVISION"),
        _ => plan,
    };
    serde_json::from_str(&plan).unwrap()
}

/// Every committed recipe's plan and every operation's contract.
fn observed() -> Value {
    let mut plans = serde_json::Map::new();
    for template in TEMPLATES {
        let dir = tempfile::tempdir().unwrap();
        init(template.name, dir.path()).unwrap();
        let mut recipes: Vec<_> = std::fs::read_dir(dir.path().join("recipes"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        recipes.sort();
        for recipe in recipes {
            let text = std::fs::read_to_string(&recipe).unwrap();
            let name = format!(
                "{}/{}",
                template.name,
                recipe.file_name().unwrap().to_string_lossy()
            );
            plans.insert(name, planned(dir.path(), &text));
        }
    }
    let repo = Repo::new();
    plans.insert("reference".into(), planned(&repo.root, RECIPE));
    let registry = splinter_factory::builtins::registry();
    let operations: serde_json::Map<String, Value> = registry
        .names()
        .into_iter()
        .map(|name| {
            let spec = registry.get(name).unwrap();
            let descriptor = serde_json::to_value(spec.descriptor()).unwrap();
            let traits = json!({
                "may_halt": spec.may_halt(),
                "sends_document_text": spec.sends_document_text(),
                "computes": spec.executor().map(|e| e.implementation()),
            });
            (
                name.to_owned(),
                json!({ "descriptor": descriptor, "traits": traits }),
            )
        })
        .collect();
    let refusals: serde_json::Map<String, Value> = REFUSED
        .iter()
        .map(|(name, text)| {
            let problems = match resolve(&repo.root, text, connections()) {
                Ok(_) => panic!("{name} resolves"),
                Err(e) => e.0,
            };
            let root = repo.root.display().to_string();
            let problems: Vec<String> = problems
                .into_iter()
                .map(|p| p.replace(&root, "REPO"))
                .collect();
            ((*name).to_owned(), json!(problems))
        })
        .collect();
    json!({ "plans": plans, "operations": operations, "refusals": refusals })
}

/// Recipes each built-in operation's checks refuse, resolved in the
/// reference repository: files it does not hold, and parameters that
/// contradict each other or what the files say.
// seed: these recipes are only resolved; no seed reaches a random choice.
const REFUSED: &[(&str, &str)] = &[
    (
        "missing-files",
        r#"
schema: splinter.recipe/v2
name: missing
inputs:
  course: { kind: files, path: collections/vim.yaml }
  job: { kind: files, path: jobs/earlier }
  records: { kind: files, path: records }
  docs: { kind: files, path: docs }
  sessions: { kind: files, path: sessions }
models:
  student: "brain:Qwen/Qwen3-4B"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - { id: local, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, with: { agent: sven, model: student, environment: environments/none.yaml, files: [presets/none.yaml], system_prompt: prompts/none.md, harness: harness/none.yaml, attempts: 1, seed: 1 } }
  - { id: imported, uses: attempt.import, inputs: { tasks: $stages.tasks.tasks, jobs: [$inputs.job] } }
  - { id: text, uses: dataset.text, inputs: { documents: $inputs.docs }, with: { target: student, seed: 3 } }
  - { id: sessions, uses: dataset.sessions, inputs: { sessions: $inputs.sessions }, with: { target: student, side: train, seed: 1 } }
  - { id: base, uses: dataset.import, inputs: { records: $inputs.records }, with: { target: student } }
  - { id: sft, uses: dataset.project, inputs: { attempts: [$stages.local.attempts] }, with: { target: student, seed: 3 } }
  - { id: lora, uses: model.train, inputs: { dataset: $stages.sft.dataset }, with: { base: student, method: lora, params: { rank: 8 }, seed: 4 } }
  - { id: eval, uses: evaluation, inputs: { candidate: $stages.lora.model }, with: { plan: eval/none.yaml, agent: sven, baseline: student } }
  - { id: kept, uses: promotion, inputs: { evaluations: [$stages.eval.evaluation] }, with: { promote: true } }
  - { id: mutated, uses: task.mutate, with: { repository: project, revision: main, max_tasks: 4, eval_percent: 50, seed: 3 } }
  - { id: searched, uses: harness.search, inputs: { tasks: $stages.tasks.tasks }, with: { agent: sven, model: student, environment: environments/none.yaml, harness: harness/none.yaml, space: harness/space.yaml, candidates: 2, attempts: 8, seed: 9 } }
  - { id: online, uses: train.online, inputs: { tasks: $stages.tasks.tasks }, with: { base: student, groups: 3, group_size: 4, max_concurrent_attempts: 4, max_staleness: 100, rollout_tokens: 4, step_tokens: 4, queue_tokens: 64, checkpoint_every: 1, temperature: 0.9, seed: 5, agent: { agent: sven, environment: environments/none.yaml } } }
"#,
    ),
    (
        "contradictions",
        r#"
schema: splinter.recipe/v2
name: contradictions
inputs:
  course: { kind: files, path: collections/vim.yaml }
  docs: { kind: files, path: collections }
  sessions: { kind: files, path: collections }
models:
  student: "brain:Qwen/Qwen3-4B"
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train, holdout: { percent: 0, seed: 1, side: kept } } }
  - { id: none, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: nowhere } }
  - { id: zero, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, with: { agent: " ", model: student, environment: environments/vim.yaml, attempts: 0, concurrency: 0, tasks: [no-such-task], environment_variables: { API_TOKEN: literal }, seed: 1 } }
  - { id: guided, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.zero.attempts] }, with: { agent: sven, model: student, environment: environments/vim.yaml, hint: solution, interactive: true, tasks: [a], seed: 2 } }
  - { id: briefed, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, with: { agent: sven, model: student, environment: environments/vim.yaml, hint: brief, seed: 3 } }
  - { id: text, uses: dataset.text, inputs: { documents: $inputs.docs }, with: { target: student, seed: 3, validation: { percent: 100 } } }
  - { id: sessions, uses: dataset.sessions, inputs: { sessions: $inputs.sessions }, with: { target: student, side: train, validation: train, development_percent: 80, exam_percent: 40, seed: 1 } }
  - { id: sft, uses: dataset.project, inputs: { attempts: [$stages.zero.attempts] }, with: { target: student, seed: 3 } }
  - { id: lora, uses: model.train, inputs: { dataset: $stages.sft.dataset }, with: { base: student, method: lora, params: { rank: 8 }, seed: 4 } }
  - { id: kept, uses: promotion, inputs: { evaluations: [] }, with: { promote: true } }
"#,
    ),
    (
        "answers-and-judges",
        r#"
schema: splinter.recipe/v2
name: answers
inputs:
  task: { kind: files, path: collections }
  calibration: { kind: files, path: collections }
models:
  student: "brain:Qwen/Qwen3-4B"
  same: "brain:Qwen/Qwen3-4B"
  teacher: "hosted:deepseek/deepseek-v4.1-flash"
stages:
  - { id: unjudged, uses: answer.collect, inputs: { task: $inputs.task }, with: { model: student, judge: teacher } }
  - { id: uncalibrated, uses: answer.collect, inputs: { task: $inputs.task, calibration: $inputs.calibration }, with: { model: student } }
  - { id: own, uses: answer.collect, inputs: { task: $inputs.task, calibration: $inputs.calibration }, with: { model: student, judge: same } }
  - { id: completing, uses: answer.collect, inputs: { task: $inputs.task, completes: $inputs.task }, with: { model: student } }
  - { id: measured, uses: judge.calibrate, inputs: { answers: [$stages.unjudged.answers] }, with: { judge: same, seed: 1 } }
"#,
    ),
];

/// Every committed recipe plans, and every operation is described, as the
/// golden file holds.
#[test]
fn every_committed_recipe_plans_and_every_operation_is_described_as_pinned() {
    let observed = observed();
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    if observed != golden {
        let actual = std::env::temp_dir().join("plans.golden.actual.json");
        std::fs::write(
            &actual,
            serde_json::to_string_pretty(&observed).unwrap() + "\n",
        )
        .unwrap();
        panic!(
            "the plans or contracts changed; what they are now is in {}",
            actual.display()
        );
    }
}
