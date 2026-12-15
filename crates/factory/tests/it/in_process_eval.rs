// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations that cost the seconds a
// reply takes instead of a sandbox per attempt, for its clients. If your
// team needs expertise in fast, trustworthy evaluation of language models,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! An evaluation whose plan says `executor: in-process` runs its arms'
//! attempts as rollouts of the factory's own process, against the served
//! models, instead of one sandbox and one agent process each on the
//! execution worker. The arms, their pairing, the decision and the products
//! are the worker path's; what is refused is what the host cannot answer in
//! one reply.

use std::path::Path;

use splinter_core::factory::product::Decision;
use splinter_factory::eval_plan::EvalPlan;
use splinter_factory::resolve::resolve;
use splinter_factory::run::eval::result_of;
use splinter_factory::run::{Factory, RunError, Services};

use crate::factory_run::resolved;
use crate::fake_rollouts::FakeRollouts;
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo, RECIPE};

/// The baseline's served id: the model its role binds.
const BASELINE: &str = "Qwen/Qwen3-4B";

/// A task of the held-out split that starts from a workspace; `answer_file`
/// names the file its one reply is written to.
fn held_out(repo: &Repo, task: &str, answer_file: Option<&str>) {
    repo.write(&format!("tasks/vim/eval/{task}/workspace/notes.txt"), "x\n");
    repo.write(
        &format!("tasks/vim/eval/{task}/instruction.md"),
        &format!("Do {task}.\n"),
    );
    repo.write(&format!("tasks/vim/eval/{task}/tests/test.sh"), "exit 0\n");
    let agent = answer_file.map_or(String::new(), |f| {
        format!("[agent]\nanswer_file = \"{f}\"\n")
    });
    repo.write(
        &format!("tasks/vim/eval/{task}/task.toml"),
        &format!("[task]\nname = \"org/{task}\"\n[metadata]\nbench_family = \"course\"\n{agent}"),
    );
}

/// The reference recipe with its evaluation plan run in process, over two
/// held-out tasks each answered in one reply.
fn repo() -> Repo {
    let repo = Repo::new();
    held_out(&repo, "001-held", Some("answer.txt"));
    held_out(&repo, "002-other", Some("answer.txt"));
    // seed: the plan must state its seed; the scripted rollouts draw nothing from it.
    repo.write(
        "eval/dev.yaml",
        "schema: splinter.evalplan/v1\ncollection: collections/vim.yaml\nsplit: eval\n\
         executor: in-process\nattempts: 4\nseed: 5\ndecision: { alpha: 0.05 }\n",
    );
    repo
}

/// The candidate passes every task, the baseline none.
fn candidate_wins() -> FakeRollouts {
    FakeRollouts::graded(|policy, _| Some(f64::from(u8::from(policy.contains("candidate")))))
}

fn run_with(
    resolved: &splinter_factory::resolve::Resolved,
    dir: &Path,
    backend: &FakeBackend,
    rollouts: Option<&FakeRollouts>,
) -> Result<Vec<(String, bool)>, RunError> {
    let trainer = FakeTrainer::default();
    let services = Services {
        withdrawals: None,
        backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: rollouts.map(|r| r as &dyn splinter_factory::online::seams::OnlineRollouts),
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(resolved, dir, services, "test")?;
    Ok(factory
        .run()?
        .stages
        .into_iter()
        .map(|s| (s.key, s.computed))
        .collect())
}

fn backend() -> FakeBackend {
    FakeBackend::with(Outcome::Pass)
}

#[test]
fn the_arms_run_in_process_pair_slot_by_slot_and_decide_by_the_plans_rule() {
    let repo = repo();
    let resolved = resolved(&repo, RECIPE);
    let backend = backend();
    let rollouts = candidate_wins();
    let dir = tempfile::tempdir().unwrap();

    run_with(&resolved, dir.path(), &backend, Some(&rollouts)).unwrap();

    // Not one evaluation attempt went to the execution worker.
    let on_worker: Vec<String> = backend
        .executed()
        .iter()
        .map(|s| s.slot.pass.clone())
        .filter(|p| p.contains("baseline") || p.contains("candidate"))
        .collect();
    assert!(on_worker.is_empty(), "{on_worker:?}");

    let result = result_of(&dir.path().join("eval-lora-r8")).unwrap();
    let (baseline, candidate) = (result.baseline.unwrap(), result.candidate.unwrap());
    // Two tasks, four attempts each, in both arms.
    assert_eq!((baseline.trials, candidate.trials), (8, 8));
    assert_eq!((baseline.passed, candidate.passed), (0, 8));
    assert_eq!(result.decision, Decision::Improved);
    assert_eq!(result.statistics["pairs"], 8);
    assert_eq!(result.statistics["wins"], 8);

    // Every slot of the candidate has its baseline's: nothing is left unpaired.
    assert_eq!(result.statistics["unpaired_slots"], 0);

    // Each arm asked its own model, greedily, as many times as it has slots.
    assert_eq!(rollouts.of(BASELINE).len(), 8);
    let rolled = rollouts.rolled.lock().unwrap();
    assert!(rolled.iter().all(|r| r.temperature == 0.0), "{rolled:?}");
    assert!(rolled.iter().any(|r| r.policy.contains("candidate")));
}

#[test]
fn the_plans_sampling_is_what_the_rollouts_ask() {
    let repo = repo();
    let recipe = RECIPE.replace(
        "plan: eval/dev.yaml, agent: sven, baseline: student, comparisons: 2",
        "plan: eval/dev.yaml, agent: sven, baseline: student, comparisons: 2, sampling: { temperature: 0.7 }",
    );
    let rollouts = candidate_wins();
    let dir = tempfile::tempdir().unwrap();
    run_with(
        &resolved(&repo, &recipe),
        dir.path(),
        &backend(),
        Some(&rollouts),
    )
    .unwrap();
    let rolled = rollouts.rolled.lock().unwrap();
    assert!(!rolled.is_empty());
    assert!(rolled.iter().all(|r| (r.temperature - 0.7).abs() < 1e-6));
}

/// A plan's cap on a reply's tokens is what every rollout of its arms asks, so a reply that does not end is cut at
/// a length, not at whatever the served card's speed lets it reach in the deadline; a plan with none asks none.
#[test]
fn the_plans_reply_cap_is_what_every_rollout_asks() {
    let uncapped = repo();
    let rollouts = candidate_wins();
    let dir = tempfile::tempdir().unwrap();
    run_with(
        &resolved(&uncapped, RECIPE),
        dir.path(),
        &backend(),
        Some(&rollouts),
    )
    .unwrap();
    assert!(rollouts
        .rolled
        .lock()
        .unwrap()
        .iter()
        .all(|r| r.max_output_tokens.is_none()));

    let capped = repo();
    // seed: the plan must state its seed; the scripted rollouts draw nothing from it.
    capped.write(
        "eval/dev.yaml",
        "schema: splinter.evalplan/v1\ncollection: collections/vim.yaml\nsplit: eval\n\
         executor: in-process\nattempts: 4\nseed: 5\nmax_output_tokens: 600\ndecision: { alpha: 0.05 }\n",
    );
    let rollouts = candidate_wins();
    let dir = tempfile::tempdir().unwrap();
    run_with(
        &resolved(&capped, RECIPE),
        dir.path(),
        &backend(),
        Some(&rollouts),
    )
    .unwrap();
    let rolled = rollouts.rolled.lock().unwrap();
    assert!(!rolled.is_empty());
    assert!(
        rolled.iter().all(|r| r.max_output_tokens == Some(600)),
        "{rolled:?}"
    );
}

#[test]
fn a_baseline_is_run_once_for_every_candidate_and_a_resumed_run_recomputes_nothing() {
    let repo = repo();
    let resolved = resolved(&repo, RECIPE);
    let backend = backend();
    let rollouts = candidate_wins();
    let dir = tempfile::tempdir().unwrap();

    run_with(&resolved, dir.path(), &backend, Some(&rollouts)).unwrap();
    // Two evaluation stages judge two candidates against one baseline: its
    // eight slots ran once, and each candidate's ran for itself.
    assert_eq!(rollouts.of(BASELINE).len(), 8);
    assert_eq!(rollouts.count(), 3 * 8);
    let first = result_of(&dir.path().join("eval-lora-r8")).unwrap();
    let second = result_of(&dir.path().join("eval-lora-r16")).unwrap();
    assert_eq!(
        first.baseline.unwrap().trials_product,
        second.baseline.unwrap().trials_product,
        "one baseline product"
    );

    let again = run_with(&resolved, dir.path(), &backend, Some(&rollouts)).unwrap();
    assert!(again.iter().all(|(_, computed)| !computed), "{again:?}");
    assert_eq!(rollouts.count(), 3 * 8, "nothing committed ran again");
}

#[test]
fn a_failed_slot_is_attempted_again_and_one_that_never_grades_is_not_counted() {
    let repo = repo();
    // Every rollout of the candidate fails in the infrastructure; the baseline grades.
    let rollouts = FakeRollouts::scripted(|policy, _| {
        if policy.contains("candidate") {
            Err("the server was lost".into())
        } else {
            Ok(Some(0.0))
        }
    });
    let dir = tempfile::tempdir().unwrap();
    run_with(
        &resolved(&repo, RECIPE),
        dir.path(),
        &backend(),
        Some(&rollouts),
    )
    .unwrap();

    let result = result_of(&dir.path().join("eval-lora-r8")).unwrap();
    let candidate = result.candidate.unwrap();
    assert_eq!((candidate.trials, candidate.counted), (8, 0));
    assert_eq!(candidate.pass_rate, None, "unmeasured is not zero");
    assert_eq!(result.decision, Decision::Inconclusive);
    // Each slot was asked three times: the first and two retries.
    let candidates: usize = rollouts
        .rolled
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.policy.contains("candidate"))
        .count();
    assert_eq!(candidates, 2 * 8 * 3);
}

#[test]
fn a_task_that_is_not_answered_in_one_reply_is_refused_when_the_recipe_resolves() {
    let repo = repo();
    // A task whose agent must use tools: no answer file.
    held_out(&repo, "002-other", None);
    let refused = resolve(&repo.root, RECIPE, connections())
        .unwrap_err()
        .0
        .join("\n");
    assert!(
        refused.contains("eval/002-other") && refused.contains("answered in one reply"),
        "{refused}"
    );
}

#[test]
fn what_the_in_process_executor_cannot_honour_is_refused_naming_it() {
    let repo = repo();
    let refused = |with: &str| {
        let recipe = RECIPE.replace(
            "plan: eval/dev.yaml, agent: sven, baseline: student, comparisons: 2",
            &format!("plan: eval/dev.yaml, agent: sven, baseline: student, comparisons: 2, {with}"),
        );
        resolve(&repo.root, &recipe, connections())
            .unwrap_err()
            .0
            .join("\n")
    };
    assert!(refused("sampling: { top_k: 20 }").contains("whole distribution"));
    assert!(refused("args: [--config, presets/sven.yaml]").contains("runs no agent process"));
    assert!(refused("system_prompt: presets/sven.yaml").contains("runs no agent process"));

    // seed: the plan must state its seed; it is parsed here and never drawn from.
    let plan = |extra: &str| {
        EvalPlan::parse(&format!(
            "schema: splinter.evalplan/v1\ncollection: collections/vim.yaml\nexecutor: in-process\n\
             attempts: 1\nseed: 5\ndecision: {{ alpha: 0.05 }}\n{extra}"
        ))
        .map(|_| ())
        .unwrap_err()
        .0
        .join("\n")
    };
    assert!(plan("environment: environments/vim.yaml\n").contains("names no environment"));
    assert!(plan("max_output_tokens: 0\n").contains("max_output_tokens"));
    // The execution worker's agent keeps its own limits: a cap it would not honour is refused, not ignored.
    // seed: the plan must state its seed; it is parsed here and never drawn from.
    let worker = EvalPlan::parse(
        "schema: splinter.evalplan/v1\ncollection: collections/vim.yaml\nenvironment: environments/vim.yaml\n\
         attempts: 1\nseed: 5\nmax_output_tokens: 600\ndecision: { alpha: 0.05 }\n",
    )
    .map(|_| ())
    .unwrap_err()
    .0
    .join("\n");
    assert!(
        worker.contains("max_output_tokens") && worker.contains("in-process"),
        "{worker}"
    );
    assert!(
        plan("authority: { command: [exam], public_key: keys/exam.pub }\n").contains("protected")
    );
}

#[test]
fn a_run_without_in_process_rollouts_is_refused_before_anything_runs() {
    let repo = repo();
    let dir = tempfile::tempdir().unwrap();
    let backend = backend();
    let error = run_with(&resolved(&repo, RECIPE), dir.path(), &backend, None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("eval-lora-r8") && error.contains("in-process rollouts"),
        "{error}"
    );
    assert!(backend.executed().is_empty(), "nothing ran");
}
