// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning runs that a script or an agent can
// read back in full through typed queries, for its clients. If your team
// needs expertise in machine-readable interfaces to machine-learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The query verbs over a whole run of the reference recipe: a script finds
//! the run, reads its stages with where each product came from, pages and
//! filters its trials, opens a trial down to its tool calls, reads a
//! dataset's records with their provenance, a training stage's progress, the
//! evaluations and the event log; every path stays inside the run, and a
//! protected evaluation's material is refused by type. One run serves every
//! check: a run of the reference recipe is what costs.

use serde_json::json;
use splinter_factory::query::{self, Page, QueryError, Split, StageOrigin, TrialFilter};
use splinter_factory::run::{fork, RunError};

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE};

fn backend() -> FakeBackend {
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    backend
}

fn trainer() -> FakeTrainer {
    FakeTrainer {
        progress: vec![
            json!({"type": "step", "step": 1, "steps": 2, "loss": 2.0}),
            json!({"type": "step", "step": 2, "steps": 2, "loss": null}),
        ],
        ..FakeTrainer::default()
    }
}

#[test]
fn a_script_reads_a_whole_run_through_the_query_verbs() {
    let repo = Repo::new();
    decisive(&repo);
    let resolved = resolved(&repo, RECIPE);
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("project/runs/first");
    std::fs::create_dir_all(&dir).unwrap();
    run(&resolved, &dir, &backend(), &trainer()).unwrap();

    // Found under its root, summarised from its own records.
    let runs = query::runs(&[root.path().to_path_buf()], "elsewhere").unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].path, dir);
    assert_eq!(
        runs[0].read_from,
        splinter_factory::run::ReadFrom::Files,
        "its controller is not of this host: its files are read"
    );
    assert_eq!(runs[0].recipe.as_deref(), Some("vim-mastery"));
    assert!(runs[0].finished);
    assert_eq!(runs[0].stages.completed, runs[0].stages.total);

    // Every stage ran here, with its operation, timings and product.
    let stages = query::stages(&dir, "elsewhere", Some(&resolved.plan)).unwrap();
    let local = stages.iter().find(|s| s.key == "local").unwrap();
    assert_eq!(local.operation, "attempt.collect");
    assert_eq!(local.origin, StageOrigin::Ran);
    assert!(local.product.is_some() && local.started_at <= local.finished_at);
    assert_eq!(local.slots.get("finished"), Some(&4));
    assert!(stages
        .iter()
        .all(|s| s.state == "completed" && s.origin == StageOrigin::Ran));

    // Trials by page, then filtered.
    let page = query::trials(
        &dir,
        "local",
        Page::new(0, 3).unwrap(),
        &TrialFilter::default(),
    )
    .unwrap();
    assert_eq!((page.items.len(), page.total, page.next), (3, 4, Some(3)));
    let failed: TrialFilter = "grade=failed task~002".parse().unwrap();
    let failed = query::trials(&dir, "local", Page::default(), &failed).unwrap();
    assert_eq!(failed.total, 2);
    assert!(failed
        .items
        .iter()
        .all(|r| r.trial.task == "train/002-second"));
    assert!("grade=maybe".parse::<TrialFilter>().is_err());
    assert!("colour=red".parse::<TrialFilter>().is_err());

    // One trial down to its tool calls and their results.
    let slot = page.items[0].trial.slot.to_string();
    let detail = query::trial(&dir, "local", &slot, None, Page::default()).unwrap();
    let trace = detail.trace.expect("the trial has a trace");
    assert_eq!(trace.steps.items[0].role, "user");
    let acted = &trace.steps.items[1];
    assert_eq!(acted.role, "agent");
    assert_eq!(acted.tool_calls[0].name, "vim-vim");
    assert!(
        acted.tool_calls[0].result.is_some(),
        "a call is answered by its result"
    );
    assert!(matches!(
        query::trial(&dir, "local", &slot, Some(99), Page::default()),
        Err(QueryError::NotFound(_))
    ));

    // A dataset's records with the trial each came from.
    let records = query::records(&dir, "sft", Split::Train, Page::default()).unwrap();
    assert_eq!(records.total, 2);
    let provenance = records.items[0].provenance.as_ref().unwrap();
    assert!(provenance
        .slot
        .as_deref()
        .is_some_and(|s| s.starts_with(provenance.pass.as_deref().unwrap())));
    assert!(!provenance.supervised_messages.is_empty());

    // A training stage's progress; the evaluations; the event log by cursor.
    let progress = query::progress(&dir, "lora-r8", Page::default()).unwrap();
    let points = &progress.points;
    assert_eq!(progress.file.as_deref(), Some("lora-r8/progress.jsonl"));
    assert_eq!(points.items[1].loss, None);
    // seed: any seed draws the same decisions; the intervals are not checked.
    let evaluations = query::evaluations(&dir, 3).unwrap();
    assert_eq!(evaluations.len(), 2);
    assert!(evaluations
        .iter()
        .all(|e| e.decision.as_deref() == Some("improved")));
    let first = query::events(&dir, 0, Page::new(0, 5).unwrap()).unwrap();
    assert_eq!((first.items.len(), first.next, first.more), (5, 5, true));
    let then = query::events(&dir, first.next, Page::new(0, 5).unwrap()).unwrap();
    assert_eq!(then.items[0].line, 5);

    confined_and_sealed(&dir);

    // A fork's products are imported, not run.
    let forked = root.path().join("project/runs/forked");
    fork(&dir, &forked).unwrap();
    run(&resolved, &forked, &backend(), &trainer()).unwrap();
    let stages = query::stages(&forked, "elsewhere", Some(&resolved.plan)).unwrap();
    assert!(stages
        .iter()
        .all(|s| matches!(&s.origin, StageOrigin::ImportedByFork { source } if *source == dir.canonicalize().unwrap())),
        "{stages:?}");
    assert_eq!(
        query::runs(&[root.path().to_path_buf()], "elsewhere")
            .unwrap()
            .len(),
        2
    );
}

/// Every path a query reads stays inside the run `dir`, and a protected
/// evaluation's material is refused by type.
fn confined_and_sealed(dir: &std::path::Path) {
    let all = TrialFilter::default();
    for outside in ["../local", "/etc", "local/../../x", ""] {
        assert!(
            matches!(
                query::trials(dir, outside, Page::default(), &all),
                Err(QueryError::Refused(_))
            ),
            "{outside:?}"
        );
    }
    // A link inside the run that leads out of it.
    let elsewhere = tempfile::tempdir().unwrap();
    std::fs::copy(
        dir.join("local/trials.jsonl"),
        elsewhere.path().join("trials.jsonl"),
    )
    .unwrap();
    std::os::unix::fs::symlink(elsewhere.path(), dir.join("escape")).unwrap();
    assert!(matches!(
        query::trials(dir, "escape", Page::default(), &all),
        Err(QueryError::Refused(_))
    ));
    // A protected evaluation's stage, and anything under it, is sealed.
    let exam = dir.join("exam");
    std::fs::create_dir_all(exam.join("_arms/candidate")).unwrap();
    std::fs::write(
        exam.join("result.json"),
        json!({"schema": splinter_core::factory::product::EVAL_SCHEMA, "protected": true})
            .to_string(),
    )
    .unwrap();
    std::fs::copy(
        dir.join("local/trials.jsonl"),
        exam.join("_arms/candidate/trials.jsonl"),
    )
    .unwrap();
    for stage in ["exam", "exam/_arms/candidate"] {
        assert!(
            matches!(
                query::trials(dir, stage, Page::default(), &all),
                Err(QueryError::Sealed(_))
            ),
            "{stage}"
        );
    }
    assert!(matches!(Page::new(0, 0), Err(QueryError::Refused(_))));
}

// seed: a recipe states every pass's seed; the fake backend draws nothing from it.
const SUBRECIPE: &str = "schema: splinter.recipe/v2
name: frontier
inputs: { course: { kind: files, path: collections/vim.yaml } }
models: { student: \"brain:Qwen/Qwen3-4B\" }
agents: { chat: { agent: sven } }
stages:
  - id: frontier
    uses: recipe
    inputs: { collection: $inputs.course }
    with:
      recipe: std:curriculum.frontier@1
      models: { model: student }
      agents: { agent: chat }
      params: { environment: environments/vim.yaml, probe_seed: 1 }
";

#[test]
fn a_stage_not_begun_is_listed_by_the_keys_it_expands_to() {
    let repo = Repo::new();
    let resolved = resolved(&repo, SUBRECIPE);
    let planned: Vec<String> = resolved.plan.stages.iter().map(|s| s.key.clone()).collect();
    assert!(
        planned.iter().all(|k| k != "frontier") && planned.len() > 1,
        "a subrecipe expands into stages of its own: {planned:?}"
    );
    let dir = tempfile::tempdir().unwrap();
    let backend = FakeBackend::with(Outcome::Fail);
    backend.script("train/001-first", &[Outcome::Pass; 4]);
    backend.script(
        "train/002-second",
        &[Outcome::Pass, Outcome::Fail, Outcome::Fail, Outcome::Fail],
    );
    *backend.crash_after.lock().unwrap() = Some(1);
    let crashed = run(&resolved, dir.path(), &backend, &FakeTrainer::default());
    assert!(matches!(crashed, Err(RunError::Backend(_))), "{crashed:?}");

    let keys = |rows: &[query::StageRow]| rows.iter().map(|r| r.key.clone()).collect::<Vec<_>>();
    let before = query::stages(dir.path(), "elsewhere", Some(&resolved.plan)).unwrap();
    assert!(before.iter().any(|r| r.state == "planned"), "{before:?}");
    assert!(
        keys(&before).iter().all(|k| planned.contains(k)),
        "{before:?}"
    );

    // Finished, every row still carries its key.
    run(&resolved, dir.path(), &backend, &FakeTrainer::default()).unwrap();
    let after = keys(&query::stages(dir.path(), "elsewhere", Some(&resolved.plan)).unwrap());
    for key in keys(&before) {
        assert!(after.contains(&key), "{key} vanished: {after:?}");
    }

    // Without a plan the recipe's own ids stand in.
    let bare = tempfile::tempdir().unwrap();
    *backend.crash_after.lock().unwrap() = Some(1);
    let _ = run(&resolved, bare.path(), &backend, &FakeTrainer::default());
    let fallback = query::stages(bare.path(), "elsewhere", None).unwrap();
    assert!(
        keys(&fallback).contains(&"frontier".to_owned()),
        "{fallback:?}"
    );
}
