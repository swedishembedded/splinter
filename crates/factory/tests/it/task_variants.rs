// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Spec: variants of a task come from a generated recipe and are proposed,
//! never added straight to a collection. A task is written and attempted;
//! the author model is shown it and writes variants (one quoting its
//! answer is refused); the variants are proposed from the run's product,
//! inspected, some admitted and some rejected; the admitted ones run, and
//! the earlier run's lock is what it was.

use std::collections::BTreeMap;
use std::sync::Arc;

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::authoring::{self, DEFAULT_COLLECTION};
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use splinter_factory::task_manifest::{Files, TaskManifest};
use splinter_factory::task_proposals::{self, Keep, Standing};
use splinter_factory::task_run::{AgentChoice, TaskRun, ATTEMPT_STAGE};
use splinter_factory::task_vary::{TaskVariants, DEFAULT_PROMPT, VARIANTS_STAGE};
use splinter_factory::view::trials_of;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::fakes::{FakeBackend, Outcome};
use crate::repo::connections;

/// An author that, shown the task, writes ten sound variants and one that
/// pastes its answer into its request.
struct Author;

#[async_trait::async_trait]
impl ModelProvider for Author {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "author-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let shown = serde_json::to_string(&request.messages).unwrap_or_default();
        assert!(
            shown.contains("Put the lines of names.txt in alphabetical order"),
            "the author is shown the task"
        );
        let mut tasks: Vec<serde_json::Value> = (0..10)
            .map(|n| {
                serde_json::json!({
                    "title": format!("Sort list {n}"),
                    "instruction": format!("Put the lines of list{n}.txt in alphabetical order, keeping every line once."),
                    "files": { format!("list{n}.txt"): format!("pear{n}\napple{n}\n") },
                    "expected": { format!("list{n}.txt"): format!("apple{n}\npear{n}\n") },
                })
            })
            .collect();
        tasks.push(serde_json::json!({
            "title": "Leaky",
            "instruction": "Replace the text of notes.txt with: version 2.0 brings the new parser to everyone",
            "files": { "notes.txt": "old\n" },
            "expected": { "notes.txt": "version 2.0 brings the new parser to everyone\n" },
        }));
        let reply = serde_json::json!({ "tasks": tasks }).to_string();
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Scripted;

impl Models for Scripted {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(Arc::new(Author), "scripted/author-1"))
    }
}

fn sort_task() -> TaskManifest {
    let mut task = TaskManifest::new(
        "environments/default.yaml",
        "Put the lines of names.txt in alphabetical order, keeping every line once.",
    );
    task.family = Some("sorting".into());
    task.initial = Files {
        files: BTreeMap::from([("names.txt".into(), "pear\napple\n".into())]),
    };
    task.expected = Some(Files {
        files: BTreeMap::from([("names.txt".into(), "apple\npear\n".into())]),
    });
    task
}

fn run_of(tasks: &[String]) -> TaskRun {
    TaskRun {
        collection: DEFAULT_COLLECTION.into(),
        tasks: tasks.to_vec(),
        model: Some(("policy".into(), "hosted:org/model".into())),
        agent: AgentChoice::Adapter("sven".into()),
        environment: "environments/default.yaml".into(),
        attempts: 1,
        // seed: the scripted worker draws nothing from it.
        seed: 3,
    }
}

fn carry_out(resolved: &splinter_factory::resolve::Resolved, run: &std::path::Path) {
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: None,
        models: Some(&Scripted),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    Factory::open(resolved, run, services, "test-controller")
        .unwrap()
        .run()
        .unwrap();
}

#[test]
fn ten_variants_are_generated_inspected_admitted_in_part_and_run() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    splinter_factory::templates::init_empty(root).unwrap();
    let written = authoring::create(root, DEFAULT_COLLECTION, "train/sort", &sort_task()).unwrap();

    // The task is attempted first.
    let first = run_of(&["train/sort".into()]).recipe();
    let first_resolved = resolve(root, &first, connections()).unwrap();
    carry_out(&first_resolved, &root.join("runs/first"));

    // Its variants, from a generated recipe.
    let variants = TaskVariants {
        task: "tasks/train/sort.yaml".into(),
        author: "hosted:org/author".into(),
        environment: "environments/default.yaml".into(),
        family: "sorting".into(),
        prompt: DEFAULT_PROMPT.into(),
    };
    let recipe = variants.recipe();
    let resolved = resolve(root, &recipe, connections()).expect("the variants recipe resolves");
    let run = root.join("runs/vary");
    carry_out(&resolved, &run);
    let refused = std::fs::read_to_string(run.join(VARIANTS_STAGE).join("refused.jsonl")).unwrap();
    assert!(refused.contains("notes.txt"), "{refused}");

    // Proposed from the run's product, not tasks of the collection yet; a
    // stage the run did not commit proposes nothing.
    assert!(task_proposals::propose_stage(root, &run, "absent", Keep::Record).is_err());
    let found = task_proposals::propose_stage(root, &run, VARIANTS_STAGE, Keep::Record).unwrap();
    assert_eq!(found.proposed.len(), 10, "{found:?}");
    assert!(found
        .proposed
        .iter()
        .all(|p| p.family.as_deref() == Some("sorting")));
    let loaded = splinter_factory::collection::load(root, DEFAULT_COLLECTION).unwrap();
    assert_eq!(loaded.collection.tasks.len(), 1);

    // Inspected: each proposal's copy is a manifest graded by its expected
    // files, its reference writing them.
    let copy = splinter_factory::task_manifest::read(&task_proposals::list(root).unwrap()[0].path)
        .unwrap();
    assert!(
        copy.expected.is_some() && copy.solution.is_some(),
        "{copy:?}"
    );

    // Three admitted, one rejected, the rest left proposed.
    let mut admitted = Vec::new();
    for (n, proposal) in found.proposed.iter().take(3).enumerate() {
        let id = format!("train/sort-variant-{n}");
        task_proposals::admit(root, proposal.proposal.hex(), DEFAULT_COLLECTION, Some(&id))
            .unwrap();
        admitted.push(id);
    }
    task_proposals::reject(root, found.proposed[3].proposal.hex(), "same as another").unwrap();
    let standings: Vec<Standing> = task_proposals::list(root)
        .unwrap()
        .into_iter()
        .map(|l| l.standing)
        .collect();
    assert_eq!(
        standings
            .iter()
            .filter(|s| matches!(s, Standing::Proposed))
            .count(),
        6
    );

    // The admitted variants run.
    let again = run_of(&admitted).recipe();
    let again_resolved = resolve(root, &again, connections()).unwrap();
    let variants_run = root.join("runs/variants");
    carry_out(&again_resolved, &variants_run);
    assert_eq!(
        trials_of(&variants_run.join(ATTEMPT_STAGE)).unwrap().len(),
        3
    );

    // The first run pinned what it pinned: the same recipe resolves to the
    // same lock, the task's revision unchanged.
    let first_again = resolve(root, &first, connections()).unwrap();
    assert_eq!(first_again.lock, first_resolved.lock);
    let loaded = splinter_factory::collection::load(root, DEFAULT_COLLECTION).unwrap();
    assert_eq!(
        loaded.collection.task("train/sort").unwrap().digest,
        written.revision.revision
    );
}
