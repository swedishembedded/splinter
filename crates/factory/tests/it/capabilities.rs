// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Spec: a capability states what a model should learn by reference to the
//! project's collections and runs, every problem with it named at once, and
//! its status follows from the project's evaluations alone: not measured,
//! baseline measured, in development, improvement measured, acceptance
//! criteria met, regression found, each with its evidence.

use std::path::Path;

use splinter_factory::capability;
use splinter_factory::capability_status::{self, Status};
use splinter_factory::task_run::{AgentChoice, TaskRun};

use crate::fakes::Outcome;
use crate::template_runs::{run_text, written, Fakes};

pub(crate) fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

pub(crate) const CAPABILITY: &str = "schema: splinter.capability/v1
description: Greet as asked.
tasks: [collections/train.yaml]
objectives: [sft]
evaluations: [collections/held.yaml]
acceptance: { min_pass_rate: 0.9 }
";

/// The agent-sft template, its task collection divided into the
/// capability's training, evaluation and retention collections, with a
/// retention task of its own.
pub(crate) fn project() -> tempfile::TempDir {
    let dir = written("agent-sft");
    let root = dir.path();
    for (name, include) in [("train", "train"), ("held", "eval"), ("kept", "retention")] {
        write(
            &root.join(format!("collections/{name}.yaml")),
            &format!(
                "schema: splinter.collection/v1\nname: {name}\nroot: tasks\ninclude: [{include}]\n"
            ),
        );
    }
    let greet = root.join("tasks/eval/001-greet");
    for file in [
        "task.toml",
        "instruction.md",
        "tests/test.sh",
        "environment/Dockerfile",
    ] {
        let text = std::fs::read_to_string(greet.join(file)).unwrap();
        write(&root.join("tasks/retention/001-keep").join(file), &text);
    }
    write(&root.join("capabilities/greeting.yaml"), CAPABILITY);
    dir
}

fn status_of(root: &Path) -> capability_status::CapabilityStatus {
    let greeting = capability::load(root, "greeting").unwrap();
    let mut runs: Vec<_> = std::fs::read_dir(root.join("runs"))
        .map(|entries| entries.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    runs.sort();
    // seed: the bootstrap intervals' seed; the verdicts read no interval
    // that a seed could move across zero here.
    capability_status::status(root, &greeting, &runs, "test-host", 3)
}

/// The agent-sft recipe with the candidate also evaluated on the retention
/// tasks.
fn with_retention(recipe: &str) -> String {
    recipe.replace(
        "  - id: release\n",
        "  - { id: kept-tasks, uses: tasks.pin, inputs: { collection: $inputs.tasks }, with: { split: retention } }\n\
         \x20 - id: eval-kept\n    uses: evaluation\n    inputs: { candidate: $stages.lora.model, tasks: $stages.kept-tasks.tasks }\n    \
         with: { plan: eval/held.yaml, agent: sven, baseline: student }\n  - id: release\n",
    )
}

#[test]
fn a_capability_names_every_problem_with_it() {
    let dir = project();
    let root = dir.path();
    write(
        &root.join("capabilities/broken.yaml"),
        "schema: splinter.capability/v1\ndescription: ''\ntasks: [collections/missing.yaml]\n\
         objectives: [telepathy]\nacceptance: { min_pass_rate: 2 }\nexperiments: [runs/none]\n",
    );
    let error = capability::load(root, "broken").unwrap_err().to_string();
    for problem in [
        "description",
        "missing.yaml",
        "telepathy",
        "evaluation collection",
        "min_pass_rate",
        "runs/none",
    ] {
        assert!(error.contains(problem), "{problem}: {error}");
    }
    let listed = capability::list(root);
    assert_eq!(listed.len(), 2);
    assert!(listed
        .iter()
        .any(|c| c.as_ref().is_ok_and(|c| c.name == "greeting")));
    let unknown = capability::load(root, "nothing").unwrap_err().to_string();
    assert!(unknown.contains("broken, greeting"), "{unknown}");
}

#[test]
fn a_capabilitys_status_follows_its_evaluations_and_never_a_training_loss() {
    let dir = project();
    let root = dir.path();
    let status = status_of(root);
    assert_eq!(status.status, Status::NotMeasured, "{status:#?}");

    // The base attempted on the evaluation tasks: a baseline.
    let baseline = TaskRun {
        collection: "collections/held.yaml".into(),
        tasks: vec!["eval/001-greet".into()],
        model: Some(("student".into(), "brain:Qwen/Qwen3-4B".into())),
        agent: AgentChoice::Adapter("sven".into()),
        environment: "environments/default.yaml".into(),
        attempts: 2,
        // seed: the scripted worker draws nothing from it.
        seed: 1,
    };
    run_text(
        root,
        &baseline.recipe(),
        &root.join("runs/a-baseline"),
        &Fakes::new(&[], 0),
    );
    let status = status_of(root);
    assert_eq!(status.status, Status::BaselineMeasured, "{status:#?}");
    assert_eq!(
        (status.baselines[0].counted, status.baselines[0].passed),
        (2, 0)
    );

    // A candidate trained on its tasks, not evaluated yet.
    let recipe = std::fs::read_to_string(root.join("recipes/agent-sft.yaml")).unwrap();
    let trained = &recipe[..recipe.find("  - id: eval\n").unwrap()];
    run_text(
        root,
        trained,
        &root.join("runs/b-trained"),
        &Fakes::new(&["train/001-hello"], 4),
    );
    let status = status_of(root);
    assert_eq!(status.status, Status::InDevelopment, "{status:#?}");
    assert_eq!(status.in_development[0].candidate, "lora");

    // Evaluated: it improved and meets the acceptance criteria. Its release
    // promotes it.
    let recipe = recipe.replace(
        "with: { promote: false }",
        "with: { promote: true, requires: [target] }",
    );
    run_text(
        root,
        &recipe,
        &root.join("runs/c-evaluated"),
        &Fakes::new(&["train/001-hello"], 4),
    );
    let status = status_of(root);
    assert_eq!(status.status, Status::AcceptanceCriteriaMet, "{status:#?}");
    let newest = status.candidates.last().unwrap();
    assert_eq!(newest.evaluations[0].decision.as_deref(), Some("improved"));
    assert_eq!(newest.evaluations[0].candidate_pass_rate, Some(1.0));

    // A retention requirement no evaluation measured holds nothing back
    // from improvement, and accepts nothing.
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}retention: {{ collections: [collections/kept.yaml], max_drop: 0.1 }}\n"
        ),
    );
    assert_eq!(status_of(root).status, Status::ImprovementMeasured);

    // A newer candidate that improves and loses the retention task.
    let mut fakes = Fakes::new(&["train/001-hello"], 4);
    fakes
        .backend
        .candidate_on
        .insert("retention/001-keep".into(), Outcome::Fail);
    fakes
        .backend
        .script("retention/001-keep", &[Outcome::Pass; 8]);
    run_text(
        root,
        &with_retention(&recipe),
        &root.join("runs/d-regressed"),
        &fakes,
    );
    let status = status_of(root);
    assert_eq!(status.status, Status::RegressionFound, "{status:#?}");
    let newest = status.candidates.last().unwrap();
    assert!(newest
        .evaluations
        .iter()
        .any(|e| e.purpose == "retention" && e.difference == Some(-1.0)));
    assert!(status.unread.is_empty(), "{:?}", status.unread);

    // Compared across releases: each release judged by its candidate's
    // evaluations on the capability, oldest first.
    let compared: Vec<(String, Option<Status>)> = status
        .releases
        .iter()
        .map(|r| {
            (
                r.run.file_name().unwrap().to_string_lossy().into_owned(),
                r.verdict,
            )
        })
        .collect();
    assert_eq!(
        compared,
        [
            ("c-evaluated".to_owned(), Some(Status::ImprovementMeasured)),
            ("d-regressed".to_owned(), Some(Status::RegressionFound)),
        ],
        "{:#?}",
        status.releases
    );
    assert_eq!(status.releases[0].promoted.as_deref(), Some("lora"));
    assert!(status.releases[0]
        .evaluations
        .iter()
        .all(|e| e.purpose == "evaluation"));

    // A capability refers to datasets and releases (never copies them),
    // each a committed stage of a run; naming releases compares those alone.
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}datasets: [runs/c-evaluated#sft]
releases: [runs/d-regressed#release]
"
        ),
    );
    let named = capability::load(root, "greeting").unwrap();
    assert_eq!(named.file.datasets, ["runs/c-evaluated#sft"]);
    let status = status_of(root);
    assert_eq!(status.releases.len(), 1, "{:#?}", status.releases);
    assert_eq!(status.releases[0].release, "release");
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}datasets: [runs/c-evaluated#lora, nowhere]\n\
             releases: [runs/c-evaluated#sft, runs/none#release]\n"
        ),
    );
    let error = capability::load(root, "greeting").unwrap_err().to_string();
    for problem in [
        "datasets: runs/c-evaluated#lora",
        "datasets: nowhere",
        "releases: runs/c-evaluated#sft",
        "releases: runs/none#release",
    ] {
        assert!(error.contains(problem), "{problem}: {error}");
    }
}
