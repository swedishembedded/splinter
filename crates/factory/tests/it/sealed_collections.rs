// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation designs whose final test set
// never leaks into training, curation or tuning, for its clients. If your
// team needs expertise in trustworthy capability evaluation, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: a capability names its evaluation collections by kind (baseline,
//! held out, transfer, retention, negative control, efficiency) and a final
//! collection that is sealed: its file says `sealed: true`, it is examined
//! only through a protected plan, and nothing else reads its tasks. A
//! recipe that would pin, attempt, project into a dataset, evaluate in the
//! open or tune on it is refused when it resolves; a run that read it
//! before it was sealed is refused to every query, saved view and the
//! endpoint, item by item, its aggregates still read. A baseline is
//! measured under the configuration its candidate is evaluated under, and
//! each candidate says whether it was.

use std::path::Path;

use splinter_factory::bindings::Bindings;
use splinter_factory::capability::{self, EvaluationKind};
use splinter_factory::capability_status;
use splinter_factory::collection::{self, LoadError};
use splinter_factory::machine_config::MachineConfig;
use splinter_factory::query::views::{self, SavedView};
use splinter_factory::query::{self, Page, QueryError, TrialFilter};
use splinter_factory::resolve::{resolve, resolve_bound};
use splinter_factory::task_run::{AgentChoice, TaskRun, ATTEMPT_STAGE};

use crate::capabilities::{project, write, CAPABILITY};
use crate::repo::connections;
use crate::template_runs::{run_text, written, Fakes};

/// A protected plan examining the final collection.
const FINAL_PLAN: &str = "schema: splinter.evalplan/v1\nattempts: 1\nseed: 5\n\
decision: { alpha: 0.05, comparisons: 1 }\n\
authority: { command: [sh, eval/examine.sh], public_key: eval/examiner.pub }\n";

/// The capability project with a final task of its own in a sealed
/// collection, and the capability naming every kind.
fn sealed_project() -> tempfile::TempDir {
    let dir = project();
    let root = dir.path();
    let greet = root.join("tasks/eval/001-greet");
    for file in [
        "task.toml",
        "instruction.md",
        "tests/test.sh",
        "environment/Dockerfile",
    ] {
        let text = std::fs::read_to_string(greet.join(file)).unwrap();
        write(&root.join("tasks/final/001-sealed").join(file), &text);
    }
    write(
        &root.join("collections/final.yaml"),
        "schema: splinter.collection/v1\nname: final\nroot: tasks\ninclude: [final]\nsealed: true\n",
    );
    write(&root.join("eval/final.yaml"), FINAL_PLAN);
    write(
        &root.join("capabilities/greeting.yaml"),
        &format!(
            "{CAPABILITY}retention: {{ collections: [collections/kept.yaml], max_drop: 0.1 }}\n\
             collections: {{ baseline: [collections/held.yaml], transfer: [collections/kept.yaml] }}\n\
             final: {{ collection: collections/final.yaml, plan: eval/final.yaml }}\n"
        ),
    );
    dir
}

fn baseline_run(collection: &str, task: &str, model: &str) -> TaskRun {
    TaskRun {
        collection: collection.into(),
        tasks: vec![task.into()],
        model: Some(("student".into(), model.into())),
        agent: AgentChoice::Adapter("sven".into()),
        environment: "environments/default.yaml".into(),
        attempts: 2,
        // seed: the scripted worker draws nothing from it.
        seed: 1,
    }
}

fn refused(root: &Path, recipe: &str) -> String {
    match resolve(root, recipe, connections()) {
        Ok(_) => panic!("a recipe reading the sealed collection resolves:\n{recipe}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_capability_names_its_collections_by_kind_and_its_final_one_must_be_sealed() {
    let dir = sealed_project();
    let root = dir.path();
    let greeting = capability::load(root, "greeting").unwrap();
    let kinds: Vec<(EvaluationKind, &str)> = greeting.file.kinds();
    assert_eq!(
        kinds,
        [
            (EvaluationKind::Baseline, "collections/held.yaml"),
            (EvaluationKind::HeldOut, "collections/held.yaml"),
            (EvaluationKind::Transfer, "collections/kept.yaml"),
            (EvaluationKind::Retention, "collections/kept.yaml"),
            (EvaluationKind::Final, "collections/final.yaml"),
        ]
    );

    // A final collection that is not sealed, one also measured in the
    // open, an open collection holding a sealed task, a plan that is not
    // protected: each refused, every problem at once.
    write(
        &root.join("collections/open-final.yaml"),
        "schema: splinter.collection/v1\nname: open\nroot: tasks\ninclude: [final]\n",
    );
    write(
        &root.join("collections/everything.yaml"),
        "schema: splinter.collection/v1\nname: everything\nroot: tasks\n",
    );
    write(
        &root.join("capabilities/leaky.yaml"),
        "schema: splinter.capability/v1\ndescription: d\n\
         evaluations: [collections/held.yaml, collections/final.yaml]\n\
         collections: { efficiency: [collections/everything.yaml] }\n\
         final: { collection: collections/final.yaml, plan: eval/held.yaml }\n",
    );
    let error = capability::load(root, "leaky").unwrap_err().to_string();
    for problem in [
        "held-out: collections/final.yaml is sealed",
        "also named for training or open evaluation",
        "collections/everything.yaml holds tasks of the sealed collections/final.yaml (final/001-sealed)",
        "eval/held.yaml is not a protected plan",
    ] {
        assert!(error.contains(problem), "{problem}: {error}");
    }
    write(
        &root.join("capabilities/leaky.yaml"),
        "schema: splinter.capability/v1\ndescription: d\nevaluations: [collections/held.yaml]\n\
         final: { collection: collections/open-final.yaml, plan: eval/final.yaml }\n",
    );
    let error = capability::load(root, "leaky").unwrap_err().to_string();
    assert!(error.contains("open-final.yaml is not sealed"), "{error}");
}

#[test]
fn nothing_pins_attempts_projects_evaluates_or_tunes_on_the_sealed_collection() {
    let dir = sealed_project();
    let root = dir.path();
    // Its tasks are read by nothing in the project.
    assert!(matches!(
        collection::load(root, "collections/final.yaml"),
        Err(LoadError::Sealed(_))
    ));
    assert!(matches!(
        collection::task_sources(root, "collections/final.yaml"),
        Err(LoadError::Sealed(_))
    ));

    // Attempts at it (`tasks run`).
    let attempts = baseline_run(
        "collections/final.yaml",
        "final/001-sealed",
        "brain:Qwen/Qwen3-4B",
    );
    assert!(refused(root, &attempts.recipe()).contains("sealed"));
    // A dataset projected from attempts at it, trained and evaluated.
    let sft = std::fs::read_to_string(root.join("recipes/agent-sft.yaml"))
        .unwrap()
        .replace("collections/tasks.yaml", "collections/final.yaml");
    assert!(refused(root, &sft).contains("collections/final.yaml is sealed"));
    // A development plan measuring candidates on it in the open.
    // seed: a plan states its seed; it is refused before anything is drawn.
    write(
        &root.join("eval/open-final.yaml"),
        "schema: splinter.evalplan/v1\ncollection: collections/final.yaml\n\
         environment: environments/default.yaml\nattempts: 8\nseed: 4\ndecision: { alpha: 0.05 }\n",
    );
    let open = std::fs::read_to_string(root.join("recipes/agent-sft.yaml"))
        .unwrap()
        .replace("eval/held.yaml", "eval/open-final.yaml");
    assert!(refused(root, &open).contains("collections/final.yaml is sealed"));

    // Its task folders bound to a recipe's input at invocation.
    // seed: a recipe states every stage's seed; it is refused before anything is drawn.
    let bound_recipe = "schema: splinter.recipe/v2\nname: bound\ninputs: { tasks: { kind: files } }\n\
        models: { student: \"brain:Qwen/Qwen3-4B\" }\nstages:\n\
        \x20 - { id: pinned, uses: tasks.pin, inputs: { collection: $inputs.tasks } }\n\
        \x20 - id: attempts\n    uses: attempt.collect\n    inputs: { tasks: $stages.pinned.tasks }\n    \
        with: { agent: sven, model: student, environment: environments/default.yaml, attempts: 1, seed: 1 }\n";
    for folder in ["tasks/final", "tasks"] {
        let mut bound = Bindings::default();
        bound
            .bind_input(&format!("tasks={}", root.join(folder).display()))
            .unwrap();
        let machine = MachineConfig::parse("schema: splinter.config/v1\n").unwrap();
        let Err(why) = resolve_bound(
            root,
            bound_recipe,
            connections(),
            &machine,
            &bound.bound_inputs(),
        ) else {
            panic!("{folder} bound to an input resolves");
        };
        assert!(
            why.to_string().contains("sealed final collection"),
            "{folder}: {why}"
        );
    }

    // A parameter search over it.
    let search = written("harness-search");
    let search_root = search.path();
    std::fs::create_dir_all(search_root.join("tasks/final")).unwrap();
    write(
        &search_root.join("collections/final.yaml"),
        "schema: splinter.collection/v1\nname: final\nroot: tasks\nsealed: true\n",
    );
    let recipe = std::fs::read_to_string(search_root.join("recipes/harness-search.yaml"))
        .unwrap()
        .replace("collections/tasks.yaml", "collections/final.yaml");
    assert!(refused(search_root, &recipe).contains("sealed"));
}

#[test]
fn a_run_that_read_a_collection_before_it_was_sealed_is_refused_item_by_item() {
    let dir = project();
    let root = dir.path();
    let run = root.join("runs/before");
    run_text(
        root,
        &baseline_run(
            "collections/held.yaml",
            "eval/001-greet",
            "brain:Qwen/Qwen3-4B",
        )
        .recipe(),
        &run,
        &Fakes::new(&[], 0),
    );
    let all = TrialFilter::default();
    assert!(query::trials(&run, ATTEMPT_STAGE, Page::default(), &all).is_ok());

    // Sealed afterwards: its trials, the view over them and every stage
    // row say so; what the run aggregated is still read.
    write(
        &root.join("collections/held.yaml"),
        "schema: splinter.collection/v1\nname: held\nroot: tasks\ninclude: [eval]\nsealed: true\n",
    );
    let read = query::trials(&run, ATTEMPT_STAGE, Page::default(), &all);
    match read {
        Err(QueryError::Sealed(why)) => {
            assert!(why.contains("collections/held.yaml"), "{why}");
        }
        other => panic!("read a sealed run's trials: {:?}", other.map(|p| p.total)),
    }
    let view = SavedView::parse(
        "schema: splinter.view/v1\nname: all\nkind: trials\nstage: attempts\ncolumns: [slot, task]\n",
    )
    .unwrap();
    let roots = [root.join("runs")];
    assert!(matches!(
        views::run(&view, root, &roots, "test-host", Page::default()),
        Err(QueryError::Sealed(_))
    ));
    let rows = query::stages(&run, "test-host", None).unwrap();
    assert!(rows.iter().all(|r| r.sealed), "{rows:#?}");
    // seed: the evaluations' intervals; the run has none to bootstrap.
    assert!(query::evaluations(&run, 3).is_ok());
}

#[test]
fn a_baseline_is_compared_with_the_configuration_its_candidate_is_evaluated_under() {
    let dir = project();
    let root = dir.path();
    // The base measured under another model than the evaluation's
    // baseline arm runs.
    run_text(
        root,
        &baseline_run(
            "collections/held.yaml",
            "eval/001-greet",
            "brain:Qwen/Qwen3-8B",
        )
        .recipe(),
        &root.join("runs/a-other"),
        &Fakes::new(&[], 0),
    );
    let recipe = std::fs::read_to_string(root.join("recipes/agent-sft.yaml")).unwrap();
    run_text(
        root,
        &recipe,
        &root.join("runs/b-evaluated"),
        &Fakes::new(&["train/001-hello"], 4),
    );
    let status_of = |root: &Path| {
        let greeting = capability::load(root, "greeting").unwrap();
        let mut runs: Vec<_> = std::fs::read_dir(root.join("runs"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        runs.sort();
        // seed: the evaluations' intervals; the check reads none.
        capability_status::status(root, &greeting, &runs, "test-host", 3)
    };
    let status = status_of(root);
    let check = status.candidates[0]
        .baseline_configuration
        .clone()
        .expect("the evaluation's baseline arm is read");
    assert!(!check.matches, "{check:#?}");
    assert!(
        check.differences.iter().any(|d| d.starts_with("models:")),
        "{check:#?}"
    );
    assert_eq!(status.baselines[0].configuration.models.len(), 1);

    // Measured again under the evaluation's configuration: it matches.
    run_text(
        root,
        &baseline_run(
            "collections/held.yaml",
            "eval/001-greet",
            "brain:Qwen/Qwen3-4B",
        )
        .recipe(),
        &root.join("runs/c-same"),
        &Fakes::new(&[], 0),
    );
    let status = status_of(root);
    let check = status.candidates[0].baseline_configuration.clone().unwrap();
    assert!(check.matches, "{check:#?}");
    assert_eq!(
        check
            .baseline
            .as_deref()
            .map(|b| b.ends_with("c-same#attempts")),
        Some(true)
    );
}

#[test]
fn the_final_collections_signed_verdict_is_labelled_final_by_its_plan() {
    let dir = sealed_project();
    let root = dir.path();
    let recipe = std::fs::read_to_string(root.join("recipes/agent-sft.yaml")).unwrap();
    let trained = root.join("runs/a-trained");
    run_text(
        root,
        &recipe,
        &trained,
        &Fakes::new(&["train/001-hello"], 4),
    );
    // The examiner holds the sealed tasks and signs its verdict about the
    // candidate it is handed.
    let candidate = splinter_factory::run::training::candidate_of(&trained.join("lora")).unwrap();
    let digest = candidate
        .artifacts
        .iter()
        .find(|a| a.path.ends_with(".safetensors"))
        .unwrap()
        .digest
        .to_string();
    // seed: the examiner's test key; the evaluation checks a signature under it.
    let signer = ed25519_dalek::SigningKey::from_bytes(&[5; 32]);
    let public: String = signer
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    write(&root.join("eval/examiner.pub"), &public);
    write(
        &root.join("eval/verdict.json"),
        &crate::factory_run::signed_verdict(&signer, &digest, None, 0.05, true),
    );
    write(
        &root.join("eval/examine.sh"),
        "#!/bin/sh\n# --candidate FILE --out FILE\ncp eval/verdict.json \"$4\"\n",
    );
    let examined = recipe.replace(
        "  - id: release\n",
        "  - id: eval-final\n    uses: evaluation\n    inputs: { candidate: $stages.lora.model }\n    \
         with: { plan: eval/final.yaml, agent: sven, baseline: student }\n  - id: release\n",
    );
    let out = root.join("runs/b-examined");
    splinter_factory::run::fork(&trained, &out).unwrap();
    run_text(root, &examined, &out, &Fakes::new(&["train/001-hello"], 4));

    let greeting = capability::load(root, "greeting").unwrap();
    // seed: the evaluations' intervals; the label reads none.
    let status = capability_status::status(root, &greeting, &[out], "test-host", 3);
    let labelled: Vec<(&str, &str)> = status
        .candidates
        .iter()
        .flat_map(|c| c.evaluations.iter())
        .map(|e| (e.stage.as_str(), e.purpose))
        .collect();
    assert!(
        labelled.contains(&("eval-final", "final")),
        "{labelled:?} {status:#?}"
    );
    assert!(labelled.contains(&("eval", "evaluation")), "{labelled:?}");
}
