// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches whose buttons do
// exactly what their command line does, for its clients. If your team needs
// expertise in operator interfaces for learning pipelines, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: the workbench's actions are the command line's. The same recipe
//! checked by the workbench's control and by `splinter plan --expanded`
//! resolves to the same plan, and run through the workbench and through
//! `splinter run --detach` computes stages of the same identities, each
//! by a detached controller the command line's `project status` follows.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Config, Splinter};
use splinter_tui::control::{Launch, Outcome, ProjectControl, Request, SdkControl};

use crate::project_cli::{completed, Project};

/// The workbench's control over `project` with the binary's own machine
/// settings: the empty home it runs in, no environment.
fn control(project: &Project) -> SdkControl {
    let mut config = Config::from_vars(|_| None, &project.home);
    config.working_dir = project.root.clone();
    let controller = ControllerCommand {
        program: env!("CARGO_BIN_EXE_splinter").into(),
        flags: Vec::new(),
    }
    .rooted(&config);
    let splinter = Splinter::builder(config).build().unwrap();
    SdkControl::new(Arc::new(splinter), Some(controller))
}

/// Each stage of the run in `run` by key, with its identity, as `query
/// stages` reads it.
fn identities(project: &Project, run: &Path) -> Vec<(String, Value)> {
    let (code, stages) = project.json(&["query", "stages", run.to_str().unwrap()]);
    assert_eq!(code, 0, "{stages}");
    let rows = stages
        .get("stages")
        .and_then(Value::as_array)
        .or_else(|| stages.as_array())
        .unwrap_or_else(|| panic!("no stages in {stages}"));
    rows.iter()
        .map(|s| (s["key"].as_str().unwrap().to_owned(), s["stage_id"].clone()))
        .collect()
}

/// The project's recipe of pinned tasks, allowed to be resumed on another
/// build: the workbench prepares a run in this test's process, whose build
/// is not the binary's that carries it out (in `splinter tui` both are the
/// binary).
const RECIPE: &str = "recipes/mixed.yaml";

#[test]
fn the_workbench_and_the_command_line_resolve_and_run_a_recipe_the_same_way() {
    let project = Project::new("workbench-same");
    let pinned = std::fs::read_to_string(project.root.join("recipes/pin.yaml")).unwrap();
    crate::project_cli::write(
        &project.root.join(RECIPE),
        &pinned.replace("name: pin\n", "name: pin\nrevisions: mixed\n"),
    );
    let control = control(&project);
    let bindings = "schema: splinter.bindings/v1\n".to_owned();

    let (code, planned) = project.json(&["plan", "--expanded", RECIPE]);
    assert_eq!(code, 0, "{planned}");
    let checked = control.perform(&Request::Check {
        recipe: RECIPE.into(),
        bindings: bindings.clone(),
        generation: 1,
    });
    let Outcome::Checked {
        generation,
        problems,
        plan,
    } = checked
    else {
        panic!("{checked:?}");
    };
    assert_eq!(generation, 1);
    assert!(problems.is_empty(), "{problems:?}");
    assert_eq!(serde_json::to_value(&plan).unwrap(), planned["stages"]);

    // Every problem at once, as validate says them.
    let refused = control.perform(&Request::Check {
        recipe: RECIPE.into(),
        bindings: "schema: splinter.bindings/v1\nparams: { a: 1 }\nmodels: { b: \"x:y\" }\n".into(),
        generation: 2,
    });
    let Outcome::Checked { problems, .. } = refused else {
        panic!("{refused:?}");
    };
    assert_eq!(problems.len(), 2, "{problems:?}");
    let (code, _, text) = project.run(&["validate", RECIPE, "--param", "a=1", "--model", "b=x:y"]);
    assert_ne!(code, 0);
    for problem in &problems {
        assert!(text.contains(problem.as_str()), "{problem} in {text}");
    }

    let (code, detached) = project.json(&["run", RECIPE, "--out", "runs/cli", "--detach"]);
    assert_eq!(code, 0, "{detached}");
    let started = control.perform(&Request::Start(Launch {
        recipe: RECIPE.into(),
        bindings,
        out: "runs/workbench".into(),
        save: Some("bindings/pin.yaml".into()),
    }));
    let Outcome::Started { run, notice } = started else {
        panic!("{started:?}");
    };
    assert_eq!(run.0, "runs/workbench");
    assert!(notice.contains("launched as job"), "{notice}");
    assert!(
        project.root.join("bindings/pin.yaml").is_file(),
        "the bindings asked to be kept are written into the project"
    );

    let cli = project.root.join("runs/cli").canonicalize().unwrap();
    let workbench = project.root.join("runs/workbench").canonicalize().unwrap();
    completed(&project, &cli);
    completed(&project, &workbench);
    let (by_cli, by_workbench) = (identities(&project, &cli), identities(&project, &workbench));
    assert!(!by_cli.is_empty());
    assert!(by_cli.iter().all(|(_, id)| id.is_string()), "{by_cli:?}");
    assert_eq!(by_cli, by_workbench);
}
