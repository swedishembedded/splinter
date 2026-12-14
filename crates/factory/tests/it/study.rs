// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! A study's cells: the product of its axes in the order written, each the
//! study's recipe with the cell's parameter values as its defaults, so a
//! cell's run is an ordinary run of an ordinary recipe.

use serde_json::json;
use splinter_factory::bindings::Bindings;
use splinter_factory::graph;
use splinter_factory::study::Study;

const RECIPE: &str = r#"
schema: splinter.recipe/v2
name: arm
params:
  seed: { type: integer, default: 1 }
  per_task: { type: integer, default: null }
  retention: { type: boolean, default: false }
stages: []
"#;

// seed: the study sets seed values as data; the test compares them, nothing draws from them.
const STUDY: &str = r#"
schema: splinter.study/v1
name: transfer
recipe: recipes/arm.yaml
matrix:
  arm:
    b: {}
    c: { per_task: 1 }
  seed:
    s1: { seed: 1 }
    s2: { seed: 2 }
"#;

fn load(path: &str) -> Result<String, String> {
    match path {
        "recipes/arm.yaml" => Ok(RECIPE.to_owned()),
        other => Err(format!("{other}: no such file")),
    }
}

#[test]
fn a_study_is_one_run_of_its_recipe_per_cell_of_its_matrix() {
    let study = Study::parse(STUDY).unwrap();
    let cells = study.cells(&load, &Bindings::default()).unwrap();
    let names: Vec<&str> = cells.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["b-s1", "b-s2", "c-s1", "c-s2"]);
    let c2 = &cells[3];
    assert_eq!(c2.params, json!({ "per_task": 1, "seed": 2 }));
    // The cell's recipe is the study's with the cell's values as defaults,
    // under the cell's own name.
    let recipe = graph::parse(&c2.recipe_text).unwrap();
    assert_eq!(recipe.name, "arm-c-s2");
    assert_eq!(recipe.params["seed"].default, Some(json!(2)));
    assert_eq!(recipe.params["per_task"].default, Some(json!(1)));
}

#[test]
fn a_study_naming_what_its_recipe_lacks_is_refused_naming_each_problem() {
    // seed: refused before anything could draw from these values.
    let study = Study::parse(
        r#"
schema: splinter.study/v1
name: bad
recipe: recipes/arm.yaml
matrix:
  arm: { b: { nope: 1 } }
  seed: { s1: { seed: 1 }, s2: { seed: 2, per_task: 1 } }
  again: { x: { seed: 3 } }
"#,
    )
    .unwrap();
    let problems = study
        .cells(&load, &Bindings::default())
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "cell b-s1-x: the recipe has no parameter nope",
        "cell b-s1-x: parameter seed is set by axis seed and by axis again",
    ] {
        assert!(problems.contains(expected), "{expected:?} in:\n{problems}");
    }
    assert!(Study::parse("schema: splinter.recipe/v2\nname: x\nstages: []\n").is_err());
}

#[test]
fn a_named_cell_may_set_parameters_its_axes_leave_alone() {
    let study = Study::parse(&format!("{STUDY}cells:\n  c-s2: {{ retention: true }}\n")).unwrap();
    let cells = study.cells(&load, &Bindings::default()).unwrap();
    assert_eq!(
        cells[3].params,
        json!({ "per_task": 1, "seed": 2, "retention": true })
    );
    assert_eq!(cells[0].params, json!({ "seed": 1 }));
    // seed: refused before anything could draw from these values.
    let refused = Study::parse(&format!(
        "{STUDY}cells:\n  z-s9: {{ retention: true }}\n  c-s1: {{ seed: 5 }}\n"
    ))
    .unwrap();
    let problems = refused
        .cells(&load, &Bindings::default())
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "cells: the matrix has no cell z-s9",
        "cell c-s1: parameter seed is set by axis seed and by the cell",
    ] {
        assert!(problems.contains(expected), "{expected:?} in:\n{problems}");
    }
}

/// The reference recipe with the candidate's rank a parameter.
fn ranked() -> String {
    crate::repo::RECIPE
        .replace(
            "name: vim-mastery\n",
            "name: vim-mastery\nparams: { rank: { type: integer, default: 8 } }\n",
        )
        .replace("params: { rank: 8 }", "params: { rank: $params.rank }")
}

#[test]
fn a_studys_arms_read_back_in_its_order_with_the_values_that_make_them() {
    use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
    let repo = crate::repo::Repo::new();
    crate::factory_run::decisive(&repo);
    repo.write("recipes/ranked.yaml", &ranked());
    let study = Study::parse(
        "schema: splinter.study/v1\nname: ranks\nrecipe: recipes/ranked.yaml\n\
         matrix: { rank: { r8: { rank: 8 }, r4: { rank: 4 } } }\n",
    )
    .unwrap();
    let load =
        |path: &str| std::fs::read_to_string(repo.root.join(path)).map_err(|e| e.to_string());
    let cells = study.cells(&load, &Bindings::default()).unwrap();
    let out = tempfile::tempdir().unwrap();
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Pass)
    };
    // Only the first cell is run.
    crate::factory_run::run(
        &crate::factory_run::resolved(&repo, &cells[0].recipe_text),
        &out.path().join(&cells[0].name),
        &backend,
        &FakeTrainer::default(),
    )
    .unwrap();

    // seed: the intervals' seed; every arm passes, so any seed gives the point.
    let arms = splinter_factory::query::campaign::study_arms(out.path(), &study, 2).unwrap();
    let names: Vec<&str> = arms.iter().map(|a| a.cell.as_str()).collect();
    assert_eq!(names, ["r8", "r4"]);
    assert_eq!(arms[0].values, [("rank".to_owned(), "r8".to_owned())]);
    assert_eq!(
        arms[0].run.as_deref(),
        Some(out.path().join("r8").as_path())
    );
    assert!(arms[0].finished);
    assert_eq!(
        arms[0].evaluations,
        splinter_factory::query::evaluations(&out.path().join("r8"), 2).unwrap()
    );
    assert_eq!(arms[0].evaluations.len(), 2);
    assert!(arms[1].run.is_none() && !arms[1].finished && arms[1].evaluations.is_empty());
}
