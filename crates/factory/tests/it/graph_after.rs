// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines whose stages wait for exactly the
// stages they should, for its clients. If your team needs expertise in
// dependency graphs for machine-learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! `after`: a stage waits for the stages it names, a subrecipe's stages as a
//! whole, and binds nothing of them.

use splinter_factory::graph::compile;

use crate::graph::{no_files, registry, stage};

/// `after` orders a stage behind others without binding anything of them: the
/// stage waits for them, and nothing of them enters its inputs, which are
/// what its identity is made of.
#[test]
fn a_stage_waits_for_the_stages_it_names_after_and_binds_nothing_of_them() {
    let recipe = r#"
schema: splinter.recipe/v2
name: ordered
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: first, uses: source.make, with: { count: 1 } }
  - { id: second, uses: source.make, with: { count: 2 } }
  - { id: left_out, uses: source.make, when: false, with: { count: 3 } }
  - { id: waits, uses: source.make, after: [first, second, left_out], with: { count: 4 } }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    let waits = stage(&plan.stages, "waits");
    assert_eq!(waits.depends_on, ["first", "second"]);
    assert_eq!(waits.after, ["first", "second"]);
    assert!(waits.inputs.is_empty(), "{:?}", waits.inputs);
    let unknown = compile(
        &recipe.replace("[first, second, left_out]", "[nowhere]"),
        &registry(),
        &no_files,
    )
    .unwrap_err()
    .0
    .join("\n");
    assert!(
        unknown.contains("after") && unknown.contains("nowhere"),
        "{unknown}"
    );

    // A subrecipe stage is waited for as a whole: every stage it expanded
    // into, never its own id, which no compiled stage has.
    let fragment = r#"
schema: splinter.recipe/v2
name: fragment
inputs: { files: { kind: files, path: unused } }
models: { model: "brain:unused" }
stages:
  - { id: used, uses: files.use, inputs: { files: $inputs.files }, with: { model: model } }
  - { id: again, uses: files.use, inputs: { files: $inputs.files }, with: { model: model } }
outputs: { dataset: $stages.again.dataset }
"#;
    let nested = r#"
schema: splinter.recipe/v2
name: outer
models: { model: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: made, uses: source.make, with: { count: 1 } }
  - { id: book, uses: recipe, inputs: { files: $stages.made.files }, with: { recipe: fragment.yaml } }
  - { id: last, uses: source.make, after: [book], with: { count: 2 } }
"#;
    let load = |path: &str| match path {
        "fragment.yaml" => Ok(fragment.to_owned()),
        other => Err(format!("{other}: no such file")),
    };
    let plan = compile(nested, &registry(), &load).unwrap();
    assert_eq!(
        stage(&plan.stages, "last").depends_on,
        ["book.again", "book.used"]
    );
    assert_eq!(
        stage(&plan.stages, "last").after,
        ["book.used", "book.again"]
    );
    let ids: Vec<&str> = plan.stages.iter().map(|s| s.id.as_str()).collect();
    for compiled in &plan.stages {
        for dependency in &compiled.depends_on {
            assert!(
                ids.contains(&dependency.as_str()),
                "{dependency} is no stage"
            );
        }
    }
}

/// A stage named twice in `after` is waited for once.
#[test]
fn a_stage_named_twice_after_is_waited_for_once() {
    let recipe = r#"
schema: splinter.recipe/v2
name: twice
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: first, uses: source.make, with: { count: 1 } }
  - { id: waits, uses: source.make, after: [first, first], with: { count: 2 } }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    assert_eq!(stage(&plan.stages, "waits").after, ["first"]);
    assert_eq!(stage(&plan.stages, "waits").depends_on, ["first"]);
}
