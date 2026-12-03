// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning workflows whose stages depend on
// what a run asks for, checked before anything runs, for its clients. If your
// team needs expertise in composing reproducible pipelines from optional
// stages, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Conditional stages of the v2 recipe compiler: a stage needing several
//! conditions, and an optional input that names a product a condition left
//! out (a stage of the recipe, or an output of a workflow's own) and so
//! binds nothing, where a required input naming it is refused.

use splinter_factory::graph::compile;

use crate::graph::{no_files, registry, stage};

/// A workflow whose second stage is there only when `more` says so.
const OPTIONAL_WORKFLOW: &str = r#"
schema: splinter.recipe/v2
name: optional
params: { more: { type: boolean } }
models: { writer: ~ }
stages:
  - { id: made, uses: source.make, with: { count: 1 } }
  - { id: extra, uses: source.make, when: $params.more, with: { count: 2 } }
outputs: { files: $stages.made.files, extra: $stages.extra.files }
"#;

fn load_optional(path: &str) -> Result<String, String> {
    match path {
        "optional.yaml" => Ok(OPTIONAL_WORKFLOW.to_owned()),
        other => Err(format!("{other}: no such file")),
    }
}

#[test]
fn a_stage_may_need_several_conditions_and_an_optional_input_binds_nothing_when_its_stage_is_left_out(
) {
    let recipe = |a: bool, b: bool| {
        format!(
            r#"
schema: splinter.recipe/v2
name: outer
params:
  a: {{ type: boolean, default: {a} }}
  b: {{ type: boolean, default: {b} }}
models: {{ model: "brain:Qwen/Qwen3-4B" }}
stages:
  - {{ id: made, uses: source.make, with: {{ count: 1 }} }}
  - {{ id: conditional, uses: source.make, when: [$params.a, $params.b], with: {{ count: 2 }} }}
  - id: used
    uses: files.use
    inputs: {{ files: $stages.made.files, extra: [$stages.conditional.files] }}
    with: {{ model: model }}
"#
        )
    };
    for (a, b, present) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
    ] {
        let plan = compile(&recipe(a, b), &registry(), &no_files).unwrap();
        assert_eq!(
            plan.stages.iter().any(|s| s.id == "conditional"),
            present,
            "a={a} b={b}"
        );
        let used = stage(&plan.stages, "used");
        assert_eq!(
            used.inputs["extra"].len(),
            usize::from(present),
            "a={a} b={b}"
        );
        assert_eq!(used.depends_on.contains(&"conditional".to_owned()), present);
    }
}

#[test]
fn a_workflow_output_of_a_stage_left_out_is_left_out_and_only_an_optional_input_may_name_it() {
    let recipe = |more: bool, consumed: &str| {
        format!(
            r#"
schema: splinter.recipe/v2
name: outer
models: {{ model: "brain:Qwen/Qwen3-4B" }}
stages:
  - id: inner
    uses: recipe
    with: {{ recipe: optional.yaml, params: {{ more: {more} }}, models: {{ writer: model }} }}
  - {consumed}
"#
        )
    };
    let optional = "{ id: used, uses: files.use, inputs: { files: $stages.inner.files, extra: [$stages.inner.extra] }, with: { model: model } }";
    let kept = compile(&recipe(true, optional), &registry(), &load_optional).unwrap();
    assert_eq!(stage(&kept.stages, "used").inputs["extra"].len(), 1);
    let dropped = compile(&recipe(false, optional), &registry(), &load_optional).unwrap();
    assert!(stage(&dropped.stages, "used").inputs["extra"].is_empty());

    let required = "{ id: used, uses: files.use, inputs: { files: $stages.inner.extra }, with: { model: model } }";
    let problems = compile(&recipe(false, required), &registry(), &load_optional)
        .unwrap_err()
        .0
        .join("\n");
    assert!(
        problems.contains("stage used: files: output extra of stage inner is left out"),
        "{problems}"
    );
}

/// A model role needs a model only when a stage that runs uses it: a judge used only by a stage a false `when:`
/// leaves out may stay unbound, and the same role used by a stage that runs is refused, naming the flag.
#[test]
fn a_role_only_a_left_out_stage_uses_needs_no_model() {
    let recipe = |judged: bool| {
        format!(
            r#"
schema: splinter.recipe/v2
name: outer
params: {{ judged: {{ type: boolean, default: {judged} }} }}
models: {{ model: "brain:Qwen/Qwen3-4B", judge: ~ }}
stages:
  - {{ id: made, uses: source.make, with: {{ count: 1 }} }}
  - {{ id: judged, uses: files.use, when: $params.judged, inputs: {{ files: $stages.made.files }}, with: {{ model: judge }} }}
"#
        )
    };
    let plan = compile(&recipe(false), &registry(), &no_files).unwrap();
    assert!(!plan.stages.iter().any(|s| s.id == "judged"));
    let problems = compile(&recipe(true), &registry(), &no_files)
        .unwrap_err()
        .0;
    assert!(
        problems.contains(
            &"model role judge is not bound: give --model judge=CONNECTION:MODEL".to_owned()
        ),
        "{problems:?}"
    );
}
