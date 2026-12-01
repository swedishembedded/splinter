// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The v2 recipe compiler against a registry of two test operations: a
//! branching graph compiles into stages each after what it consumes; every
//! problem of a recipe is reported at once; a subrecipe is expanded into the
//! graph under its stage's id, given its parameters, roles and inputs by the
//! stage; `foreach` binds `$item` to the collection's kind.

use serde::Deserialize;
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_factory::execute::{Call, Execute, Outcome};
use splinter_factory::graph::{compile, CompiledStage, Source};
use splinter_factory::registry::{OperationSpec, Registry};

fn port(name: &str, kind: ArtifactKind, many: bool, optional: bool) -> Port {
    Port {
        name: name.into(),
        kind,
        many,
        optional,
    }
}

fn descriptor(name: &str, inputs: Vec<Port>, outputs: Vec<Port>) -> OperationDescriptor {
    OperationDescriptor {
        schema: OPERATION_SCHEMA.into(),
        name: name.into(),
        revision: 1,
        summary: name.into(),
        inputs,
        outputs,
        parameters: json!({ "type": "object", "additionalProperties": false }),
        reproducibility: Reproducibility::Deterministic,
        isolation: Isolation::Any,
    }
}

/// Makes files from nothing.
struct Make;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct MakeParams {
    count: u32,
    #[serde(default)]
    label: Option<String>,
}

impl OperationSpec for Make {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            "source.make",
            vec![],
            vec![port("files", ArtifactKind::Files, false, false)],
        )
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        serde_json::from_value::<MakeParams>(params.clone())
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

/// Makes a dataset of files, with a model.
struct Use;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UseParams {
    model: String,
}

impl OperationSpec for Use {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            "files.use",
            vec![
                port("files", ArtifactKind::Files, false, false),
                port("extra", ArtifactKind::Files, true, true),
            ],
            vec![port("dataset", ArtifactKind::Dataset, false, false)],
        )
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        serde_json::from_value::<UseParams>(params.clone())
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    fn model_roles(&self, params: &Value) -> Vec<String> {
        serde_json::from_value::<UseParams>(params.clone())
            .map(|p| vec![p.model])
            .unwrap_or_default()
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// `files.use` computes (so it may run once per item); compiling never
/// runs it.
impl Execute for Use {
    fn implementation(&self) -> String {
        "test".into()
    }
    fn execute(&self, _: &Call<'_>) -> Result<Outcome, String> {
        Err("compiled, never run".into())
    }
}

/// Decides a release from nothing.
struct Decide;

impl OperationSpec for Decide {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            "test.release",
            vec![],
            vec![port("release", ArtifactKind::Release, false, false)],
        )
    }
    fn check(&self, _: &Value) -> Result<(), String> {
        Ok(())
    }
}

pub(crate) fn registry() -> Registry {
    Registry::default().with(Make).with(Use).with(Decide)
}

pub(crate) fn no_files(path: &str) -> Result<String, String> {
    Err(format!("{path}: no such file"))
}

#[test]
fn a_branching_graph_compiles_each_stage_after_what_it_consumes() {
    let recipe = r#"
schema: splinter.recipe/v2
name: branching
inputs: { docs: { kind: files, path: books } }
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: made, uses: source.make, with: { count: 3 } }
  - { id: left, uses: files.use, inputs: { files: $inputs.docs }, with: { model: student } }
  - id: right
    uses: files.use
    inputs: { files: $stages.made.files, extra: [$inputs.docs, $stages.made.files] }
    with: { model: student }
outputs: { left: $stages.left.dataset, right: $stages.right.dataset }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    let ids: Vec<&str> = plan.stages.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["made", "left", "right"]);
    let right = &plan.stages[2];
    assert_eq!(right.depends_on, ["made"]);
    assert_eq!(right.inputs["extra"].len(), 2);
    assert_eq!(right.params["model"], "student");
    assert_eq!(
        plan.outputs["right"],
        Source::Stage {
            stage: "right".into(),
            port: "dataset".into()
        }
    );
}

#[test]
fn every_problem_of_a_recipe_is_reported_at_once() {
    let recipe = r#"
schema: splinter.recipe/v2
name: broken
inputs: { docs: { kind: files, path: books } }
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: made, uses: source.make, with: { count: 3, colour: red } }
  - { id: made, uses: source.make, with: { count: 1 } }
  - { id: Bad, uses: source.make, with: { count: 1 } }
  - { id: nope, uses: no.such }
  - { id: early, uses: files.use, inputs: { files: $stages.late.dataset }, with: { model: student } }
  - { id: typed, uses: files.use, inputs: { files: $stages.early.dataset }, with: { model: teacher } }
  - { id: unbound, uses: files.use, inputs: { extras: $inputs.docs }, with: { model: student } }
  - { id: item, uses: files.use, inputs: { files: $item }, with: { model: student } }
  - { id: late, uses: files.use, inputs: { files: $inputs.docs }, with: { model: student } }
"#;
    let problems = compile(recipe, &registry(), &no_files)
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "stage made: unknown field `colour`",
        "stage made is declared twice",
        "stage id \"Bad\" is not a plain name",
        "no operation \"no.such\"",
        "stage late is not above this one",
        "input files takes Files, and it is bound to Dataset",
        "model role teacher is not in `models:`",
        "files.use has no input extras",
        "stage unbound: input files is not bound",
        "$item is only for a stage with `foreach`",
    ] {
        assert!(
            problems.contains(expected),
            "{expected:?} missing from:\n{problems}"
        );
    }
}

#[test]
fn a_subrecipe_is_expanded_under_its_stage_and_its_outputs_are_the_stages() {
    let fragment = r#"
schema: splinter.recipe/v2
name: fragment
inputs: { files: { kind: files, path: unused } }
models: { model: "brain:unused" }
stages:
  - { id: used, uses: files.use, inputs: { files: $inputs.files }, with: { model: model } }
outputs: { dataset: $stages.used.dataset }
"#;
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
models: { model: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: made, uses: source.make, with: { count: 1 } }
  - { id: book, uses: recipe, inputs: { files: $stages.made.files }, with: { recipe: fragments/a.yaml } }
  - { id: after, uses: files.use, inputs: { files: $stages.made.files, extra: [] }, with: { model: model } }
outputs: { dataset: $stages.book.dataset }
"#;
    let load = |path: &str| match path {
        "fragments/a.yaml" => Ok(fragment.to_owned()),
        other => Err(format!("{other}: no such file")),
    };
    let plan = compile(recipe, &registry(), &load).unwrap();
    let ids: Vec<&str> = plan.stages.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["made", "book.used", "after"]);
    assert_eq!(
        plan.stages[1].inputs["files"],
        [Source::Stage {
            stage: "made".into(),
            port: "files".into()
        }]
    );
    assert_eq!(
        plan.outputs["dataset"],
        Source::Stage {
            stage: "book.used".into(),
            port: "dataset".into()
        }
    );

    // A subrecipe that includes itself is refused, not expanded forever.
    let looping = r#"
schema: splinter.recipe/v2
name: loop
stages:
  - { id: again, uses: recipe, with: { recipe: loop.yaml } }
"#;
    let load = |_: &str| Ok(looping.to_owned());
    let problems = compile(looping, &registry(), &load)
        .unwrap_err()
        .0
        .join("\n");
    assert!(problems.contains("nest deeper"), "{problems}");
}

#[test]
fn foreach_binds_item_to_the_kind_of_its_collection() {
    let recipe = r#"
schema: splinter.recipe/v2
name: each
models: { m: "brain:x" }
stages:
  - { id: made, uses: source.make, with: { count: 9 } }
  - { id: each, uses: files.use, foreach: $stages.made.files, inputs: { files: $item }, with: { model: m } }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    assert_eq!(
        plan.stages[1].foreach,
        Some(Source::Stage {
            stage: "made".into(),
            port: "files".into()
        })
    );
    assert_eq!(plan.stages[1].inputs["files"], [Source::Item]);
    assert_eq!(plan.stages[1].depends_on, ["made"]);
}

#[test]
fn a_file_of_another_schema_is_named_as_what_it_is() {
    let refused = compile(
        "schema: splinter.factory/v1\nname: x\n",
        &registry(),
        &no_files,
    )
    .unwrap_err()
    .0
    .join("\n");
    assert!(
        refused.contains("splinter.factory/v1 file, not a recipe"),
        "{refused}"
    );
}

#[test]
fn the_task_repositorys_recipes_compile_against_the_built_in_operations() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/it/fixtures/v2");
    let registry = splinter_factory::ops::registry();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let text = std::fs::read_to_string(&path).unwrap();
        let plan = compile(&text, &registry, &no_files)
            .unwrap_or_else(|e| panic!("{}: {}", path.display(), e.0.join("\n")));
        assert!(
            plan.stages.iter().all(|s| s.operation != "recipe"),
            "{}",
            path.display()
        );
    }
    // Every built-in contract is well formed.
    for name in registry.names() {
        let descriptor = registry.get(name).unwrap().descriptor();
        assert!(
            descriptor.problems().is_empty(),
            "{name}: {:?}",
            descriptor.problems()
        );
    }
}

/// A workflow: parameters with and without defaults, a role of its own and an
/// input its caller binds.
const WORKFLOW: &str = r#"
schema: splinter.recipe/v2
name: workflow
params:
  count: { type: integer }
  label: { type: string, default: null }
inputs: { extra: { kind: files } }
models: { writer: "brain:unused" }
stages:
  - { id: made, uses: source.make, with: { count: $params.count, label: $params.label } }
  - { id: used, uses: files.use, inputs: { files: $stages.made.files, extra: $inputs.extra }, with: { model: writer } }
outputs: { dataset: $stages.used.dataset }
"#;

fn load_workflow(path: &str) -> Result<String, String> {
    match path {
        "workflow.yaml" => Ok(WORKFLOW.to_owned()),
        other => Err(format!("{other}: no such file")),
    }
}

pub(crate) fn stage<'p>(stages: &'p [CompiledStage], id: &str) -> &'p CompiledStage {
    stages.iter().find(|s| s.id == id).unwrap()
}

#[test]
fn a_workflow_is_instantiated_with_its_callers_parameters_roles_and_inputs() {
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
params:
  seed: { type: integer, default: 7 }
models: { student: "brain:Qwen/Qwen3-4B", teacher: "brain:Qwen/Qwen3-8B" }
stages:
  - { id: base, uses: source.make, with: { count: $params.seed } }
  - id: one
    uses: recipe
    inputs: { extra: [$stages.base.files] }
    with: { recipe: workflow.yaml, params: { count: 3, label: first }, models: { writer: student } }
  - id: two
    uses: recipe
    inputs: { extra: [$stages.base.files, $stages.one.made.files] }
    with: { recipe: workflow.yaml, params: { count: 4 }, models: { writer: teacher } }
"#;
    let plan = compile(recipe, &registry(), &load_workflow).unwrap();
    // A top-level parameter takes its default.
    assert_eq!(stage(&plan.stages, "base").params, json!({ "count": 7 }));
    // Each instance has its own values; a parameter that is null leaves its
    // key out, as if the stage never named it.
    assert_eq!(
        stage(&plan.stages, "one.made").params,
        json!({ "count": 3, "label": "first" })
    );
    assert_eq!(
        stage(&plan.stages, "two.made").params,
        json!({ "count": 4 })
    );
    // The workflow's role is the role its caller binds it to.
    assert_eq!(stage(&plan.stages, "one.used").params["model"], "student");
    assert_eq!(stage(&plan.stages, "two.used").params["model"], "teacher");
    // An input without a path is the caller's to bind, with any number of
    // sources for a port that takes several.
    assert_eq!(stage(&plan.stages, "two.used").inputs["extra"].len(), 2);
}

#[test]
fn every_parameter_problem_is_reported_at_once() {
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
params:
  open: { type: integer }
inputs: { loose: { kind: files } }
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: base, uses: source.make, with: { count: $params.missing } }
  - id: one
    uses: recipe
    inputs: { extra: [$stages.base.files] }
    with: { recipe: workflow.yaml, params: { label: 5, unknown: 1 }, models: { writer: nobody } }
"#;
    let problems = compile(recipe, &registry(), &load_workflow)
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "parameter open has no value",
        "$params.missing is not a parameter",
        "the workflow's parameter count is not given",
        "parameter label takes a string",
        "the workflow has no parameter unknown",
        "role writer is bound to nobody, which is not in the recipe's `models:`",
    ] {
        assert!(problems.contains(expected), "{expected:?} in:\n{problems}");
    }
}

#[test]
fn a_stage_takes_the_settings_of_the_agent_profile_it_names() {
    let workflow = r#"
schema: splinter.recipe/v2
name: workflow
agents: { worker: ~ }
stages:
  - { id: made, uses: source.make, with: { profile: worker, count: 2 } }
"#;
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
agents:
  plain: { label: plain }
  fancy: { label: fancy }
stages:
  - { id: base, uses: source.make, with: { profile: plain, count: 1 } }
  - { id: one, uses: recipe, with: { recipe: workflow.yaml, agents: { worker: fancy } } }
"#;
    let load = |path: &str| match path {
        "workflow.yaml" => Ok(workflow.to_owned()),
        other => Err(format!("{other}: no such file")),
    };
    let plan = compile(recipe, &registry(), &load).unwrap();
    assert_eq!(
        stage(&plan.stages, "base").params,
        json!({ "count": 1, "label": "plain" })
    );
    assert_eq!(
        stage(&plan.stages, "one.made").params,
        json!({ "count": 2, "label": "fancy" })
    );

    let refused = r#"
schema: splinter.recipe/v2
name: outer
models: { student: "brain:Qwen/Qwen3-4B" }
agents:
  plain: { label: plain }
  chosen: { model: student }
stages:
  - { id: twice, uses: source.make, with: { profile: plain, count: 1, label: again } }
  - { id: missing, uses: source.make, with: { profile: nobody, count: 1 } }
  - { id: unbound, uses: recipe, with: { recipe: workflow.yaml, agents: { worker: nobody } } }
"#;
    let problems = compile(refused, &registry(), &load)
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "stage twice: label is given by profile plain and by the stage",
        "stage missing: no agent profile nobody",
        "profile chosen names a model",
        "stage unbound: profile worker is bound to nobody, which is not in the recipe's `agents:`",
    ] {
        assert!(problems.contains(expected), "{expected:?} in:\n{problems}");
    }
}

#[test]
fn a_standard_workflow_is_named_by_its_version_and_leaves_its_roles_to_its_caller() {
    for (name, text) in splinter_factory::stdlib::WORKFLOWS {
        let recipe = splinter_factory::graph::parse(text).unwrap();
        let (plain, version) = name.split_once('@').unwrap();
        assert_eq!(recipe.name, plain, "{name}");
        assert!(version.parse::<u32>().is_ok(), "{name}");
        assert!(recipe.summary.is_some(), "{name} says what it does");
        assert!(
            recipe.models.values().all(Option::is_none)
                && recipe.agents.values().all(Option::is_none)
                && recipe.inputs.values().all(|i| i.path.is_none()),
            "{name}: a standard workflow binds no model, profile or path of its own"
        );
    }
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
stages:
  - { id: one, uses: recipe, with: { recipe: "std:no.such@1" } }
"#;
    let problems = compile(recipe, &registry(), &no_files)
        .unwrap_err()
        .0
        .join("\n");
    assert!(
        problems.contains("no standard workflow no.such@1") && problems.contains("there are:"),
        "{problems}"
    );
    // A role left to the caller is refused at the top, where no caller binds it.
    let unbound = r#"
schema: splinter.recipe/v2
name: outer
models: { student: ~ }
stages: []
"#;
    let problems = compile(unbound, &registry(), &no_files)
        .unwrap_err()
        .0
        .join("\n");
    assert!(
        problems.contains("model role student has no model"),
        "{problems}"
    );
}

/// A value of `kind` for a required parameter: compiling checks shapes, not
/// files, so any path will do.
fn sample(kind: splinter_factory::graph::ParamType) -> Value {
    use splinter_factory::graph::ParamType;
    match kind {
        ParamType::Integer | ParamType::Number => json!(1),
        ParamType::String => json!("some/file.yaml"),
        ParamType::Boolean => json!(true),
        ParamType::Array => json!([]),
        ParamType::Object => json!({}),
    }
}

/// A workflow of the shape an authoring workflow has: sections in, a
/// collection of tasks out.
const GIVEN_WORKFLOW: &str = r#"
schema: splinter.recipe/v2
name: given
inputs: { sections: { kind: files } }
stages:
  - { id: made, uses: source.ingest, inputs: { documents: $inputs.sections } }
outputs: { tasks: $stages.made.sections }
"#;

#[test]
fn every_standard_workflow_compiles_against_the_built_in_operations() {
    let registry = splinter_factory::ops::registry();
    for (name, text) in splinter_factory::stdlib::WORKFLOWS {
        let workflow = splinter_factory::graph::parse(text).unwrap();
        let params: serde_json::Map<String, Value> = workflow
            .params
            .iter()
            .filter(|(_, spec)| spec.default.is_none())
            .map(|(param, spec)| (param.clone(), sample(spec.kind)))
            .collect();
        let inputs: serde_json::Map<String, Value> = workflow
            .inputs
            .keys()
            .map(|input| (input.clone(), json!(format!("$inputs.{input}"))))
            .collect();
        let outer = json!({
            "schema": "splinter.recipe/v2",
            "name": "outer",
            "inputs": workflow.inputs.iter().map(|(input, decl)| {
                (input.clone(), json!({ "kind": decl.kind, "path": "some/input" }))
            }).collect::<serde_json::Map<_, _>>(),
            "models": workflow.models.keys().map(|role| {
                (role.clone(), json!("brain:some/model"))
            }).collect::<serde_json::Map<_, _>>(),
            "agents": workflow.agents.keys().map(|profile| {
                (profile.clone(), json!({ "agent": "sven" }))
            }).collect::<serde_json::Map<_, _>>(),
            "stages": [{
                "id": "it", "uses": "recipe", "inputs": inputs,
                "with": { "recipe": format!("std:{name}"), "params": params },
            }],
        });
        let text = serde_json::to_string(&outer).unwrap();
        // A workflow a standard one is given (an authoring workflow) is any
        // workflow of the right shape.
        let given = |_: &str| Ok(GIVEN_WORKFLOW.to_owned());
        compile(&text, &registry, &given)
            .unwrap_or_else(|e| panic!("std:{name}: {}", e.0.join("\n")));
    }
}

#[test]
fn a_parameter_may_name_the_products_an_input_is_bound_to() {
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
params:
  extra: { type: array, default: [$stages.a.files, $stages.b.files] }
  only: { type: string, default: $stages.a.files }
models: { model: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: a, uses: source.make, with: { count: 1 } }
  - { id: b, uses: source.make, with: { count: 2 } }
  - { id: used, uses: files.use, inputs: { files: $params.only, extra: $params.extra }, with: { model: model } }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    let used = stage(&plan.stages, "used");
    assert_eq!(used.inputs["extra"].len(), 2);
    assert_eq!(used.depends_on, ["a", "b"]);
}

#[test]
fn a_stage_is_left_out_when_its_condition_is_false() {
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
params:
  extra: { type: boolean, default: false }
  other: { type: boolean, default: true }
stages:
  - { id: base, uses: source.make, with: { count: 1 } }
  - { id: more, uses: source.make, when: $params.extra, with: { count: 2 } }
  - { id: kept, uses: source.make, when: $params.other, with: { count: 3 } }
outputs: { more: $stages.more.files, kept: $stages.kept.files }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    let ids: Vec<&str> = plan.stages.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["base", "kept"]);
    // An output of a stage left out is left out with it.
    assert!(plan.outputs.contains_key("kept") && !plan.outputs.contains_key("more"));

    let refused = r#"
schema: splinter.recipe/v2
name: outer
params: { extra: { type: boolean, default: false } }
models: { model: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: more, uses: source.make, when: $params.extra, with: { count: 2 } }
  - { id: used, uses: files.use, inputs: { files: $stages.more.files }, with: { model: model } }
  - { id: odd, uses: source.make, when: sometimes, with: { count: 2 } }
"#;
    let problems = compile(refused, &registry(), &no_files)
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "stage used: files: stage more is left out (its `when:` is false)",
        "stage odd: `when:` is true, false or a boolean parameter, or a list of them, not \"sometimes\"",
    ] {
        assert!(problems.contains(expected), "{expected:?} in:\n{problems}");
    }
}

#[test]
fn a_workflow_input_may_be_bound_to_an_input_of_the_recipe() {
    let fragment = r#"
schema: splinter.recipe/v2
name: fragment
inputs: { docs: { kind: files } }
models: { model: ~ }
stages:
  - { id: used, uses: files.use, inputs: { files: $inputs.docs }, with: { model: model } }
"#;
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
inputs: { notes: { kind: files, path: notes } }
models: { model: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: book, uses: recipe, inputs: { docs: $inputs.notes }, with: { recipe: fragment.yaml } }
"#;
    let load = |_: &str| Ok(fragment.to_owned());
    let plan = compile(recipe, &registry(), &load).unwrap();
    assert_eq!(
        stage(&plan.stages, "book.used").inputs["files"],
        [Source::Input("notes".into())]
    );
}

#[test]
fn a_champion_of_this_run_is_the_release_of_a_stage_above_the_stages_using_it() {
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
models: { model: "brain:Qwen/Qwen3-4B", champion: "champion:.#decided" }
stages:
  - { id: made, uses: source.make, with: { count: 1 } }
  - { id: decided, uses: test.release }
  - { id: used, uses: files.use, inputs: { files: $stages.made.files }, with: { model: champion } }
"#;
    let plan = compile(recipe, &registry(), &no_files).unwrap();
    let used = stage(&plan.stages, "used");
    assert_eq!(used.models, ["champion"]);
    // The stage waits for the release it is served from.
    assert_eq!(used.depends_on, ["decided", "made"]);

    let refused = r#"
schema: splinter.recipe/v2
name: outer
models: { early: "champion:.#decided", wrong: "champion:.#made" }
stages:
  - { id: made, uses: source.make, with: { count: 1 } }
  - { id: before, uses: files.use, inputs: { files: $stages.made.files }, with: { model: early } }
  - { id: decided, uses: test.release }
  - { id: odd, uses: files.use, inputs: { files: $stages.made.files }, with: { model: wrong } }
"#;
    let problems = compile(refused, &registry(), &no_files)
        .unwrap_err()
        .0
        .join("\n");
    for expected in [
        "stage before: model early is the champion of stage decided, which is not above it",
        "stage odd: model wrong is the champion of stage made, which makes no release",
    ] {
        assert!(problems.contains(expected), "{expected:?} in:\n{problems}");
    }
}

#[test]
fn an_unbound_workflow_role_is_refused_once() {
    let recipe = r#"
schema: splinter.recipe/v2
name: outer
models: { student: "brain:Qwen/Qwen3-4B" }
stages:
  - { id: base, uses: source.make, with: { count: 1 } }
  - id: one
    uses: recipe
    inputs: { extra: [$stages.base.files] }
    with: { recipe: workflow.yaml, params: { count: 3 } }
"#;
    let problems = compile(recipe, &registry(), &load_workflow).unwrap_err().0;
    assert_eq!(
        problems,
        ["stage one: the subrecipe's model role writer is not in the recipe's `models:`"]
    );
}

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
}
