// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment launchers that ask a person for
// exactly what a pipeline leaves open, with its type and meaning, for its
// clients. If your team needs expertise in operator interfaces for
// machine-learning pipelines, you can procure our services by sending an
// email to info@swedishembedded.com.

//! What a recipe leaves to the person who runs it, as fields of a form:
//! each input without a path, each model role and each parameter, with its
//! type, its default, whether it must be given, what it means and, for a
//! parameter a stage passes to its operation, the values the operation
//! allows (from the operation's parameter schema in the registry).
//!
//! The form only describes; [`crate::bindings::apply`] is still the one
//! check of what is bound.

use serde::Serialize;
use serde_json::Value;

use crate::bindings::is_seed;
use crate::graph;
use crate::recipe::RecipeError;
use crate::registry::Registry;

/// Which part of a bindings document a field is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldKind {
    /// An input bound to host paths (`inputs:`).
    Input,
    /// A model role (`models:`).
    Model,
    /// A parameter (`params:`).
    Param,
}

impl FieldKind {
    /// The bindings document's section for it.
    #[must_use]
    pub fn section(self) -> &'static str {
        match self {
            FieldKind::Input => "inputs",
            FieldKind::Model => "models",
            FieldKind::Param => "params",
        }
    }
}

/// One thing a recipe leaves to its runner.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BindingField {
    /// Its section.
    pub kind: FieldKind,
    /// Its name in the recipe.
    pub name: String,
    /// What it takes: a parameter's type as a recipe writes it
    /// (`integer`), an input's kind, or `model`.
    pub type_name: String,
    /// The recipe's value when nothing is bound.
    pub default: Option<Value>,
    /// Whether the run is refused until it is bound.
    pub required: bool,
    /// What it means, for a person: the recipe's description, else the
    /// operation's description of the parameter it is passed to.
    pub description: Option<String>,
    /// The only values allowed, when the operation it is passed to states
    /// them.
    pub allowed: Vec<Value>,
    /// Where it is used: `stage.parameter` for each stage that passes it on.
    pub used_by: Vec<String>,
}

/// The reference a stage writes to parameter `name`.
fn reference(name: &str) -> String {
    format!("$params.{name}")
}

/// The fields of `recipe_text`, in document order (inputs, models,
/// parameters), each parameter described by the registry's schema of every
/// stage parameter it is passed to.
///
/// # Errors
/// The text is not a v2 recipe.
pub fn form(recipe_text: &str, registry: &Registry) -> Result<Vec<BindingField>, RecipeError> {
    let recipe = graph::parse(recipe_text)?;
    let mut fields = Vec::new();
    for (name, decl) in &recipe.inputs {
        if decl.path.is_some() {
            continue;
        }
        fields.push(BindingField {
            kind: FieldKind::Input,
            name: name.clone(),
            type_name: serde_json::to_value(decl.kind)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_else(|| "files".to_owned()),
            default: None,
            required: true,
            description: decl.description.clone(),
            allowed: Vec::new(),
            used_by: Vec::new(),
        });
    }
    for (role, model) in &recipe.models {
        fields.push(BindingField {
            kind: FieldKind::Model,
            name: role.clone(),
            type_name: "model".to_owned(),
            default: model.as_ref().map(|m| Value::String(m.to_string())),
            required: false,
            description: None,
            allowed: Vec::new(),
            used_by: Vec::new(),
        });
    }
    for (name, spec) in &recipe.params {
        // A seed left unstated is drawn when the run starts
        // ([`crate::bindings::Bindings::draw_seeds`]), never required.
        let drawn = is_seed(name, spec.kind) && spec.default.is_none();
        let mut field = BindingField {
            kind: FieldKind::Param,
            name: name.clone(),
            type_name: serde_json::to_value(spec.kind)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default(),
            default: spec.default.clone().filter(|v| !v.is_null()),
            required: spec.default.is_none() && !drawn,
            description: spec
                .description
                .clone()
                .or_else(|| drawn.then(|| "drawn and recorded when not given".to_owned())),
            allowed: Vec::new(),
            used_by: Vec::new(),
        };
        let wanted = Value::String(reference(name));
        for stage in &recipe.stages {
            let Some(with) = stage.params.as_object() else {
                continue;
            };
            for (parameter, value) in with {
                if *value != wanted {
                    continue;
                }
                field.used_by.push(format!("{}.{parameter}", stage.id));
                let schema = registry
                    .get(&stage.uses)
                    .map(|op| op.descriptor().parameters)
                    .and_then(|p| p.get("properties")?.get(parameter).cloned());
                if let Some(schema) = schema {
                    describe(&mut field, &schema);
                }
            }
        }
        fields.push(field);
    }
    Ok(fields)
}

/// `field` given what the property `schema` states that the recipe does
/// not: a description, and the values it allows.
fn describe(field: &mut BindingField, schema: &Value) {
    if field.description.is_none() {
        field.description = schema
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    if field.allowed.is_empty() {
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            field.allowed.clone_from(values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_open_input_role_and_parameter_is_a_field_described_by_its_operation() {
        let recipe = r"schema: splinter.recipe/v2
name: r
params:
  attempts: { type: integer, default: 2 }
  seed: { type: integer, description: drawn when absent }
inputs:
  docs: { kind: files, description: the documents }
  course: { kind: files, path: c.yaml }
models: { student: ~ }
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: e.yaml, attempts: $params.attempts, seed: $params.seed }
";
        let fields = form(recipe, &crate::builtins::registry()).unwrap();
        let names: Vec<(FieldKind, &str)> =
            fields.iter().map(|f| (f.kind, f.name.as_str())).collect();
        assert_eq!(
            names,
            [
                (FieldKind::Input, "docs"),
                (FieldKind::Model, "student"),
                (FieldKind::Param, "attempts"),
                (FieldKind::Param, "seed"),
            ],
            "an input with a repository path is not left to the runner"
        );
        let attempts = &fields[2];
        assert_eq!(attempts.default, Some(Value::from(2)));
        assert_eq!(attempts.type_name, "integer");
        assert!(!attempts.required);
        assert_eq!(attempts.used_by, ["local.attempts"]);
        assert!(
            attempts.description.is_some(),
            "the operation's schema describes it"
        );
        assert!(!fields[3].required, "a seed left unstated is drawn");
        assert_eq!(fields[3].description.as_deref(), Some("drawn when absent"));
        assert!(fields[0].required);
    }
}
