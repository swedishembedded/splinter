// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines composed from reusable,
// parameterised workflows instead of copied stage lists, for its clients. If
// your team needs expertise in reproducible machine-learning pipelines, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Workflows: a recipe instantiated as a stage of another, with its
//! parameters, model roles and inputs given by that stage (module docs of
//! [`crate::graph`]). Expansion is the compiler's; this module holds the
//! parameter vocabulary, `$params` substitution and the binding of a
//! workflow's parameters and roles.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use splinter_core::factory::operation::plain_name;

use super::{empty_object, parse, Compiler, Scope, StageSpec};

/// The keys a subrecipe stage's `with:` takes.
const SUBRECIPE_KEYS: [&str; 4] = ["recipe", "params", "models", "agents"];
/// How deep subrecipes may nest; deeper is refused as a likely cycle.
const MAX_NESTING: usize = 16;

/// The type of a recipe parameter's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamType {
    /// A whole number.
    Integer,
    /// Any number.
    Number,
    /// Text.
    String,
    /// `true` or `false`.
    Boolean,
    /// A list.
    Array,
    /// A mapping.
    Object,
}

impl ParamType {
    /// Whether `value` is of this type; null (absent) is of every type.
    #[must_use]
    pub fn admits(self, value: &Value) -> bool {
        match self {
            _ if value.is_null() => true,
            Self::Integer => value.is_i64() || value.is_u64(),
            Self::Number => value.is_number(),
            Self::String => value.is_string(),
            Self::Boolean => value.is_boolean(),
            Self::Array => value.is_array(),
            Self::Object => value.is_object(),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Integer => "an integer",
            Self::Number => "a number",
            Self::String => "a string",
            Self::Boolean => "a boolean",
            Self::Array => "a list",
            Self::Object => "a mapping",
        }
    }
}

/// A parameter of a recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamSpec {
    /// The type of its value.
    #[serde(rename = "type")]
    pub kind: ParamType,
    /// Its value when none is given; `null` means absent. Without one, a
    /// caller must give a value.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub default: Option<Value>,
    /// What it means, for a person.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// A field that is present, even as `null`, is `Some`.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// The prefix of a reference to a parameter.
const PARAM_PREFIX: &str = "$params.";

/// The values of a top-level recipe's parameters: each its default.
pub(super) fn defaults(
    declared: &BTreeMap<String, ParamSpec>,
    problems: &mut Vec<String>,
) -> BTreeMap<String, Value> {
    let mut params = BTreeMap::new();
    for (name, spec) in declared {
        if !plain_name(name) {
            problems.push(format!("parameter {name:?} is not a plain name"));
        }
        match &spec.default {
            Some(value) if spec.kind.admits(value) => {
                params.insert(name.clone(), value.clone());
            }
            Some(value) => problems.push(format!(
                "parameter {name} takes {}, and its default is {value}",
                spec.kind.name()
            )),
            None => problems.push(format!(
                "parameter {name} has no value: a recipe run on its own gives each parameter a default"
            )),
        }
    }
    params
}

impl Compiler<'_> {
    /// Refuses each of `roles`, left `~` and bound by no caller, that a stage
    /// that runs uses. A role needs a model only then: a stage a false
    /// `when:` left out is no longer among the compiled stages.
    pub(super) fn refuse_unbound_roles<'r>(&mut self, roles: impl Iterator<Item = &'r String>) {
        for role in roles {
            if self.stages.iter().any(|stage| stage.models.contains(role)) {
                self.problems.push(format!(
                    "model role {role} is not bound: give --model {role}=CONNECTION:MODEL"
                ));
            }
        }
    }

    /// `value` with every `$params.NAME` replaced by the parameter's value
    /// in `scope`; a parameter that is null leaves out the key or element.
    pub(super) fn substitute(&mut self, id: &str, value: &Value, scope: &Scope<'_>) -> Value {
        self.substituted(id, value, scope).unwrap_or(Value::Null)
    }

    fn substituted(&mut self, id: &str, value: &Value, scope: &Scope<'_>) -> Option<Value> {
        match value {
            Value::String(text) => match text.strip_prefix(PARAM_PREFIX) {
                Some(name) => match scope.params.get(name) {
                    Some(Value::Null) => None,
                    Some(found) => Some(found.clone()),
                    None => {
                        self.problems.push(format!(
                            "stage {id}: {text} is not a parameter of the recipe"
                        ));
                        None
                    }
                },
                None => Some(value.clone()),
            },
            Value::Array(items) => Some(Value::Array(
                items
                    .iter()
                    .filter_map(|item| self.substituted(id, item, scope))
                    .collect(),
            )),
            Value::Object(map) => Some(Value::Object(
                map.iter()
                    .filter_map(|(key, item)| {
                        self.substituted(id, item, scope).map(|v| (key.clone(), v))
                    })
                    .collect(),
            )),
            other => Some(other.clone()),
        }
    }

    /// Whether `stage` is part of the graph, by its `when:`: `true`, `false`
    /// or a boolean parameter, or a list of those, all of which must hold.
    pub(super) fn included(&mut self, id: &str, stage: &StageSpec, scope: &Scope<'_>) -> bool {
        let Some(when) = &stage.when else {
            return true;
        };
        let conditions = match when {
            Value::Array(all) => all.as_slice(),
            one => std::slice::from_ref(one),
        };
        // Every condition is checked, so every wrong one is reported.
        let holds: Vec<bool> = conditions
            .iter()
            .map(|condition| self.holds(id, condition, scope))
            .collect();
        holds.into_iter().all(|holds| holds)
    }

    fn holds(&mut self, id: &str, when: &Value, scope: &Scope<'_>) -> bool {
        match self.substitute(id, when, scope) {
            Value::Bool(included) => included,
            _ if when.as_str().is_some_and(|w| w.starts_with(PARAM_PREFIX)) => {
                self.problems.push(format!(
                    "stage {id}: `when:` names {when}, which is not a boolean"
                ));
                true
            }
            _ => {
                self.problems.push(format!(
                    "stage {id}: `when:` is true, false or a boolean parameter, or a list of them, not {when}"
                ));
                true
            }
        }
    }

    /// The references `binding` names, a parameter (`$params.NAME`, a
    /// reference or a list of them) standing for those it holds.
    pub(super) fn references(
        &mut self,
        id: &str,
        binding: &super::Binding,
        scope: &Scope<'_>,
    ) -> Vec<String> {
        let mut found = Vec::new();
        for text in binding.references() {
            if !text.starts_with(PARAM_PREFIX) {
                found.push(text.to_owned());
                continue;
            }
            match self.substitute(id, &Value::from(text), scope) {
                Value::String(one) => found.push(one),
                Value::Array(many) if many.iter().all(Value::is_string) => found.extend(
                    many.into_iter()
                        .filter_map(|v| v.as_str().map(str::to_owned)),
                ),
                Value::Null => {}
                other => self.problems.push(format!(
                    "stage {id}: {text} is bound to an input, and its value {other} is not references"
                )),
            }
        }
        found
    }

    /// The values of a workflow's `declared` parameters from those `given`
    /// by the stage `id`, defaults filling in.
    pub(super) fn instantiate(
        &mut self,
        id: &str,
        declared: &BTreeMap<String, ParamSpec>,
        given: &Value,
    ) -> BTreeMap<String, Value> {
        let Some(given) = given.as_object() else {
            self.problems.push(format!(
                "stage {id}: `params:` gives the workflow's parameters by name"
            ));
            return BTreeMap::new();
        };
        for name in given.keys() {
            if !declared.contains_key(name) {
                self.problems
                    .push(format!("stage {id}: the workflow has no parameter {name}"));
            }
        }
        let mut values = BTreeMap::new();
        for (name, spec) in declared {
            let value = match (given.get(name), &spec.default) {
                (Some(value), _) => value.clone(),
                (None, Some(default)) => default.clone(),
                (None, None) => {
                    self.problems.push(format!(
                        "stage {id}: the workflow's parameter {name} is not given"
                    ));
                    continue;
                }
            };
            if !spec.kind.admits(&value) {
                self.problems.push(format!(
                    "stage {id}: the workflow's parameter {name} takes {}, not {value}",
                    spec.kind.name()
                ));
            }
            values.insert(name.clone(), value);
        }
        values
    }

    pub(super) fn subrecipe(
        &mut self,
        id: &str,
        stage: &StageSpec,
        scope: &Scope<'_>,
        depth: usize,
    ) {
        if depth >= MAX_NESTING {
            self.problems.push(format!(
                "stage {id}: subrecipes nest deeper than {MAX_NESTING}; is one including itself?"
            ));
            return;
        }
        let with = self.substitute(id, &stage.params, scope);
        if let Some(extra) = with
            .as_object()
            .and_then(|m| m.keys().find(|k| !SUBRECIPE_KEYS.contains(&k.as_str())))
        {
            self.problems.push(format!(
                "stage {id}: a subrecipe stage takes only {}, not {extra:?}",
                SUBRECIPE_KEYS.join(", ")
            ));
        }
        if stage.foreach.is_some()
            || stage.concurrency.is_some()
            || stage.tolerate_failed_items.is_some()
            || !stage.after.is_empty()
        {
            self.problems.push(format!(
                "stage {id}: a subrecipe runs once; foreach, concurrency, tolerate_failed_items and after belong on its stages"
            ));
        }
        let Some(path) = with.get("recipe").and_then(Value::as_str) else {
            self.problems.push(format!(
                "stage {id}: a subrecipe stage names `with: {{ recipe: PATH }}`"
            ));
            return;
        };
        let inner = match crate::stdlib::load(path, self.load)
            .and_then(|text| parse(&text).map_err(|e| e.0.join("; ")))
        {
            Ok(inner) => inner,
            Err(why) => {
                self.problems.push(format!("stage {id}: {path}: {why}"));
                return;
            }
        };
        let mut inputs = BTreeMap::new();
        for (name, spec) in &inner.inputs {
            let Some(binding) = stage.inputs.get(name) else {
                self.problems.push(format!(
                    "stage {id}: the subrecipe's input {name} is not bound"
                ));
                continue;
            };
            let mut sources = Vec::new();
            for text in &self.references(id, binding, scope) {
                match self.resolve(text, scope) {
                    Ok(resolved) => sources.extend(resolved),
                    Err(why) => self.problems.push(format!("stage {id}: {name}: {why}")),
                }
            }
            for source in &sources {
                match self.kind_of(source) {
                    Ok(kind) if kind != spec.kind => self.problems.push(format!(
                        "stage {id}: the subrecipe's input {name} takes {:?}, and it is bound to {kind:?}",
                        spec.kind
                    )),
                    Ok(_) => {}
                    Err(why) => self.problems.push(format!("stage {id}: {name}: {why}")),
                }
            }
            inputs.insert(name.clone(), sources);
        }
        for name in stage.inputs.keys() {
            if !inner.inputs.contains_key(name) {
                self.problems
                    .push(format!("stage {id}: the subrecipe has no input {name}"));
            }
        }
        // A role the stage does not map is the outer role of the same name.
        let bound = with.get("models").cloned().unwrap_or_else(empty_object);
        let mut models = BTreeMap::new();
        match bound.as_object() {
            Some(map) => {
                for (role, outer) in map {
                    if !inner.models.contains_key(role) {
                        self.problems
                            .push(format!("stage {id}: the workflow has no model role {role}"));
                    }
                    if !outer.is_string() {
                        self.problems.push(format!(
                            "stage {id}: role {role} is bound to {outer}, not to a role name"
                        ));
                    }
                }
            }
            None => self.problems.push(format!(
                "stage {id}: `models:` maps the workflow's roles to the recipe's"
            )),
        }
        for role in inner.models.keys() {
            let named = bound.get(role).and_then(Value::as_str);
            let outer = named.unwrap_or(role);
            match scope.models.get(outer) {
                Some(top) => {
                    models.insert(role.clone(), top.clone());
                }
                None => {
                    self.problems.push(if named.is_some() {
                        format!("stage {id}: role {role} is bound to {outer}, which is not in the recipe's `models:`")
                    } else {
                        format!("stage {id}: the subrecipe's model role {role} is not in the recipe's `models:`")
                    });
                    // Refused once, here: the workflow's stages that use it
                    // compile against the name as given.
                    models.insert(role.clone(), outer.to_owned());
                }
            }
        }
        let agents = self.bind_profiles(id, &inner.agents, with.get("agents"), scope);
        let given = with.get("params").cloned().unwrap_or_else(empty_object);
        let params = self.instantiate(id, &inner.params, &given);
        let inner_scope = Scope {
            prefix: format!("{id}."),
            inputs,
            models: &models,
            params,
            agents,
        };
        self.expand(&inner, &inner_scope, depth + 1);
        let mut ports = BTreeMap::new();
        for (name, text) in &inner.outputs {
            match self.resolve(text, &inner_scope).map(|mut s| s.pop()) {
                // An output of a stage left out is left out with it, as a
                // top-level recipe's is; only an optional input may name it.
                Ok(Some(source)) if self.left_out_source(&source) => {
                    self.dropped.insert((id.to_owned(), name.clone()));
                }
                Ok(Some(source)) => {
                    match self.kind_of(&source) {
                        Ok(kind) => {
                            ports.insert(name.clone(), kind);
                        }
                        Err(why) => self
                            .problems
                            .push(format!("stage {id}: output {name}: {why}")),
                    }
                    self.aliases.insert((id.to_owned(), name.clone()), source);
                }
                Ok(None) => {}
                Err(why) => self
                    .problems
                    .push(format!("stage {id}: output {name}: {why}")),
            }
        }
        self.ports.insert(id.to_owned(), ports);
    }
}

/// `params` with every role it names replaced by the top recipe's role of
/// the scope (a subrecipe's roles are the outer recipe's).
pub(super) fn rename_roles(params: &Value, roles: &[String], scope: &Scope<'_>) -> Value {
    let mut out = params.clone();
    if let Value::Object(map) = &mut out {
        for value in map.values_mut() {
            if let Some(role) = value.as_str() {
                if roles.iter().any(|r| r == role) {
                    if let Some(top) = scope.models.get(role) {
                        *value = Value::from(top.clone());
                    }
                }
            }
        }
    }
    out
}
