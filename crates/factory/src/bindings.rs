// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that run on any
// organisation's documents without a rewritten recipe, for its clients. If
// your team needs expertise in reproducible machine-learning runs over
// documents you cannot move, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Bindings: what a recipe leaves to the person who runs it.
//!
//! A recipe declares parameters (some without a default), model roles left
//! `~` and inputs without a path. A [`Bindings`] gives them at invocation:
//! `--param NAME=VALUE` (read as YAML, checked against the parameter's
//! declared type), `--model ROLE=CONNECTION:MODEL`, `--input NAME=PATH`
//! (repeatable per name) and `--bindings FILE`, a `splinter.bindings/v1` file
//! in YAML or JSON:
//!
//! ```yaml
//! schema: splinter.bindings/v1
//! inputs: { documents: [/archive/contracts, /archive/policies] }
//! models: { student: "brain:Qwen/Qwen3-4B" }
//! params: { train: false }
//! ```
//!
//! Precedence is the recipe, then the file, then the flags ([`Bindings::over`]).
//! [`apply`] is the one function that binds: it rewrites the recipe text (a
//! parameter's default, a role's model) and checks every binding and every
//! missing one, reporting all problems at once. The bound text is what the
//! run locks and keeps as `recipe.yaml`, so a resume, a fork and a
//! verification need no flags. An input is not written into the text: its
//! host paths are recorded beside the run ([`crate::external_input`]), as a
//! recipe can never name a host path.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;
use splinter_core::factory::operation::plain_name;

use crate::external_input::BoundInputs;
use crate::graph;
use crate::recipe::{ModelRef, RecipeError};

/// The schema of a bindings file.
pub const BINDINGS_SCHEMA: &str = "splinter.bindings/v1";

/// Values given to a recipe at invocation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bindings {
    /// The host paths of each input, in the order bound.
    pub inputs: BTreeMap<String, Vec<PathBuf>>,
    /// The model of each role.
    pub models: BTreeMap<String, ModelRef>,
    /// The value of each parameter.
    pub params: BTreeMap<String, Value>,
}

/// One path or several.
#[derive(Deserialize)]
#[serde(untagged)]
enum Paths {
    One(PathBuf),
    Many(Vec<PathBuf>),
}

/// A bindings file as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingsFile {
    schema: String,
    #[serde(default)]
    inputs: BTreeMap<String, Paths>,
    #[serde(default)]
    models: BTreeMap<String, ModelRef>,
    #[serde(default)]
    params: BTreeMap<String, Value>,
}

/// Whether a parameter named `name` of type `kind` is a seed: an integer
/// named `seed` or ending in `_seed`. A seed left unstated is drawn
/// ([`Bindings::draw_seeds`]) and a replicate draws every one again
/// ([`reseed`]).
#[must_use]
pub fn is_seed(name: &str, kind: graph::ParamType) -> bool {
    (name == "seed" || name.ends_with("_seed")) && kind == graph::ParamType::Integer
}

/// `NAME` and `VALUE` of a `NAME=VALUE` flag.
fn split<'a>(what: &str, spec: &'a str) -> Result<(&'a str, &'a str), String> {
    match spec.split_once('=') {
        Some((name, value)) if plain_name(name) && !value.is_empty() => Ok((name, value)),
        _ => Err(format!("{what} {spec:?} is not of the form NAME=VALUE")),
    }
}

impl Bindings {
    /// Bind the input of a `--input NAME=PATH` flag; repeating a name binds
    /// another path to it.
    ///
    /// # Errors
    /// The flag is not `NAME=PATH`.
    pub fn bind_input(&mut self, spec: &str) -> Result<(), String> {
        let (name, path) = split("input binding", spec)?;
        self.inputs
            .entry(name.to_owned())
            .or_default()
            .push(PathBuf::from(path));
        Ok(())
    }

    /// Bind the role of a `--model ROLE=CONNECTION:MODEL` flag.
    ///
    /// # Errors
    /// The flag is not `ROLE=CONNECTION:MODEL`.
    pub fn bind_model(&mut self, spec: &str) -> Result<(), String> {
        let (role, model) = split("model binding", spec)?;
        self.models.insert(role.to_owned(), model.parse()?);
        Ok(())
    }

    /// Bind the parameter of a `--param NAME=VALUE` flag, the value read as
    /// YAML (`false`, `3`, `[a, b]`, `{rank: 8}`; text otherwise).
    ///
    /// # Errors
    /// The flag is not `NAME=VALUE`, or the value is not YAML.
    pub fn bind_param(&mut self, spec: &str) -> Result<(), String> {
        let (name, text) = split("parameter binding", spec)?;
        let value = serde_yaml::from_str(text)
            .map_err(|e| format!("parameter {name}: {text:?} is not YAML: {e}"))?;
        self.params.insert(name.to_owned(), value);
        Ok(())
    }

    /// The bindings of a `splinter.bindings/v1` file (YAML or JSON).
    ///
    /// # Errors
    /// The text is not a bindings file.
    pub fn from_file(text: &str) -> Result<Self, RecipeError> {
        let file: BindingsFile =
            serde_yaml::from_str(text).map_err(|e| RecipeError(vec![e.to_string()]))?;
        if file.schema != BINDINGS_SCHEMA {
            return Err(RecipeError(vec![format!(
                "this is a {} file, not bindings ({BINDINGS_SCHEMA})",
                file.schema
            )]));
        }
        Ok(Self {
            inputs: file
                .inputs
                .into_iter()
                .map(|(name, paths)| {
                    let paths = match paths {
                        Paths::One(path) => vec![path],
                        Paths::Many(paths) => paths,
                    };
                    (name, paths)
                })
                .collect(),
            models: file.models,
            params: file.params,
        })
    }

    /// These bindings with `flags` laid over them: a name `flags` binds
    /// replaces the one bound here (an input's whole list of paths).
    #[must_use]
    pub fn over(mut self, flags: Self) -> Self {
        self.inputs.extend(flags.inputs);
        self.models.extend(flags.models);
        self.params.extend(flags.params);
        self
    }

    /// Binds a draw to every seed parameter of `recipe_text` that has no
    /// default and no binding (an integer parameter named `seed` or ending in
    /// `_seed`), so that an unstated seed is never a fixed one: the draws are
    /// written into the bound recipe, which the run keeps, and returned so
    /// that the caller can say them and passing them back reproduces the run.
    ///
    /// # Errors
    /// The text is not a v2 recipe.
    pub fn draw_seeds(
        &mut self,
        recipe_text: &str,
        mut draw: impl FnMut() -> u64,
    ) -> Result<Vec<(String, u64)>, RecipeError> {
        let recipe = graph::parse(recipe_text)?;
        let mut drawn = Vec::new();
        for (name, spec) in &recipe.params {
            if is_seed(name, spec.kind) && spec.default.is_none() && !self.params.contains_key(name)
            {
                let seed = draw();
                self.params.insert(name.clone(), Value::from(seed));
                drawn.push((name.clone(), seed));
            }
        }
        Ok(drawn)
    }

    /// These bindings as a `splinter.bindings/v1` document in YAML, as
    /// [`Bindings::from_file`] reads it; an empty section is left out.
    #[must_use]
    pub fn to_document(&self) -> String {
        use serde_yaml::{Mapping, Value as Yaml};
        let mut doc = Mapping::new();
        doc.insert("schema".into(), BINDINGS_SCHEMA.into());
        if !self.inputs.is_empty() {
            let inputs: Mapping = self
                .inputs
                .iter()
                .map(|(name, paths)| {
                    let paths: Vec<Yaml> = paths
                        .iter()
                        .map(|p| Yaml::String(p.to_string_lossy().into_owned()))
                        .collect();
                    let value = match <[Yaml; 1]>::try_from(paths) {
                        Ok([one]) => one,
                        Err(many) => Yaml::Sequence(many),
                    };
                    (Yaml::String(name.clone()), value)
                })
                .collect();
            doc.insert("inputs".into(), Yaml::Mapping(inputs));
        }
        if !self.models.is_empty() {
            let models: Mapping = self
                .models
                .iter()
                .map(|(role, model)| (Yaml::String(role.clone()), model.to_string().into()))
                .collect();
            doc.insert("models".into(), Yaml::Mapping(models));
        }
        if !self.params.is_empty() {
            let params: Mapping = self
                .params
                .iter()
                .map(|(name, value)| {
                    let value = serde_yaml::to_value(value).unwrap_or(Yaml::Null);
                    (Yaml::String(name.clone()), value)
                })
                .collect();
            doc.insert("params".into(), Yaml::Mapping(params));
        }
        serde_yaml::to_string(&Yaml::Mapping(doc)).unwrap_or_default()
    }

    /// The host paths bound to inputs, as a run captures them.
    #[must_use]
    pub fn bound_inputs(&self) -> BoundInputs {
        BoundInputs {
            paths: self.inputs.clone(),
            pinned: BTreeMap::new(),
        }
    }
}

/// `recipe_text` with every seed it states drawn again by `draw`: the value
/// of each seed parameter (an integer parameter named `seed` or ending in
/// `_seed`) and each stage's own integer `seed:`. What changes is named
/// (`params.seed`, `stages.local.seed`) with its new value. A replicate of a
/// run is its recipe reseeded: every stage a seed reaches is new work.
///
/// # Errors
/// The text is not a v2 recipe, or it states no seed (a replicate would
/// repeat the run).
pub fn reseed(
    recipe_text: &str,
    mut draw: impl FnMut() -> u64,
) -> Result<(String, Vec<(String, u64)>), RecipeError> {
    let recipe = graph::parse(recipe_text)?;
    let fail = |e: serde_yaml::Error| RecipeError(vec![e.to_string()]);
    let mut text: serde_yaml::Value = serde_yaml::from_str(recipe_text).map_err(fail)?;
    let mut drawn = Vec::new();
    for (name, spec) in &recipe.params {
        if !is_seed(name, spec.kind) {
            continue;
        }
        if let Some(declared) = text
            .get_mut("params")
            .and_then(|params| params.get_mut(name.as_str()))
            .and_then(serde_yaml::Value::as_mapping_mut)
        {
            let seed = draw();
            declared.insert("default".into(), seed.into());
            drawn.push((format!("params.{name}"), seed));
        }
    }
    if let Some(stages) = text
        .get_mut("stages")
        .and_then(serde_yaml::Value::as_sequence_mut)
    {
        for stage in stages {
            let id = stage
                .get("id")
                .and_then(serde_yaml::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if let Some(with) = stage
                .get_mut("with")
                .and_then(serde_yaml::Value::as_mapping_mut)
            {
                if with.get("seed").is_some_and(serde_yaml::Value::is_u64) {
                    let seed = draw();
                    with.insert("seed".into(), seed.into());
                    drawn.push((format!("stages.{id}.seed"), seed));
                }
            }
        }
    }
    if drawn.is_empty() {
        return Err(RecipeError(vec![
            "the recipe states no seed (no seed parameter, no stage seed): a replicate would repeat the run"
                .to_owned(),
        ]));
    }
    let text = serde_yaml::to_string(&text).map_err(fail)?;
    Ok((text, drawn))
}

/// `recipe_text` with `bindings` applied: each bound parameter as its
/// parameter's default and each bound role as its model. The text is
/// returned unchanged when it binds neither.
///
/// # Errors
/// Every problem at once: the text is not a v2 recipe; a binding names a
/// parameter, role or input the recipe lacks, gives a parameter a value of
/// another type, or binds an input the recipe gives a repository path; and
/// what the recipe leaves to its runner is not bound (a parameter without a
/// default, a role left `~`, an input without a path).
pub fn apply(recipe_text: &str, bindings: &Bindings) -> Result<String, RecipeError> {
    let recipe = graph::parse(recipe_text)?;
    let mut problems = Vec::new();
    for (name, value) in &bindings.params {
        match recipe.params.get(name) {
            None => problems.push(format!("the recipe has no parameter {name}")),
            Some(spec) if !spec.kind.admits(value) => problems.push(format!(
                "parameter {name} takes {}, and its value is {value}",
                spec.kind.name()
            )),
            Some(_) => {}
        }
    }
    for role in bindings.models.keys() {
        if !recipe.models.contains_key(role) {
            problems.push(format!("the recipe has no model role {role}"));
        }
    }
    for name in bindings.inputs.keys() {
        match recipe.inputs.get(name) {
            None => problems.push(format!("the recipe has no input {name}")),
            Some(decl) => {
                if let Some(path) = &decl.path {
                    problems.push(format!(
                        "input {name} is a repository path in the recipe ({path}); only an input declared without a path is bound with --input"
                    ));
                }
            }
        }
    }
    for (name, spec) in &recipe.params {
        if spec.default.is_none() && !bindings.params.contains_key(name) {
            problems.push(format!(
                "parameter {name} has no value: give --param {name}=VALUE"
            ));
        }
    }
    for (name, decl) in &recipe.inputs {
        if decl.path.is_none() && !bindings.inputs.contains_key(name) {
            problems.push(format!(
                "input {name} is not bound: give --input {name}=PATH"
            ));
        }
    }
    // An unbound role is refused by the compiler, and only when a stage that runs uses it.
    if !problems.is_empty() {
        return Err(RecipeError(problems));
    }
    if bindings.params.is_empty() && bindings.models.is_empty() {
        return Ok(recipe_text.to_owned());
    }
    rewritten(recipe_text, bindings)
}

/// The text with the bound defaults and models written in, the names
/// already checked against the recipe.
fn rewritten(text: &str, bindings: &Bindings) -> Result<String, RecipeError> {
    let fail = |e: serde_yaml::Error| RecipeError(vec![e.to_string()]);
    let mut recipe: serde_yaml::Value = serde_yaml::from_str(text).map_err(fail)?;
    for (name, value) in &bindings.params {
        let value = serde_yaml::to_value(value).map_err(fail)?;
        if let Some(declared) = recipe
            .get_mut("params")
            .and_then(|params| params.get_mut(name.as_str()))
            .and_then(serde_yaml::Value::as_mapping_mut)
        {
            declared.insert("default".into(), value);
        }
    }
    for (role, model) in &bindings.models {
        if let Some(models) = recipe
            .get_mut("models")
            .and_then(serde_yaml::Value::as_mapping_mut)
        {
            models.insert(role.as_str().into(), model.to_string().into());
        }
    }
    serde_yaml::to_string(&recipe).map_err(fail)
}
