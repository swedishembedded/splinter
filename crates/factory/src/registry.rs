// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data and learning pipelines built from typed,
// reusable operations instead of one-off scripts, for its clients. If your
// team needs expertise in reproducible machine-learning data factories, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The operations a recipe may use: each one's contract, how its parameters
//! are checked, the model roles they name, and, for an operation the
//! controller runs as a computation, its implementation. The compiler reads
//! a [`Registry`]; the run computes with the same one.

use std::collections::BTreeMap;

use schemars::{schema_for, JsonSchema};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::Execute;
use crate::graph::CompiledPlan;
use crate::plan::PlannedStage;

/// What an operation states about itself beside its parameters, written
/// once in its own module; [`Contract::describe`] makes it the descriptor,
/// with the parameter schema generated from the parameters' type, so the
/// contract and the check ([`params`]) never disagree.
pub struct Contract {
    /// The name a recipe's `uses:` names.
    pub name: &'static str,
    /// Raised whenever what the operation decides or writes changes, so a
    /// product an earlier revision computed is never reused as this one's.
    pub revision: u32,
    /// What it does, for a person.
    pub summary: &'static str,
    /// Its inputs.
    pub inputs: Vec<Port>,
    /// Its one output.
    pub output: Port,
    /// Whether it reproduces its output.
    pub reproducibility: Reproducibility,
    /// The least sandbox isolation its execution needs.
    pub isolation: Isolation,
}

impl Contract {
    /// The descriptor of an operation whose parameters are `P`.
    #[must_use]
    pub fn describe<P: JsonSchema>(self) -> OperationDescriptor {
        self.with_schema(serde_json::to_value(schema_for!(P)).unwrap_or(Value::Null))
    }

    /// The descriptor of an operation that takes no parameters
    /// ([`no_params`]).
    #[must_use]
    pub fn without_parameters(self) -> OperationDescriptor {
        self.with_schema(json!({ "type": "object", "additionalProperties": false }))
    }

    fn with_schema(self, parameters: Value) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: self.name.into(),
            revision: self.revision,
            summary: self.summary.into(),
            inputs: self.inputs,
            outputs: vec![self.output],
            parameters,
            reproducibility: self.reproducibility,
            isolation: self.isolation,
        }
    }
}

/// A stage's parameters as the operation's typed parameters `P`, or why not.
///
/// # Errors
/// An unknown, missing or ill-typed parameter.
pub fn params<P: DeserializeOwned>(value: &Value) -> Result<P, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// Nothing, when `value` states no parameter.
///
/// # Errors
/// It states one.
pub fn no_params(value: &Value) -> Result<(), String> {
    match value.as_object() {
        Some(map) if map.is_empty() => Ok(()),
        _ => Err("takes no parameters".into()),
    }
}

/// An operation as the compiler sees it: its contract, and how to check a
/// stage's parameters.
pub trait OperationSpec: Send + Sync {
    /// Its contract.
    fn descriptor(&self) -> OperationDescriptor;
    /// `params` checked against the operation's own typed parameters.
    ///
    /// # Errors
    /// Why they are refused (an unknown parameter, a missing or ill-typed
    /// one).
    fn check(&self, params: &Value) -> Result<(), String>;
    /// The model roles `params` name.
    fn model_roles(&self, _params: &Value) -> Vec<String> {
        Vec::new()
    }
    /// The model role a bound `candidate` input is served as: the stage's
    /// calls to that role reach the candidate's adapter, not the role's own
    /// model. None for an operation that takes no candidate.
    fn candidate_role(&self, _params: &Value) -> Option<String> {
        None
    }
    /// The repository files `params` name, which the lock pins and the
    /// implementation is given.
    fn files(&self, _params: &Value) -> Vec<String> {
        Vec::new()
    }
    /// Problems with the files `params` name, read (by path).
    fn check_files(&self, _params: &Value, _files: &BTreeMap<String, String>) -> Vec<String> {
        Vec::new()
    }
    /// What the lock pins of it beside the files its parameters name: an
    /// external operator's file and code, by one key and digest.
    fn pinned(&self) -> Option<(String, splinter_core::digest::Digest)> {
        None
    }
    /// Whether it sends the text of the documents it reads (or of what was
    /// made from them) to its model roles. Such a stage is held to where a
    /// document's terms allow its text to go (`run::transmission`).
    fn sends_document_text(&self) -> bool {
        false
    }
    /// Whether its product may say that it ended the run where it stood
    /// (a `halted.json` file): only such an operation's halt blocks the
    /// stages that wait for it; the file of any other operation is a product.
    fn may_halt(&self) -> bool {
        false
    }
    /// Problems of a stage of it that its place in the recipe shows: the
    /// stages its inputs are bound to and the models its roles are bound
    /// to (a judge that is the model it grades). Each problem is reported
    /// as the stage's.
    fn stage_problems(&self, _stage: &PlannedStage, _compiled: &CompiledPlan) -> Vec<String> {
        Vec::new()
    }
    /// Its implementation, when the controller runs it as a plain
    /// computation ([`Execute`]); only such an operation runs once per item.
    fn executor(&self) -> Option<&dyn Execute> {
        None
    }
}

/// The operations a recipe may use, by name.
#[derive(Default)]
pub struct Registry {
    operations: BTreeMap<String, Box<dyn OperationSpec>>,
    /// Operations that exist but may not be used, by name, with why.
    withheld: BTreeMap<String, String>,
}

impl std::fmt::Debug for Registry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.operations.keys()).finish()
    }
}

impl Registry {
    /// Add `operation`; a second one of the same name replaces the first.
    #[must_use]
    pub fn with(mut self, operation: impl OperationSpec + 'static) -> Self {
        self.operations
            .insert(operation.descriptor().name, Box::new(operation));
        self
    }

    /// Note that the operation `name` exists but may not be used here, for `why`: a stage that names it is refused with that
    /// reason instead of as an unknown operation.
    #[must_use]
    pub fn withholding(mut self, name: String, why: String) -> Self {
        self.withheld.insert(name, why);
        self
    }

    /// Why the operation `name` may not be used, when it exists but is withheld.
    #[must_use]
    pub fn withheld(&self, name: &str) -> Option<&str> {
        self.withheld.get(name).map(String::as_str)
    }

    /// The operation named `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&dyn OperationSpec> {
        self.operations.get(name).map(AsRef::as_ref)
    }

    /// Every operation's name.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.operations.keys().map(String::as_str).collect()
    }
}
