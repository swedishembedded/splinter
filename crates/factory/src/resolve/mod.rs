// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible experiments whose every input
// is pinned before work starts, for its clients. If your team needs
// expertise in reproducible machine-learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A recipe compiled, with every file it names read, checked and pinned.
//!
//! [`resolve`] compiles the recipe against the built-in operations
//! ([`crate::ops`]), then reads what each stage's parameters name: a
//! `tasks.pin` stage's collection, an `attempt.collect` stage's environment,
//! agent files and prompt, an `attempt.import` stage's Harbor job
//! directories (pinned by their tree digest), an `evaluation` stage's plan
//! with its own environment and collection; and binds every model role to a connection
//! or a champion. Every problem is reported at once, so `splinter validate`
//! shows them all. The [`Lock`] records the digest of each input: a resumed
//! run compares the repository against it and refuses to continue on inputs
//! that changed under it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use splinter_core::digest::{digest_of, Digest};
use splinter_core::factory::task::plain_relative;

use crate::champion::Champion;
use crate::collection::{self, LoadedCollection};
use crate::connections::Connections;
use crate::environment::Environment;
use crate::eval_plan::EvalPlan;
use crate::external_input::BoundInputs;
use crate::graph::{self, CompiledPlan};
use crate::machine_config::Execution;
use crate::ops::names;
use crate::plan::{Plan, PlannedStage};
use crate::recipe::{ModelRef, RecipeError};
use crate::registry::Registry;
use crate::tree::tree_digest;

mod inputs;
mod lock;
mod machine;
mod models;
mod stage;

use inputs::{pin_inputs, repository_reads};
pub use lock::{Lock, LOCK_SCHEMA};
pub use machine::{resolve_bound, resolve_on, Mounted};
use machine::{scheduled_concurrency, scheduled_params};
use models::{bind_models, used_connections};
pub(crate) use stage::StageCheck;

/// A resolved recipe.
#[derive(Clone, Debug)]
pub struct Resolved {
    /// The repository root every path is relative to.
    pub repository: PathBuf,
    /// The recipe's text, as read (its digest is the lock's).
    pub recipe_text: String,
    /// The compiled recipe.
    pub compiled: CompiledPlan,
    /// The tasks each `tasks.pin` stage selects, by stage.
    pub collections: BTreeMap<String, LoadedCollection>,
    /// Environments by path.
    pub environments: BTreeMap<String, Environment>,
    /// The machine's toolchains the environments mount, by name.
    pub machine_mounts: BTreeMap<String, machine::Mounted>,
    /// Evaluation plans, with their own collection, by path.
    pub eval_plans: BTreeMap<String, (EvalPlan, Option<LoadedCollection>)>,
    /// The champions the recipe's models name, by reference.
    pub champions: BTreeMap<String, Champion>,
    /// The canonical host paths of the inputs bound at invocation that a
    /// stage reads, by input name: what the run records and captures.
    pub external: BTreeMap<String, Vec<PathBuf>>,
    /// The connections.
    pub connections: Connections,
    /// The lock.
    pub lock: Lock,
    /// The graph of stages.
    pub plan: Plan,
    /// The operations the recipe was compiled against; the run computes
    /// with theirs.
    pub registry: Arc<Registry>,
}

impl Resolved {
    /// The recipe's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.compiled.name
    }

    /// The model the recipe binds to `role`.
    #[must_use]
    pub fn model(&self, role: &str) -> Option<&ModelRef> {
        self.compiled.models.get(role)
    }
}

/// Reads repository files, recording each one's digest and every problem.
struct Reader<'r> {
    repository: &'r Path,
    bound: &'r BoundInputs,
    files: BTreeMap<String, Digest>,
    external: BTreeMap<String, Vec<PathBuf>>,
    problems: Vec<String>,
}

impl Reader<'_> {
    fn read(&mut self, relative: &str) -> Option<String> {
        // A standard file (`std:PATH`) is Splinter's; any other, the repository's.
        if !relative.starts_with(crate::stdlib::PREFIX) && !plain_relative(relative) {
            self.problems.push(format!(
                "{relative:?} is not a plain path relative to the repository"
            ));
            return None;
        }
        match crate::stdlib::read_file(self.repository, relative) {
            Ok(text) => {
                self.files
                    .insert(relative.to_owned(), Digest::of(text.as_bytes()));
                Some(text)
            }
            Err(why) => {
                self.problems.push(why);
                None
            }
        }
    }

    /// Pin the Harbor job directory `relative` by the digest of its whole
    /// tree: a trial added to or changed in it is a changed input.
    fn harbor_job(&mut self, relative: &str) {
        if !plain_relative(relative) {
            self.problems.push(format!(
                "{relative:?} is not a plain path relative to the repository"
            ));
            return;
        }
        let path = self.repository.join(relative);
        if !path.is_dir() {
            self.problems
                .push(format!("{relative} is not a Harbor job directory"));
            return;
        }
        match tree_digest(&path) {
            Ok(digest) => {
                self.files.insert(relative.to_owned(), digest);
            }
            Err(e) => self.problems.push(e.to_string()),
        }
    }

    fn environment(&mut self, path: &str, environments: &mut BTreeMap<String, Environment>) {
        if environments.contains_key(path) {
            return;
        }
        if let Some(text) = self.read(path) {
            match Environment::parse(&text) {
                Ok(env) => {
                    environments.insert(path.to_owned(), env);
                }
                Err(RecipeError(found)) => self
                    .problems
                    .extend(found.into_iter().map(|p| format!("{path}: {p}"))),
            }
        }
    }

    fn collection(&mut self, path: &str) -> Option<LoadedCollection> {
        self.read(path)?;
        match collection::load(self.repository, path) {
            Ok(loaded) => Some(loaded),
            Err(e) => {
                self.problems.push(e.to_string());
                None
            }
        }
    }
}

/// What resolving collects besides the plan.
#[derive(Default)]
struct Found {
    environments: BTreeMap<String, Environment>,
    eval_plans: BTreeMap<String, (EvalPlan, Option<LoadedCollection>)>,
    collections: BTreeMap<String, LoadedCollection>,
}

/// Compile and check `recipe_text` with everything it names under
/// `repository`.
///
/// # Errors
/// Every problem found: the recipe, a missing or invalid file, a model with
/// no connection, an environment a pass cannot run in.
pub fn resolve(
    repository: &Path,
    recipe_text: &str,
    connections: Connections,
) -> Result<Resolved, RecipeError> {
    resolve_in(
        repository,
        recipe_text,
        connections,
        &crate::grants::Grants::default(),
    )
}

/// [`resolve`] with what this machine grants the repository's operators.
///
/// # Errors
/// As [`resolve`], and an operator that needs what it is not granted.
pub fn resolve_in(
    repository: &Path,
    recipe_text: &str,
    connections: Connections,
    grants: &crate::grants::Grants,
) -> Result<Resolved, RecipeError> {
    let registry =
        crate::external_op::with_operators(crate::builtins::registry(), repository, grants)
            .map_err(RecipeError)?;
    resolve_with(repository, recipe_text, connections, registry)
}

/// [`resolve`] against the operations of `registry` (the built-in ones and
/// any other the run is given).
///
/// # Errors
/// As [`resolve`].
pub fn resolve_with(
    repository: &Path,
    recipe_text: &str,
    connections: Connections,
    registry: Registry,
) -> Result<Resolved, RecipeError> {
    resolve_scheduled(
        repository,
        recipe_text,
        connections,
        registry,
        &Execution::default(),
        &BTreeMap::new(),
        &BoundInputs::default(),
    )
}

/// The text of the workflow `path` names in the task repository
/// `repository`, as a recipe's subrecipe stage loads it.
///
/// # Errors
/// `path` is not a plain path relative to the repository, or the file cannot
/// be read.
pub(crate) fn workflow_text(repository: &Path, path: &str) -> Result<String, String> {
    if !plain_relative(path) {
        return Err(format!(
            "{path:?} is not a plain path relative to the repository"
        ));
    }
    std::fs::read_to_string(repository.join(path)).map_err(|e| e.to_string())
}

/// [`resolve_with`], each stage's concurrency defaulted from `execution`
/// where its recipe states none.
pub(super) fn resolve_scheduled(
    repository: &Path,
    recipe_text: &str,
    connections: Connections,
    registry: Registry,
    execution: &Execution,
    mounts: &BTreeMap<String, crate::machine_config::MountGrant>,
    bound: &BoundInputs,
) -> Result<Resolved, RecipeError> {
    // Every workflow a subrecipe stage loads is pinned like a file the recipe
    // names: the graph a run carries out depends on its text.
    let workflows = std::cell::RefCell::new(BTreeMap::new());
    let load = |path: &str| {
        let text = workflow_text(repository, path)?;
        workflows
            .borrow_mut()
            .insert(path.to_owned(), Digest::of(text.as_bytes()));
        Ok(text)
    };
    // What compiled is checked further, so every problem is reported at once.
    let (compiled, problems) = graph::compile_partly(recipe_text, &registry, &load)?;
    let workflows = workflows.into_inner();
    let mut reader = Reader {
        repository,
        bound,
        files: BTreeMap::new(),
        external: BTreeMap::new(),
        problems,
    };
    let champions = bind_models(&compiled, &connections, repository, &registry, &mut reader);
    // The slots a role's connection states: a champion is asked through its
    // base's.
    let slots_of = |role: &str| {
        let model = compiled.models.get(role)?;
        let model = champions
            .get(&model.to_string())
            .map_or(model, |c| &c.record.base);
        connections.connections.get(&model.connection)?.slots
    };
    let mut found = Found::default();
    let mut plan = Plan {
        stages: compiled
            .stages
            .iter()
            .map(|s| PlannedStage {
                key: s.id.clone(),
                operation: s.operation.clone(),
                revision: s.revision,
                depends_on: s.depends_on.clone(),
                work: String::new(),
                inputs: s.inputs.clone(),
                params: scheduled_params(s, execution),
                foreach: s.foreach.clone(),
                concurrency: scheduled_concurrency(s, execution, &slots_of),
                tolerate_failed_items: s.tolerate_failed_items,
                after: s.after.clone(),
            })
            .collect(),
    };
    for stage in &plan.stages {
        check(stage, &compiled, &registry, &mut reader, &mut found);
        if let Some(operation) = registry.get(&stage.operation) {
            if let Some((key, digest)) = operation.pinned() {
                reader.files.insert(key, digest);
            }
            let mut named = BTreeMap::new();
            for path in operation.files(&stage.params) {
                if let Some(text) = reader.read(&path) {
                    named.insert(path, text);
                }
            }
            let problems = operation.check_files(&stage.params, &named);
            reader.problems.extend(
                problems
                    .into_iter()
                    .map(|p| format!("stage {}: {p}", stage.key)),
            );
            if operation.executor().is_some() {
                pin_inputs(stage, &compiled, &mut reader);
            }
        }
    }
    reader
        .problems
        .extend(crate::run::eval::plan::evaluation_problems(
            &plan,
            &found.eval_plans,
            &found.collections,
            &registry,
        ));
    for stage in &mut plan.stages {
        stage.work = crate::describe::work(stage, &compiled, &found.collections);
    }
    for stage in plan.of_operation(names::PROJECT) {
        reader
            .problems
            .extend(crate::run::dataset::plan::examination_material(
                &plan,
                stage,
                &found.collections,
                &found.eval_plans,
            ));
    }
    let machine_mounts = machine::mounted(&found.environments, mounts, &mut reader.problems);
    let Reader {
        files,
        external,
        problems,
        ..
    } = reader;
    if !problems.is_empty() {
        return Err(RecipeError(problems));
    }
    let lock = Lock {
        schema: LOCK_SCHEMA.into(),
        recipe: Digest::of(recipe_text.as_bytes()),
        files,
        tasks: digest_of(
            &found
                .collections
                .iter()
                .map(|(k, v)| (k.clone(), &v.collection))
                .collect::<BTreeMap<_, _>>(),
        ),
        connections: digest_of(&used_connections(&connections, &compiled, &champions)),
        thinking: used_connections(&connections, &compiled, &champions)
            .into_iter()
            .map(|(name, connection)| (name.to_owned(), connection.thinking.unwrap_or(false)))
            .collect(),
        workflows: Some(workflows),
    };
    Ok(Resolved {
        repository: repository.to_path_buf(),
        recipe_text: recipe_text.to_owned(),
        compiled,
        collections: found.collections,
        environments: found.environments,
        machine_mounts,
        eval_plans: found.eval_plans,
        champions,
        external,
        connections,
        lock,
        plan,
        registry: Arc::new(registry),
    })
}

/// Every check of one stage that reading its files allows.
fn check(
    stage: &PlannedStage,
    compiled: &CompiledPlan,
    registry: &Registry,
    reader: &mut Reader<'_>,
    found: &mut Found,
) {
    let id = stage.key.clone();
    let problem = |reader: &mut Reader<'_>, text: &str| {
        reader.problems.push(format!("stage {id}: {text}"));
    };
    if let Some(why) = repository_reads(stage, compiled) {
        problem(reader, &why);
        return;
    }
    if let Some(check) = crate::run::built_in(&stage.operation).and_then(|b| b.check) {
        check(&mut StageCheck::new(stage, compiled, reader, found));
        return;
    }
    if let Some(operation) = registry.get(&stage.operation) {
        for text in operation.stage_problems(stage, compiled) {
            problem(reader, &text);
        }
    }
}
