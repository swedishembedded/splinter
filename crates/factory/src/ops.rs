// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data and learning pipelines built from typed,
// reusable operations instead of one-off scripts, for its clients. If your
// team needs expertise in reproducible machine-learning data factories, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The factory's built-in operations: their contracts and typed parameters.
//!
//! | operation | inputs | output |
//! |---|---|---|
//! | `tasks.pin` | `collection` (files) | `tasks` |
//! | `attempt.collect` | `tasks`, `unsolved_by`, `solved_by` (attempts, optional, many), `briefs` (optional) | `attempts` |
//! | `attempt.import` | `tasks`, `jobs` (files, many) | `attempts` |
//! | `dataset.import` | `records` (files) | `dataset` |
//! | `dataset.project` | `attempts`, `answers` (many, optional), `tasks` (optional) | `dataset` |
//! | `dataset.extend` | `base`, `candidates` (datasets) | `dataset` |
//! | `dataset.text` | `documents` (files) | `dataset` |
//! | `harness.search` | `tasks` | `harness` |
//! | `task.mutate` | (a repository and revision) | `tasks` |
//! | `model.train` | `dataset`, `replay` (many, optional) | `model` |
//! | `evaluation` | `candidate` (model) | `evaluation` |
//! | `promotion` | `evaluations` (many) | `release` |
//! | `agent` | `input` (files, many) | `output` ([`crate::agent_op`]) |
//! | `attempts.failures` | `tasks`, `attempts` (many) | `failures` ([`crate::failures_op`]) |
//! | `harness` | `input` (files, many, optional) | `output` ([`crate::harness_op`]) |
//! | `dataset.rlvr` | `tasks`, `attempts` (many) | `tasks` ([`crate::rlvr_op`]) |
//! | `train.online` | `tasks`, `start` (model, optional) | `model` ([`crate::run::online`]) |
//! | `source.prepare` | `documents` (files, many) | `corpus` ([`crate::source_ops`]) |
//! | `source.split` | `corpus` | `corpus` ([`crate::source_ops`]) |
//! | `collection.flatten` | `collections` (files) | `collection` ([`crate::collection_ops`]) |
//! | `task.split` | `tasks` (files) | `tasks` ([`crate::collection_ops`]) |
//! | `source.ingest` | `documents` (files) | `sections` ([`crate::knowledge_ops`]) |
//! | `knowledge.admit` | `sections`, `proposals` | `knowledge` ([`crate::knowledge_ops`]) |
//! | `knowledge.query` | `sections` | `passages` ([`crate::knowledge_ops`]) |
//! | `task.generate` | `documents` (files, many) | `tasks` ([`crate::task_ops`]) |
//! | `answer.collect` | `task`, `calibration` (optional), `candidate` (model, optional) | `answers` ([`crate::task_ops`]) |
//! | `judge.calibrate` | `answers` (files, many) | `calibration` ([`crate::judge_ops`]) |
//! | `dataset.export` | `dataset` | `export` (files; [`crate::export_op`]) |
//! | `environment.build` | `documents` (files, optional) | `environments` ([`crate::env_ops`]) |
//! | `environment.qualify` | `environments`, `attempts` | `environments` ([`crate::env_ops`]) |
//! | `tasks.select` | `tasks`, `attempts` (many) | `selected` ([`crate::curriculum_op`]) |
//! | `practice.propose` | `proposals` (files, many) | `tasks` ([`crate::practice_forward`]) |
//! | `practice.reproduce` | `proposals` (files, many) | `tasks` ([`crate::practice_ops`]) |
//! | `practice.describe` | `reproduce`, `attempts` (many) | `items` ([`crate::practice_ops`]) |
//! | `practice.final` | `items`, `descriptions` | `tasks` ([`crate::practice_ops`]) |
//!
//! Each operation's parameters are one struct that refuses unknown fields;
//! the descriptor's parameter schema is generated from that struct, so the
//! contract and the check never disagree. A field that names a model names
//! a role of the recipe's `models:`.

use std::collections::BTreeMap;

use schemars::{schema_for, JsonSchema};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_core::factory::trial::{RunBudget, TimeoutPolicy};

use crate::registry::{OperationSpec, Registry};

mod dataset;
pub use dataset::{
    Control, DocumentSplit, ExtendDatasetParams, ImportDatasetParams, MinStrength, Prefer,
    PreferenceOptions, ProjectParams, RewardOptions, Sessions, Supervise, TextDatasetParams,
    ValidationSplit, OBJECTIVES,
};

/// `tasks.pin`: the tasks of a collection, pinned into the run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinParams {
    /// Only the tasks of this split.
    #[serde(default)]
    pub split: Option<String>,
    /// Only one side of a split of the tasks by id: whole tasks held out, for
    /// an evaluation on tasks no training stage sees.
    #[serde(default)]
    pub holdout: Option<PinHoldout>,
}

/// A split of a collection's tasks by id. Each task's side is a hash of the
/// seed and its id, so a pin of the `kept` side and a pin of the `held` side
/// with the same seed and percent take complementary sets, and adding a task
/// moves no other.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinHoldout {
    /// The share of tasks held out, in percent (1 to 99).
    pub percent: u32,
    /// The seed of the draw.
    pub seed: u64,
    /// The side the pin takes.
    pub side: HoldoutSide,
}

/// The side of a holdout a pin takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum HoldoutSide {
    /// The tasks not held out.
    Kept,
    /// The tasks held out.
    Held,
}

impl PinParams {
    /// Whether the pin takes the task `id` of split `split`.
    #[must_use]
    pub fn selects(&self, id: &str, split: Option<&str>) -> bool {
        let in_split = self.split.is_none() || self.split.as_deref() == split;
        in_split
            && self.holdout.as_ref().is_none_or(|h| {
                let held = crate::holdout::held_out_by_id(h.seed, id, h.percent);
                held == (h.side == HoldoutSide::Held)
            })
    }

    /// What the pin takes, for a person: its split and its side of a holdout.
    #[must_use]
    pub fn selection(&self) -> String {
        let split = self.split.as_deref().unwrap_or("(any)");
        match &self.holdout {
            None => format!("split {split}"),
            Some(h) => format!(
                "split {split}, {} side of a {}% holdout (seed {})",
                match h.side {
                    HoldoutSide::Kept => "kept",
                    HoldoutSide::Held => "held",
                },
                h.percent,
                h.seed
            ),
        }
    }
}

/// What a hinted pass shows the model beside the task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Hint {
    /// The task's reference solution (`solution/solve.sh`).
    Solution,
    /// The task's brief in the stage's `briefs` input: knowledge, a plan of
    /// subgoals, a teacher's notes ([`crate::hint`]).
    Brief,
}

fn one() -> u32 {
    1
}

fn two() -> u32 {
    2
}

/// `attempt.collect`: agents attempt tasks, every attempt graded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttemptParams {
    /// The agent adapter.
    pub agent: String,
    /// The agent's own arguments, passed as they are.
    #[serde(default)]
    pub args: Vec<String>,
    /// How the agent samples, translated to its flags after `args`.
    #[serde(default)]
    pub sampling: Option<crate::sampling::Sampling>,
    /// Whether the model reasons before it answers, made into the agent's
    /// configuration (`agent_config`).
    #[serde(default)]
    pub thinking: Option<bool>,
    /// Files the arguments refer to, pinned into the run.
    #[serde(default)]
    pub files: Vec<String>,
    /// The model role, unless the agent brings its own model.
    #[serde(default)]
    pub model: Option<String>,
    /// A system prompt file appended to the agent's own.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Environment variables for the agent: a literal, or `env:NAME`.
    #[serde(default)]
    pub environment_variables: BTreeMap<String, String>,
    /// The environment file.
    pub environment: String,
    /// Only these task ids.
    #[serde(default)]
    pub tasks: Vec<String>,
    /// Attempts per task.
    #[serde(default = "one")]
    pub attempts: u32,
    /// Attempts run at once.
    #[serde(default = "one")]
    pub concurrency: u32,
    /// The per-trial budget.
    #[serde(default)]
    pub budget: Option<RunBudget>,
    /// The timeout policy of its tasks.
    #[serde(default)]
    pub timeout_policy: TimeoutPolicy,
    /// Extra physical attempts a slot may take when the infrastructure
    /// decided its attempt.
    #[serde(default = "two")]
    pub retries: u32,
    /// The seed attempt seeds are drawn from.
    pub seed: u64,
    /// Played by people (`splinter play`), never run unattended.
    #[serde(default)]
    pub interactive: bool,
    /// A hinted pass ([`crate::hint`]).
    #[serde(default)]
    pub hint: Option<Hint>,
    /// A sven harness every attempt runs in place of the agent's own
    /// conversation, given the task's instruction as its `task` input.
    #[serde(default)]
    pub harness: Option<String>,
}

/// `attempt.import`: the trials of Harbor jobs run elsewhere, as attempts
/// of the pinned tasks, running nothing ([`crate::run::import`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportParams {
    /// The model the jobs' trials ran on, recorded on each trial as given.
    /// Not a role: nothing is served, and Harbor records only the agent's
    /// own model name, which may be a gateway's alias. Without it, Harbor's
    /// `provider/name`.
    #[serde(default)]
    pub model_label: Option<String>,
    /// Only these task ids.
    #[serde(default)]
    pub tasks: Vec<String>,
}

fn brain() -> String {
    "brain".into()
}

/// `model.train`: one candidate trained from a base.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainParams {
    /// The training engine.
    #[serde(default = "brain")]
    pub engine: String,
    /// The base model's role.
    pub base: String,
    /// The method (`lora`, `full`).
    pub method: String,
    /// The trainer's own parameters, validated by the trainer; a budget of
    /// `epochs` in place of `steps` is resolved by the factory into steps
    /// over the records the stage draws from.
    #[serde(default)]
    pub params: Value,
    /// A champion role whose adapter the candidate continues instead of
    /// starting a fresh one on the base: a preference run polishes the policy
    /// that made its pairs. The champion must be served from the same base.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<String>,
    /// The share of the training draws that come from the `replay`
    /// datasets' records; the plain union when unset.
    #[serde(default)]
    pub replay_share: Option<f64>,
    /// The training seed.
    pub seed: u64,
}

fn twenty() -> u32 {
    20
}

fn python_image() -> String {
    "python:3.12-slim".into()
}

/// `task.mutate`: a revision of a repository made into Harbor tasks by its
/// own tests ([`crate::run::task_mutate`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MutateParams {
    /// The git repository, relative to the task repository or absolute.
    pub repository: String,
    /// The revision, by its full commit hash.
    pub revision: String,
    /// How the tests are run; detected by rule when empty.
    #[serde(default)]
    pub test_command: Vec<String>,
    /// The files faults are seeded into; detected by rule when empty.
    #[serde(default)]
    pub files: Vec<String>,
    /// The most tasks to admit; the generator's bound when unset.
    #[serde(default)]
    pub max_tasks: Option<usize>,
    /// The most faults of one file to try; the generator's bound when unset.
    #[serde(default)]
    pub mutants_per_file: Option<usize>,
    /// The share of families (a family is the file a fault is in) held out
    /// for evaluation, in percent.
    #[serde(default = "twenty")]
    pub eval_percent: u32,
    /// The image a task's Dockerfile builds on.
    #[serde(default = "python_image")]
    pub image: String,
    /// The seed the held-out families are drawn by.
    pub seed: u64,
}

/// How `harness.search` draws its candidates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SearchStrategy {
    /// Every candidate is one mutation of the baseline.
    #[default]
    BestOfN,
    /// Each candidate is one mutation of the best harness found so far.
    HillClimb,
}

fn harness_alpha() -> f64 {
    0.05
}

/// `harness.search`: a baseline harness and candidates drawn from its
/// mutation space, each run on the tasks and compared with the baseline
/// ([`crate::run::harness_search`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HarnessSearchParams {
    /// The agent every arm runs with (`sven`: a harness is sven's).
    pub agent: String,
    /// The agent's arguments, identical for every arm.
    #[serde(default)]
    pub args: Vec<String>,
    /// Files the arguments refer to, pinned into the run.
    #[serde(default)]
    pub files: Vec<String>,
    /// The model role every arm's harness is told.
    pub model: String,
    /// The environment file every attempt runs in.
    pub environment: String,
    /// The baseline harness file.
    pub harness: String,
    /// The mutation space file: the knobs a candidate may change.
    pub space: String,
    /// Candidates to draw and run.
    pub candidates: u32,
    /// How candidates are drawn.
    #[serde(default)]
    pub strategy: SearchStrategy,
    /// Attempts per task in every arm.
    pub attempts: u32,
    /// Attempts run at once.
    #[serde(default = "one_at_a_time")]
    pub concurrency: u32,
    /// The family-wise level of the search: the chance that any candidate
    /// is chosen when none beats the baseline. Each candidate is tested at
    /// `alpha / candidates` (Bonferroni).
    #[serde(default = "harness_alpha")]
    pub alpha: f64,
    /// The seed candidates and attempt seeds are drawn from.
    pub seed: u64,
}

fn one_at_a_time() -> u32 {
    1
}

/// What an evaluation measures a candidate for, which a promotion requires.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum Purpose {
    /// What it was trained for: it must improve.
    #[default]
    Target,
    /// Tasks it was not trained on: the improvement must carry to them.
    Transfer,
    /// What the baseline could already do: it must not be lost.
    Retention,
}

impl Purpose {
    /// Every purpose, in order.
    pub const ALL: [Purpose; 3] = [Purpose::Target, Purpose::Transfer, Purpose::Retention];

    /// Its name in a recipe.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Transfer => "transfer",
            Self::Retention => "retention",
        }
    }
}

/// `evaluation`: a candidate against a baseline under an evaluation plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluationParams {
    /// The evaluation plan file.
    pub plan: String,
    /// The agent every arm runs with.
    pub agent: String,
    /// The agent's arguments, identical for every arm.
    #[serde(default)]
    pub args: Vec<String>,
    /// How the agent samples in every arm, translated to its flags after
    /// `args`.
    #[serde(default)]
    pub sampling: Option<crate::sampling::Sampling>,
    /// Whether the model reasons in every arm, made into the agent's
    /// configuration (`agent_config`).
    #[serde(default)]
    pub thinking: Option<bool>,
    /// Files the arguments refer to, pinned into the run and given to every
    /// arm's agent as an attempt stage's are.
    #[serde(default)]
    pub files: Vec<String>,
    /// A system prompt file appended to the agent's own, the same for every
    /// arm: a candidate trained on records that carry it is served with it.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// The per-trial budget of every arm.
    #[serde(default)]
    pub budget: Option<RunBudget>,
    /// The baseline model's role.
    pub baseline: String,
    /// The comparisons the plan's significance level is divided among (the
    /// candidates of one experiment); the plan's own setting, else one.
    #[serde(default)]
    pub comparisons: Option<u32>,
    /// What the evaluation measures the candidate for.
    #[serde(default)]
    pub purpose: Purpose,
}

fn retention_margin() -> f64 {
    0.05
}

/// `promotion`: what the run decides about its candidates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PromotionParams {
    /// Promote the best candidate that meets every requirement.
    #[serde(default)]
    pub promote: bool,
    /// The purposes a promoted candidate must have been evaluated for and
    /// met; all three when unset.
    #[serde(default)]
    pub requires: Option<Vec<Purpose>>,
    /// How far below the baseline a retention evaluation's pass rate may
    /// fall before the candidate counts as having lost it, beside a loss the
    /// plan's sign test finds significant.
    #[serde(default = "retention_margin")]
    pub retention_margin: f64,
    /// The generations the divergence alarm reads a trend over: a candidate
    /// whose target pass rate rises across them while its transfer pass
    /// rate stays flat is not promoted.
    #[serde(default = "divergence_window")]
    pub divergence_window: usize,
    /// The largest share of an evaluation's slots that the infrastructure may
    /// have left uncounted for its paired test to still decide a promotion.
    /// Unset, any uncounted slot leaves the evaluation inconclusive (the
    /// sign test's own rule); set (a run's registered infrastructure bound,
    /// such as 0.02), an evaluation within it is judged on the slots both
    /// arms counted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_unpaired_share: Option<f64>,
}

fn divergence_window() -> usize {
    3
}

impl PromotionParams {
    /// The purposes a promoted candidate must have met.
    #[must_use]
    pub fn required(&self) -> Vec<Purpose> {
        self.requires
            .clone()
            .unwrap_or_else(|| Purpose::ALL.to_vec())
    }
}

/// The operation names.
pub mod names {
    /// `tasks.pin`.
    pub const PIN: &str = "tasks.pin";
    /// `attempt.collect`.
    pub const ATTEMPTS: &str = "attempt.collect";
    /// `attempt.import`.
    pub const IMPORT: &str = "attempt.import";
    /// `dataset.import`.
    pub const IMPORT_DATASET: &str = "dataset.import";
    /// `dataset.text`.
    pub const TEXT_DATASET: &str = "dataset.text";
    /// `dataset.project`.
    pub const PROJECT: &str = "dataset.project";
    /// `dataset.extend`.
    pub const EXTEND_DATASET: &str = "dataset.extend";
    /// `model.train`.
    pub const TRAIN: &str = "model.train";
    /// `evaluation`.
    pub const EVALUATION: &str = "evaluation";
    /// `promotion`.
    pub const PROMOTION: &str = "promotion";
    /// `harness.search`.
    pub const HARNESS_SEARCH: &str = "harness.search";
    /// `task.mutate`.
    pub const MUTATE: &str = "task.mutate";
}

/// `params` as `P`, or why not.
///
/// # Errors
/// An unknown, missing or ill-typed parameter.
pub fn params<P: DeserializeOwned>(params: &Value) -> Result<P, String> {
    serde_json::from_value(params.clone()).map_err(|e| e.to_string())
}

fn port(name: &str, kind: ArtifactKind) -> Port {
    Port {
        name: name.into(),
        kind,
        many: false,
        optional: false,
    }
}

/// A built-in operation: its contract, and its parameters' type.
struct Builtin<P> {
    name: &'static str,
    /// Raised whenever what the operation decides or writes changes, so a
    /// product an earlier revision computed is never reused as this one's.
    revision: u32,
    summary: &'static str,
    inputs: Vec<Port>,
    output: Port,
    reproducibility: Reproducibility,
    isolation: Isolation,
    roles: fn(&P) -> Vec<String>,
}

impl<P: JsonSchema + DeserializeOwned + Send + Sync> OperationSpec for Builtin<P> {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: self.name.into(),
            revision: self.revision,
            summary: self.summary.into(),
            inputs: self.inputs.clone(),
            outputs: vec![self.output.clone()],
            parameters: serde_json::to_value(schema_for!(P)).unwrap_or(Value::Null),
            reproducibility: self.reproducibility,
            isolation: self.isolation,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params::<P>(value).map(|_| ())
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        params::<P>(value)
            .map(|p| (self.roles)(&p))
            .unwrap_or_default()
    }
}

/// Every built-in operation.
#[must_use]
pub fn registry() -> Registry {
    Registry::default()
        .with(crate::agent_op::Agent)
        .with(crate::failures_op::Failures)
        .with(crate::curriculum_op::Select)
        .with(crate::practice_forward::Propose)
        .with(crate::practice_ops::Reproduce)
        .with(crate::practice_ops::Describe)
        .with(crate::practice_ops::Final)
        .with(crate::rlvr_op::Rlvr)
        .with(crate::run::online::Online)
        .with(crate::harness_op::HarnessOp)
        .with(crate::source_ops::Prepare)
        .with(crate::source_ops::Split)
        .with(crate::collection_ops::Flatten)
        .with(crate::collection_ops::Split)
        .with(crate::knowledge_ops::Ingest)
        .with(crate::knowledge_ops::Admit)
        .with(crate::knowledge_ops::Query)
        .with(crate::task_ops::Generate)
        .with(crate::task_ops::Answer)
        .with(crate::judge_ops::Calibrate)
        .with(crate::export_op::Export)
        .with(crate::env_ops::Build)
        .with(crate::env_ops::Qualify)
        .with(Builtin::<PinParams> {
            name: names::PIN,
            revision: 1,
            summary: "pin a collection's tasks (one split) into the run",
            inputs: vec![port("collection", ArtifactKind::Files)],
            output: port("tasks", ArtifactKind::Tasks),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
            roles: |_| Vec::new(),
        })
        .with(Builtin::<AttemptParams> {
            name: names::ATTEMPTS,
            revision: 1,
            summary: "agents attempt tasks; every attempt graded by the one classifier",
            inputs: vec![
                port("tasks", ArtifactKind::Tasks),
                Port {
                    many: true,
                    optional: true,
                    ..port("unsolved_by", ArtifactKind::Attempts)
                },
                Port {
                    many: true,
                    optional: true,
                    ..port("solved_by", ArtifactKind::Attempts)
                },
                Port {
                    optional: true,
                    ..port("briefs", ArtifactKind::Files)
                },
                Port {
                    optional: true,
                    ..port("continue_from", ArtifactKind::Attempts)
                },
            ],
            output: port("attempts", ArtifactKind::Attempts),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
            roles: |p| p.model.iter().cloned().collect(),
        })
        .with(Builtin::<ImportParams> {
            name: names::IMPORT,
            revision: 1,
            summary: "the trials of Harbor jobs run elsewhere, matched to the pinned tasks and \
                      graded by the one classifier; runs nothing",
            inputs: vec![
                port("tasks", ArtifactKind::Tasks),
                Port {
                    many: true,
                    ..port("jobs", ArtifactKind::Files)
                },
            ],
            output: port("attempts", ArtifactKind::Attempts),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
            roles: |_| Vec::new(),
        })
        .with(Builtin::<ImportDatasetParams> {
            name: names::IMPORT_DATASET,
            revision: 1,
            summary: "training records made elsewhere (a directory of train.jsonl and \
                      validation.jsonl), carried over unchanged as a dataset",
            inputs: vec![port("records", ArtifactKind::Files)],
            output: port("dataset", ArtifactKind::Dataset),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
            roles: |p| vec![p.target.clone()],
        })
        .with(Builtin::<ExtendDatasetParams> {
            name: names::EXTEND_DATASET,
            revision: 1,
            summary: "new verified records added to an existing dataset only when they are a \
                      new solution of their task, a task's side never changing",
            inputs: vec![
                port("base", ArtifactKind::Dataset),
                port("candidates", ArtifactKind::Dataset),
            ],
            output: port("dataset", ArtifactKind::Dataset),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
            roles: |p| vec![p.target.clone()],
        })
        .with(Builtin::<MutateParams> {
            name: names::MUTATE,
            revision: 1,
            summary: "a revision of a repository made into Harbor tasks by its own tests",
            inputs: Vec::new(),
            output: port("tasks", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
            roles: |_| Vec::new(),
        })
        .with(Builtin::<HarnessSearchParams> {
            name: names::HARNESS_SEARCH,
            revision: 2,
            summary: "candidates from a harness's mutation space, each run on the tasks; the \
                      one that verifiably beats the baseline",
            inputs: vec![port("tasks", ArtifactKind::Tasks)],
            output: port("harness", ArtifactKind::Harness),
            reproducibility: Reproducibility::Seeded,
            isolation: Isolation::Any,
            roles: |p| vec![p.model.clone()],
        })
        .with(Builtin::<TextDatasetParams> {
            name: names::TEXT_DATASET,
            revision: 2,
            summary:
                "documents as a continued-pretraining dataset, each text once, cut to fit a block",
            inputs: vec![port("documents", ArtifactKind::Files)],
            output: port("dataset", ArtifactKind::Dataset),
            reproducibility: Reproducibility::Seeded,
            isolation: Isolation::Any,
            roles: |p| vec![p.target.clone()],
        })
        .with(Builtin::<ProjectParams> {
            name: names::PROJECT,
            revision: 1,
            summary: "project attempts, or answers made in process, into training records",
            inputs: vec![
                Port {
                    many: true,
                    optional: true,
                    ..port("attempts", ArtifactKind::Attempts)
                },
                Port {
                    many: true,
                    optional: true,
                    ..port("answers", ArtifactKind::Files)
                },
                Port {
                    optional: true,
                    ..port("tasks", ArtifactKind::Tasks)
                },
            ],
            output: port("dataset", ArtifactKind::Dataset),
            reproducibility: Reproducibility::Seeded,
            isolation: Isolation::Any,
            roles: |p| vec![p.target.clone()],
        })
        .with(Builtin::<TrainParams> {
            name: names::TRAIN,
            revision: 1,
            summary: "train one candidate from a base through the training engine",
            inputs: vec![
                port("dataset", ArtifactKind::Dataset),
                Port {
                    many: true,
                    optional: true,
                    ..port("replay", ArtifactKind::Dataset)
                },
            ],
            output: port("model", ArtifactKind::Model),
            reproducibility: Reproducibility::Seeded,
            isolation: Isolation::Any,
            roles: |p| {
                std::iter::once(p.base.clone())
                    .chain(p.start.clone())
                    .collect()
            },
        })
        .with(Builtin::<EvaluationParams> {
            name: names::EVALUATION,
            revision: 1,
            summary: "evaluate a candidate against a baseline under an evaluation plan",
            inputs: vec![
                port("candidate", ArtifactKind::Model),
                Port {
                    optional: true,
                    ..port("tasks", ArtifactKind::Tasks)
                },
            ],
            output: port("evaluation", ArtifactKind::Evaluation),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
            roles: |p| vec![p.baseline.clone()],
        })
        .with(Builtin::<PromotionParams> {
            name: names::PROMOTION,
            revision: 2,
            summary: "record every decision and promote the best improved candidate",
            inputs: vec![Port {
                many: true,
                ..port("evaluations", ArtifactKind::Evaluation)
            }],
            output: port("release", ArtifactKind::Release),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
            roles: |_| Vec::new(),
        })
}
