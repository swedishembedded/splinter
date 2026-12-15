// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training datasets whose every
// parameter is checked before a run spends anything, for its clients. If your
// team needs expertise in machine-learning data pipelines then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The typed parameters of the dataset operations: `dataset.import`,
//! `dataset.extend`, `dataset.text` and `dataset.project`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// `dataset.import`: training records made elsewhere, as a dataset
/// ([`crate::run::dataset_import`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportDatasetParams {
    /// The model role the records are for.
    pub target: String,
    /// The longest record, in the target's tokens, when bounded: a longer
    /// one is excluded and listed.
    #[serde(default)]
    pub max_block: Option<u64>,
    /// The records keep the target's reasoning (it is trained to reason
    /// before it answers); off: no-think mode, and a record that carries
    /// reasoning is refused.
    #[serde(default)]
    pub thinking: bool,
    /// What the caller states about the records' terms (training on them,
    /// commercial use, passing on what is built), carried by the dataset
    /// and by a release trained on it; unstated when not given, and such a
    /// release is not published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_policy: Option<splinter_core::terms::UsagePolicy>,
}

/// `dataset.extend`: new records admitted into an existing dataset only as
/// new solutions of their task ([`crate::run::dataset_extend`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExtendDatasetParams {
    /// The model role the dataset is for.
    pub target: String,
    /// The most records a task has in the result, the base's included.
    #[serde(default = "four")]
    pub per_task: usize,
    /// Argument names left out when two solutions' tool calls are compared:
    /// the free text a call carries beside what it does (a stated intent).
    #[serde(default)]
    pub ignore_call_arguments: Vec<String>,
    /// Prefixes taken off a record's task id (its `metadata.task`, or its `metadata.group` when it has no task)
    /// to make the key two datasets compare tasks by: records written from a benchmark and records projected from a
    /// run name one task in different ways (`swedishembedded/vim-001-x`, `train/001-x`). A prefix is taken off
    /// repeatedly, in the order given, until none applies.
    #[serde(default)]
    pub task_prefixes: Vec<String>,
    /// The share, in percent, of the tasks new to the base that are held out
    /// (as whole tasks). A task the base already has stays on its side.
    #[serde(default = "ten")]
    pub holdout_percent: u8,
    /// The seed the held-out draw of a new task is made by; keep the base's.
    pub holdout_seed: u64,
}

fn four() -> usize {
    4
}
fn ten() -> u8 {
    10
}

/// How a text dataset holds documents out for validation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DocumentSplit {
    /// The share of documents held out, in percent.
    pub percent: u32,
}

/// `dataset.text`: documents as a continued-pretraining dataset
/// ([`crate::run::dataset_text`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextDatasetParams {
    /// The model role the records are for.
    pub target: String,
    /// How documents are held out for validation; none when unset. A
    /// document of a prepared corpus is held out with the family of its
    /// editions.
    #[serde(default)]
    pub validation: Option<DocumentSplit>,
    /// The longest record, in the target's tokens, when bounded: a document
    /// longer than that is several records, cut at section, paragraph,
    /// sentence and last character boundaries, each within the bound and
    /// together the whole document.
    #[serde(default)]
    pub max_block: Option<u64>,
    /// The seed the held-out documents are drawn by.
    pub seed: u64,
}

/// Which side of a developer's sessions a `dataset.sessions` stage projects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SessionSide {
    /// The sessions learned from.
    Train,
    /// The sessions measured during development.
    Development,
    /// The sessions held for examination.
    Exam,
}

/// A negative control a `dataset.sessions` stage makes in place of the real
/// training records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SessionControl {
    /// Every supervised action moved into another record's conversation:
    /// the same actions learned, none where it was taken.
    ShuffledTargets,
}

/// How `dataset.sessions` writes the corrections a person made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SessionCorrections {
    /// Only the corrections that worked, each as the request followed by
    /// what the agent did once corrected
    /// ([`splinter_data::observed::counterfactuals`]).
    Counterfactual,
}

/// `dataset.sessions`: a developer's recorded sven sessions as a supervised
/// dataset of the agent's actions ([`crate::run::dataset_sessions`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionsDatasetParams {
    /// The model role the records are for.
    pub target: String,
    /// Which side's sessions the dataset holds.
    pub side: SessionSide,
    /// Which side's sessions are its validation records, when any.
    #[serde(default)]
    pub validation: Option<SessionSide>,
    /// The most validation records kept, a sample drawn by `seed`: scoring
    /// every record of a long development window costs a training run hours.
    #[serde(default)]
    pub validation_records: Option<usize>,
    /// The seed of the project hash that puts a session on its side.
    pub seed: u64,
    /// Share of projects, in percent, on the development side.
    #[serde(default)]
    pub development_percent: u8,
    /// Share of projects, in percent, on the exam side.
    #[serde(default)]
    pub exam_percent: u8,
    /// Sessions started at or after this UTC time (RFC 3339), and before
    /// `exam_from`, are on the development side.
    #[serde(default)]
    pub development_from: Option<String>,
    /// Sessions started at or after this UTC time (RFC 3339) are on the exam
    /// side.
    #[serde(default)]
    pub exam_from: Option<String>,
    /// The longest record, in the target's tokens, when bounded: a longer
    /// conversation is cut into windows that each keep its instruction.
    #[serde(default)]
    pub max_block: Option<u64>,
    /// A negative control in place of the real training records; the
    /// validation records stay real.
    #[serde(default)]
    pub control: Option<SessionControl>,
    /// Write the corrections that worked as what should have happened, and
    /// nothing else of the sessions; every good action as it happened when
    /// not given.
    #[serde(default)]
    pub corrections: Option<SessionCorrections>,
    /// Remove the secrets recognised in the sessions before anything is made
    /// of them ([`splinter_knowledge::redact`]). Off unless asked for: the
    /// filter recognises shapes, and takes ordinary words about a password
    /// for one.
    #[serde(default)]
    pub redact: bool,
    /// What is stated about sessions that carry no usage record, such as the
    /// operator's own; a session with a record keeps the record's terms,
    /// which this can only narrow. Without it such a session is under unknown
    /// terms, and a dataset that holds one cannot be trained on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_policy: Option<splinter_core::terms::UsagePolicy>,
    /// Grant references withdrawn: a session whose usage record names one is
    /// left out and counted (`withdrawn` among the exclusions). A run does not
    /// read the workspace's withdrawal record, so the list is the recipe's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub withdrawn_grants: Vec<String>,
    /// Session files withdrawn, by the SHA-256 of their bytes: each is left
    /// out and counted like a withdrawn grant's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub withdrawn_sessions: Vec<splinter_core::digest::Digest>,
}

fn sft() -> String {
    "sft".into()
}
fn verified_success() -> String {
    "verified-success".into()
}
fn native_sft() -> String {
    "native-sft".into()
}
fn by_task() -> String {
    "task".into()
}

/// How validation records are held out.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidationSplit {
    /// Group records by this before splitting (`task`, `task_family`).
    #[serde(default = "by_task")]
    pub group_by: String,
    /// The fraction of groups held out, in percent.
    pub percent: u32,
}

/// The objectives `dataset.project` projects attempts for.
pub const OBJECTIVES: &[&str] = &[
    "sft",
    "preference",
    "feedback",
    "policy-gradient",
    "distill",
    "retrieval",
];

/// How a preference dataset pairs attempts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreferenceOptions {
    /// The most pairs one task (by one policy) gives, drawn by the stage's
    /// seed when it has more; every pair when unset.
    #[serde(default)]
    pub pairs_per_task: Option<usize>,
}

/// How a policy-gradient dataset rewards an attempt beyond its grade.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RewardOptions {
    /// Behaviour metrics of an attempt (`loop`: a loop watchdog ended it; `repeat_after_error`: the share of the
    /// calls after a failed call that repeated it) and, for each, the percent of a pass's reward it costs the
    /// attempt at 1, whatever the attempt's outcome.
    #[serde(default)]
    pub penalties_percent: std::collections::BTreeMap<String, u32>,
}

/// Which assistant actions of an SFT record are supervised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Supervise {
    /// Every action of the agent.
    #[default]
    All,
    /// Every action but one whose tool calls were all answered with an error:
    /// that one stays in the context, unsupervised. The action that recovers
    /// and the final answer stay supervised.
    Productive,
}

/// Which admitted trials of a task an SFT dataset keeps when it keeps only
/// `per_task` of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Prefer {
    /// The trials with the fewest actions, ties drawn by the stage's seed.
    #[default]
    FewestActions,
    /// Trials drawn by the stage's seed.
    Random,
}

/// The weakest verdict a projection of answers admits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MinStrength {
    /// What code decided: a formal comparison, an executed check. Never a
    /// judge's opinion.
    #[default]
    Formal,
    /// Also a calibrated judge's pass: an opinion measured precise enough
    /// to stand, whose record names the calibration.
    Judged,
}

/// How a policy-gradient dataset writes an attempt's agent session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Sessions {
    /// One record per action (per model call), each in the context its call
    /// was sent.
    #[default]
    PerCall,
    /// One record per session when it is append-only and every action
    /// carries its exact sampled tokens (every later prompt the earlier
    /// prompt, its sampled answer and the turns between): the shared context
    /// is forwarded once and, trained with `pack_answers`, the gradient is
    /// the per-call records' under `loss_agg: token-sum` (`seq-mean` weighs
    /// sessions alike). A session that is not, or whose merged sequence is
    /// longer than `max_block`, is written one record per action and counted
    /// under why.
    Merged,
}

/// A negative control an SFT dataset is built as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Control {
    /// Each record's task request (its first user message) is the request of
    /// another admitted task, by a derangement of the tasks drawn by the
    /// stage's seed; everything else is the record's own.
    ShuffledRequests,
}

impl Control {
    /// The name a recipe and the manifest give it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::ShuffledRequests => "shuffled-requests",
        }
    }
}

/// `dataset.project`: training records projected from attempts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectParams {
    /// The objective (`sft`, `preference`, `feedback`, `policy-gradient`,
    /// `distill`, `retrieval`).
    #[serde(default = "sft")]
    pub objective: String,
    /// The admission rule of an SFT dataset.
    #[serde(default = "verified_success")]
    pub admission: String,
    /// The projection of an SFT dataset.
    #[serde(default = "native_sft")]
    pub projection: String,
    /// How a preference dataset pairs attempts.
    #[serde(default)]
    pub preference: Option<PreferenceOptions>,
    /// How a policy-gradient dataset rewards an attempt beyond its grade.
    #[serde(default)]
    pub reward: Option<RewardOptions>,
    /// The model role the records are for.
    pub target: String,
    /// The longest record, in the target's tokens, when bounded.
    #[serde(default)]
    pub max_block: Option<u64>,
    /// Train the target to reason before it answers (off: no-think mode).
    #[serde(default)]
    pub thinking: bool,
    /// How validation records are held out.
    #[serde(default)]
    pub validation: Option<ValidationSplit>,
    /// Which actions of an SFT record are supervised (`all`, `productive`).
    #[serde(default)]
    pub supervise: Supervise,
    /// The most admitted trials an SFT dataset keeps of one task; every one
    /// when unset. The others are excluded as `per_task_limit`.
    #[serde(default)]
    pub per_task: Option<usize>,
    /// Which trials `per_task` keeps: `fewest-actions` (the default) or
    /// `random`.
    #[serde(default)]
    pub prefer: Option<Prefer>,
    /// Build the SFT dataset as a negative control (`shuffled-requests`).
    #[serde(default)]
    pub control: Option<Control>,
    /// How a policy-gradient dataset writes an attempt's session:
    /// `per-call` (the default) or `merged`.
    #[serde(default)]
    pub sessions: Sessions,
    /// The weakest verdict of answers a record may rest on (`formal`, the
    /// default, or `judged`).
    #[serde(default)]
    pub min_strength: MinStrength,
    /// A dataset that projects no record is a valid, empty product instead of
    /// a failure: for a dataset whose records may legitimately not exist,
    /// such as the base's own passes a trainer rehearses.
    #[serde(default)]
    pub allow_empty: bool,
    /// How a continued attempt (a fork correction) is written.
    #[serde(default)]
    pub continued: Continued,
    /// A `splinter.review/v1` review file of the task repository, pinned
    /// into the run: a trial it rejects by its trace's digest is left out
    /// (`rejected_in_review`). Only an `sft` dataset reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviews: Option<String>,
    /// A `splinter.annotation/v1` annotation file of the task repository,
    /// pinned into the run: each trial whose trace it committed as a
    /// derived trajectory is projected with that trajectory's dispositions
    /// and edits. Only an `sft` dataset reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<String>,
    /// The evidence classes a record may have (`original`,
    /// `verified-derived`, `unverified-synthetic`); `original` and
    /// `verified-derived` when unset. A record of another class is excluded
    /// as `not_admitted:CLASS`; an `invalid` one never trains.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit: Option<Vec<crate::refine::EvidenceClass>>,
    /// The seed of the split and of every draw the projection makes.
    pub seed: u64,
}

/// How an SFT record of a continued attempt is written. Either way the turn
/// the continuation added is left out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Continued {
    /// The kept steps of the failed attempt as context, the loss on what
    /// followed the correction.
    #[default]
    Context,
    /// What should have happened: the request, then what followed the
    /// correction, the kept steps left out. Only for a task whose later
    /// steps were shown to solve it alone (`solved_alone`).
    Counterfactual,
}
