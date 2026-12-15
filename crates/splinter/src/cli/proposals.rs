// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in curating
// agent tasks for training and evaluation, you can procure our services by
// sending an email to info@swedishembedded.com.

//! `tasks import`, `tasks proposals`, `tasks admit`, `tasks reject` and
//! `tasks vary`: tasks proposed to a project, inspected, then admitted to a
//! collection or rejected; and `dataset train`, a candidate trained on a
//! run's dataset as a fork of the run.

use std::path::PathBuf;

use clap::Args;

/// `tasks import`.
#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true).multiple(false).args([
    "dirs", "run", "from_repository", "from_documents", "from_sessions"
])))]
pub struct ImportTasksArgs {
    /// Harbor task folders, task manifests (`splinter.task/v1`), or
    /// directories holding them.
    #[arg(value_name = "DIR")]
    pub dirs: Vec<PathBuf>,
    /// A run whose generator stage made the tasks (a repository's history
    /// made into tasks, practice written from documents or sessions,
    /// variants of a task), with --stage.
    #[arg(long, value_name = "RUN", requires = "stage")]
    pub run: Option<PathBuf>,
    /// The stage of --run whose committed product holds the tasks.
    #[arg(long, value_name = "STAGE", requires = "run")]
    pub stage: Option<String>,
    /// Make tasks from a git repository whose own tests catch the faults
    /// seeded into it, by a run proposed when it commits.
    #[arg(long, value_name = "PATH")]
    pub from_repository: Option<PathBuf>,
    /// Make tasks from documents (a file or a directory) written by
    /// --author, by a run proposed when it commits.
    #[arg(long, value_name = "PATH", requires = "author")]
    pub from_documents: Option<PathBuf>,
    /// Make tasks from recorded sven sessions (a session store or a copy of
    /// it) written by --author, by a run proposed when it commits.
    #[arg(long, value_name = "PATH", requires = "author")]
    pub from_sessions: Option<PathBuf>,
    /// The commit of --from-repository (a branch, a tag, a hash; default:
    /// HEAD).
    #[arg(long, value_name = "REV", requires = "from_repository")]
    pub revision: Option<String>,
    /// The most tasks --from-repository keeps (default: the generator's
    /// bound).
    #[arg(long, value_name = "N", requires = "from_repository")]
    pub max_tasks: Option<usize>,
    /// The model that writes tasks from documents or sessions
    /// (`brain:Qwen/Qwen3-8B`).
    #[arg(long, value_name = "REF")]
    pub author: Option<String>,
    /// Remove the secrets the filter recognises from every session before
    /// the author is shown it.
    #[arg(long, requires = "from_sessions")]
    pub redact: bool,
    /// The usage policy of a session without a usage record of its own
    /// (`redistributable` for your own sessions); such a session is left
    /// out without it.
    #[arg(long, value_name = "POLICY", requires = "from_sessions")]
    pub usage_policy: Option<String>,
    /// The environment file the tasks of documents or sessions run in,
    /// relative to the project (default: environments/default.yaml).
    #[arg(long, value_name = "FILE")]
    pub environment: Option<String>,
    /// The seed a repository's held-out families are drawn by (drawn and
    /// printed when not given).
    #[arg(long, value_name = "N", requires = "from_repository")]
    pub seed: Option<u64>,
    /// The run directory (default: runs/import-HEX, named by the generated
    /// recipe).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// Print the generated recipe and its plan, and run nothing.
    #[arg(long)]
    pub plan: bool,
    /// Carry the run out in this process, to its end; without it the run
    /// is a detached job. Either way its tasks are proposed when it
    /// commits.
    #[arg(long)]
    pub wait: bool,
}

/// `tasks proposals`.
#[derive(Debug, Args)]
pub struct ProposalsArgs {
    /// Also list the proposals admitted or rejected already.
    #[arg(long)]
    pub all: bool,
}

/// `tasks admit`.
#[derive(Debug, Args)]
pub struct AdmitArgs {
    /// The proposal, by its digest or a unique prefix of it.
    #[arg(value_name = "PROPOSAL")]
    pub proposal: String,
    /// The task it becomes: `ID` of collections/tasks.yaml or
    /// `COLLECTION:ID` (default: its proposed id in collections/tasks.yaml).
    #[arg(long = "as", value_name = "TASK")]
    pub task: Option<String>,
}

/// `tasks reject`.
#[derive(Debug, Args)]
pub struct RejectArgs {
    /// The proposal, by its digest or a unique prefix of it.
    #[arg(value_name = "PROPOSAL")]
    pub proposal: String,
    /// Why it is turned down.
    #[arg(long, value_name = "TEXT")]
    pub reason: String,
}

/// `tasks vary`.
#[derive(Debug, Args)]
pub struct VaryArgs {
    /// The task, as `ID` (held by one collection of the project) or
    /// `COLLECTION:ID`.
    #[arg(value_name = "TASK")]
    pub task: String,
    /// The model that writes the variants (`brain:Qwen/Qwen3-8B`).
    #[arg(long, value_name = "REF")]
    pub author: String,
    /// The environment file the variants run in, relative to the project
    /// (default: the task's own).
    #[arg(long, value_name = "FILE")]
    pub environment: Option<String>,
    /// The instruction file the author is given, relative to the project
    /// (default: std:prompts/vary-task@1.md).
    #[arg(long, value_name = "FILE")]
    pub prompt: Option<String>,
    /// The run directory (default: runs/vary-HEX, named by the generated
    /// recipe).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// Print the generated recipe and its plan, and run nothing.
    #[arg(long)]
    pub plan: bool,
    /// Carry the run out in this process, to its end; without it the run
    /// is a detached job. Either way its variants are proposed when it
    /// commits.
    #[arg(long)]
    pub wait: bool,
}

/// `dataset train`.
#[derive(Debug, Args)]
pub struct TrainOnDatasetArgs {
    /// The run whose dataset stage is trained on, relative to the project.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The dataset stage of the run.
    #[arg(value_name = "STAGE")]
    pub dataset: String,
    #[command(flatten)]
    pub trainer: TrainerArgs,
    /// A dataset stage of the run whose records are replayed beside it;
    /// repeat for more.
    #[arg(long, value_name = "STAGE")]
    pub replay: Vec<String>,
    /// The share of the draws that come from the replayed datasets.
    #[arg(long, value_name = "F", requires = "replay")]
    pub replay_share: Option<f64>,
    /// The new run's directory (default: RUN-trained).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// Print the forked recipe, its plan and what brain checked, and run
    /// nothing.
    #[arg(long)]
    pub plan: bool,
}

/// A training run's settings over `model.train`: the base, the method and
/// the trainer's own settings.
#[derive(Debug, Args)]
pub struct TrainerArgs {
    /// The base model (`brain:Qwen/Qwen3-4B`).
    #[arg(long, value_name = "REF")]
    pub base: String,
    /// The method: `lora` (an adapter over the base) or `full` (every weight,
    /// as brain's `full_train`; no rank, and the precision is brain's
    /// `train_precision`).
    #[arg(long, value_name = "METHOD", default_value = "lora")]
    pub method: String,
    /// The adapter's rank (`lora` only).
    #[arg(long, value_name = "N")]
    pub rank: Option<u32>,
    /// The peak learning rate.
    #[arg(long, value_name = "LR")]
    pub learning_rate: Option<f32>,
    /// The budget in optimiser steps.
    #[arg(long, value_name = "N", conflicts_with = "epochs")]
    pub steps: Option<u32>,
    /// The budget in passes over the records, in place of --steps.
    #[arg(long, value_name = "N")]
    pub epochs: Option<f64>,
    /// What the base is held in while an adapter trains (`bf16`, `int8`,
    /// ...); for `full`, what each trained parameter is stored as
    /// (`state=int8,sr=on`).
    #[arg(long, value_name = "FORMAT")]
    pub precision: Option<String>,
    /// The longest training row, in tokens.
    #[arg(long, value_name = "TOKENS")]
    pub max_block: Option<u32>,
    /// Records averaged into one optimiser step.
    #[arg(long, value_name = "N")]
    pub grad_accum: Option<u32>,
    /// Optimiser steps between evaluations of the monitoring records.
    #[arg(long, value_name = "N")]
    pub eval_every: Option<u32>,
    /// Optimiser steps between the saved states an interrupted run continues
    /// from (brain's interval when not given).
    #[arg(long, value_name = "N")]
    pub checkpoint_every: Option<u32>,
    /// The training seed (drawn and printed when not given).
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
}

impl TrainerArgs {
    /// The training form these settings state, over the dataset stage
    /// `dataset`, with the training seed `seed`.
    #[must_use]
    pub fn form(self, dataset: String, seed: u64) -> splinter_sdk::training_form::TrainingForm {
        splinter_sdk::training_form::TrainingForm {
            dataset,
            replay: Vec::new(),
            replay_share: None,
            base: self.base,
            method: self.method,
            rank: self.rank,
            learning_rate: self.learning_rate,
            steps: self.steps,
            epochs: self.epochs,
            precision: self.precision,
            max_block: self.max_block,
            grad_accum: self.grad_accum,
            eval_every: self.eval_every,
            checkpoint_every: self.checkpoint_every,
            seed,
        }
    }
}
