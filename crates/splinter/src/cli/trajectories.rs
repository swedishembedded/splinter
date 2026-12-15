// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The grammar of `trajectories`: refining a run's recorded trajectories
//! message by message in the working directory's project.

use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};

/// A trial, as the query verbs name it.
#[derive(Clone, Debug, Args)]
pub struct TrialArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The attempt stage.
    #[arg(long, value_name = "STAGE")]
    pub stage: String,
    /// The slot, as a trial names it (`pass/task/index`).
    #[arg(long, value_name = "SLOT")]
    pub slot: String,
}

/// Messages of a trial's trajectory.
#[derive(Clone, Debug, Args)]
pub struct MessagesArgs {
    /// A message by its identifier (`DIGEST#STEP`, as `query trial` shows
    /// it); repeat for more.
    #[arg(long = "message", value_name = "ID")]
    pub messages: Vec<String>,
    /// A message by its step id in the trial's trajectory; repeat for more.
    #[arg(long = "step", value_name = "N")]
    pub steps: Vec<u64>,
}

/// What messages are set to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DispositionArg {
    /// In the context and in the loss.
    Supervise,
    /// In the context, out of the loss.
    ContextOnly,
    /// Out of both.
    Omit,
    /// Back to the projection's own decision.
    Restore,
}

/// The dataset settings a preview projects under.
#[derive(Clone, Debug, Args)]
pub struct DatasetArgs {
    /// A `dataset.project` stage of the trial's run whose settings are used.
    #[arg(long, value_name = "STAGE", conflicts_with = "target")]
    pub dataset: Option<String>,
    /// The model the record is for: a role of the run's recipe or a model
    /// reference (`brain:Qwen/Qwen3-4B`), with the other settings below.
    #[arg(long, value_name = "ROLE", required_unless_present = "dataset")]
    pub target: Option<String>,
    /// The projection (default `native-sft`).
    #[arg(long, value_name = "NAME", requires = "target")]
    pub projection: Option<String>,
    /// Supervise as `supervise: productive` does: an action made only of
    /// failed calls is context.
    #[arg(long, requires = "target")]
    pub productive: bool,
    /// Keep the target's reasoning (default: no-think mode).
    #[arg(long, requires = "target")]
    pub thinking: bool,
    /// The longest record the dataset keeps, in the target's tokens.
    #[arg(long, value_name = "N", requires = "target")]
    pub max_block: Option<u64>,
}

/// Which trajectory of a trial is previewed.
#[derive(Clone, Debug, Args)]
pub struct SubjectArgs {
    /// The trajectory under its dispositions, before they are committed.
    #[arg(long, conflicts_with = "derived")]
    pub draft: bool,
    /// A derived trajectory of the trial, by its content identifier.
    #[arg(long, value_name = "ID")]
    pub derived: Option<String>,
}

/// `trajectories ...`.
#[derive(Debug, Subcommand)]
pub enum TrajectoriesCommand {
    /// Every recorded trajectory of the project's runs, one per trial of a
    /// committed attempt stage: task, family, capabilities, agent, model,
    /// status, verification, review, the datasets that admitted it,
    /// interventions and where its refinement stands.
    List {
        /// Keep those whose fields match: `KEY=VALUE` terms (task, family,
        /// capability, agent, model, status, verification, review, dataset,
        /// intervention, refinement), all of which must hold; a task ending
        /// in `/` is a prefix.
        #[arg(long, value_name = "TERMS", default_value = "")]
        filter: String,
        /// How many matching trajectories to skip.
        #[arg(long, value_name = "N", default_value_t = 0)]
        offset: u64,
        /// How many to show.
        #[arg(long, value_name = "N", default_value_t = splinter_sdk::query::DEFAULT_PAGE_SIZE)]
        limit: u64,
    },
    /// Set messages of a trial's trajectory to a disposition (supervise,
    /// context-only, omit, restore), appended to the project's annotation
    /// file (`annotations/messages.jsonl`); a later disposition supersedes an
    /// earlier one, which stays. Prints the trajectory's annotations after.
    Annotate {
        #[command(flatten)]
        trial: TrialArgs,
        #[command(flatten)]
        messages: MessagesArgs,
        /// What they are set to.
        #[arg(long, value_enum, value_name = "DISPOSITION")]
        disposition: DispositionArg,
        /// Why.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        /// Who decides (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Write a note about messages of a trial's trajectory.
    Note {
        #[command(flatten)]
        trial: TrialArgs,
        #[command(flatten)]
        messages: MessagesArgs,
        /// The note.
        #[arg(long, value_name = "TEXT")]
        text: String,
        /// Who writes it (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// A trial's trajectory's annotations: each message's effective
    /// disposition, every event in order, its revision and last commit.
    Annotations {
        #[command(flatten)]
        trial: TrialArgs,
    },
    /// Commit a trial's trajectory's dispositions, with messages replaced or
    /// added, as a derived trajectory (`trajectories/HEX.json`); the
    /// recorded trajectory is not changed.
    Commit {
        #[command(flatten)]
        trial: TrialArgs,
        /// A YAML or JSON list of edits: `{replace: {step, message}}` or
        /// `{insert: {after, message}}`, a message being `{role, content,
        /// tool_calls: [{name, arguments, result}]}`.
        #[arg(long, value_name = "FILE")]
        edits: Option<PathBuf>,
        /// Who commits (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Show a derived trajectory.
    Show {
        /// Its content identifier.
        #[arg(value_name = "ID")]
        id: String,
    },
    /// Project a trial's trajectory (as recorded, its draft, or a derived
    /// one) as the dataset build projects it: the training record, each
    /// message's supervision, the message and token counts, the validation,
    /// the evidence class and what the dataset would exclude it for.
    Preview {
        #[command(flatten)]
        trial: TrialArgs,
        #[command(flatten)]
        subject: SubjectArgs,
        #[command(flatten)]
        dataset: DatasetArgs,
    },
    /// The validation of a preview alone: structural problems, causal
    /// findings and the evidence class. Exits 1 when the record is invalid.
    Validate {
        #[command(flatten)]
        trial: TrialArgs,
        #[command(flatten)]
        subject: SubjectArgs,
        #[command(flatten)]
        dataset: DatasetArgs,
    },
    /// Replay a derived trajectory in a fork of its trial's run: its tool
    /// calls run again through sven in a fresh sandbox, the agent goes on
    /// (from a counterfactual's branch point, after the turn it adds), the
    /// task's verifier grades the end; the verdict is recorded. A generated
    /// correction runs as a fork correction of its trial, its teacher
    /// writing the guidance at its branch point. Carried out in this
    /// process.
    Replay {
        /// The derived trajectory's content identifier.
        #[arg(value_name = "ID")]
        id: String,
        /// The replay's run directory.
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// The model role that continues (default: the trial's stage's).
        #[arg(long, value_name = "ROLE")]
        model: Option<String>,
        /// The model role that writes a generated correction's guidance.
        #[arg(long, value_name = "ROLE")]
        teacher: Option<String>,
        /// The replay attempt's seed; a fresh one is drawn and printed when
        /// none is given.
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
        /// Who asks for it (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
        /// The project the derived trajectory is kept in (default: the
        /// working directory); a replay started as a detached job names it,
        /// as a job runs in its own directory.
        #[arg(long, value_name = "DIR")]
        project: Option<PathBuf>,
    },
    /// The counterfactual verbs.
    #[command(flatten)]
    Counterfactual(super::counterfactual::CounterfactualCommand),
}
