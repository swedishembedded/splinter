// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The grammar of the counterfactual verbs of `trajectories`: a recorded
//! trajectory transformed at a branch point, run, compared and chosen.

use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};

use super::trajectories::TrialArgs;

/// How a counterfactual is run once made.
#[derive(Clone, Debug, Args)]
pub struct RunArgs {
    /// The run's directory (default: beside the source run, named for the
    /// counterfactual).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// The model role that continues (default: the trial's stage's).
    #[arg(long, value_name = "ROLE")]
    pub model: Option<String>,
    /// The run's seed; a fresh one is drawn and printed when none is given.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// Make it, then start its run as a detached job and return once it is
    /// launched; its verdict is recorded when it ends.
    #[arg(long, conflicts_with = "no_run")]
    pub detach: bool,
    /// Make it and do not run it (`trajectories replay ID` runs it later).
    #[arg(long)]
    pub no_run: bool,
    /// Who decides (default: this controller's owner name).
    #[arg(long, value_name = "NAME")]
    pub author: Option<String>,
}

/// Which side of a counterfactual trains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum TrainsArg {
    /// The recorded trial alone.
    Original,
    /// The derived execution alone.
    Derived,
    /// Both.
    Both,
}

/// The counterfactual verbs of `trajectories`.
#[derive(Debug, Subcommand)]
pub enum CounterfactualCommand {
    /// Branch a trial's trajectory at a message: a counterfactual that keeps
    /// the history up to it, then run (the kept tool calls again in the
    /// task's environment, the agent on from there, the task's verifier on
    /// the end); the trial is not changed.
    Branch {
        #[command(flatten)]
        trial: TrialArgs,
        /// The step the branch keeps through.
        #[arg(long, value_name = "N")]
        step: u64,
        /// Why.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        #[command(flatten)]
        run: RunArgs,
    },
    /// Transform a trial's trajectory into a counterfactual, then run it:
    /// branch, correct-action, replace-tool-call, remove-redundant,
    /// remove-instructions, alternative-solution, inject-fault, shorten or
    /// generate-correction, each at the steps its kind takes.
    Transform {
        #[command(flatten)]
        trial: TrialArgs,
        /// The transformation.
        #[arg(long, value_name = "KIND")]
        kind: String,
        /// A step it names (repeat for more): its branch point, the first and
        /// last of a span, or the steps it removes.
        #[arg(long = "step", value_name = "N")]
        steps: Vec<u64>,
        /// correct-action: the action in the failed one's place, a YAML or
        /// JSON message `{role: assistant, content, tool_calls: [{name,
        /// arguments}]}`; replace-tool-call: the calls, a list of `{name,
        /// arguments}`.
        #[arg(long, value_name = "FILE")]
        message: Option<PathBuf>,
        /// inject-fault: what the failure says (default: the tool returned an
        /// error and changed nothing).
        #[arg(long, value_name = "TEXT")]
        failure: Option<String>,
        /// generate-correction: the model role that writes the guidance.
        #[arg(long, value_name = "ROLE")]
        teacher: Option<String>,
        /// Why.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        #[command(flatten)]
        run: RunArgs,
    },
    /// Generate a correction at a failed step of a failed trial: a teacher
    /// writes the guidance there, held to that step, and the attempt is
    /// continued and verified as a fork correction of this trial alone.
    Correct {
        #[command(flatten)]
        trial: TrialArgs,
        /// The failed step.
        #[arg(long, value_name = "N")]
        step: u64,
        /// The model role that writes the guidance.
        #[arg(long, value_name = "ROLE")]
        teacher: String,
        /// Why.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        #[command(flatten)]
        run: RunArgs,
    },
    /// A trial's counterfactuals: each transformation and branch point, its
    /// runs, evidence class and which side trains.
    Counterfactuals {
        #[command(flatten)]
        trial: TrialArgs,
    },
    /// A counterfactual beside its source: actions, messages, tokens and
    /// verification of the recorded trial and of its derived execution.
    Compare {
        /// The counterfactual's content identifier.
        #[arg(value_name = "ID")]
        id: String,
    },
    /// Choose which side of a counterfactual trains: approvals and
    /// rejections of both trials in the project's review file
    /// (`reviews/decisions.jsonl`), which a dataset honours through its
    /// `reviews`. The derived side trains only once a run of it passed.
    Choose {
        /// The counterfactual's content identifier.
        #[arg(value_name = "ID")]
        id: String,
        /// What trains.
        #[arg(long, value_enum, value_name = "SIDE")]
        train: TrainsArg,
        /// Why.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        /// Who decides (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Ask a model which counterfactuals would make one trial's trajectory a
    /// better example: kept as a proposal (`trajectories/proposals.jsonl`)
    /// until a person accepts it. Carried out in this process.
    Propose {
        #[command(flatten)]
        trial: TrialArgs,
        /// The model the proposing role is bound to (`brain:Qwen/Qwen3-4B`).
        #[arg(long, value_name = "REF")]
        model: String,
        /// Who asks (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// The project's counterfactual proposals (of one trial when named),
    /// each transformation with the counterfactual made when it was
    /// accepted.
    Proposals {
        /// A run directory: list only the proposals of its trial named by
        /// --stage and --slot.
        #[arg(value_name = "RUN", requires_all = ["stage", "slot"])]
        run: Option<PathBuf>,
        /// The attempt stage.
        #[arg(long, value_name = "STAGE")]
        stage: Option<String>,
        /// The slot.
        #[arg(long, value_name = "SLOT")]
        slot: Option<String>,
    },
    /// Accept a proposal, or one transformation of it: each becomes a
    /// counterfactual of its trial that names the proposal (run it with
    /// `trajectories replay ID`).
    Accept {
        /// The proposal's identity.
        #[arg(value_name = "PROPOSAL")]
        proposal: String,
        /// The transformation accepted, by its place (default: every one).
        #[arg(long, value_name = "N")]
        index: Option<usize>,
        /// Who accepts (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Counterfactuals over every trajectory of the project's runs that a
    /// filter keeps: a model's proposals (--propose), or a transformation
    /// that names no message applied to each (--apply). One factory item per
    /// trajectory; stopped, the same command continues without doing one
    /// twice.
    Batch(BatchArgs),
}

/// `trajectories batch`.
#[derive(Debug, Args)]
pub struct BatchArgs {
    /// The model the proposing role is bound to.
    #[arg(
        long,
        value_name = "REF",
        required_unless_present = "apply",
        conflicts_with = "apply"
    )]
    pub propose: Option<String>,
    /// The transformation applied to each (alternative-solution).
    #[arg(long, value_name = "KIND", requires = "reason")]
    pub apply: Option<String>,
    /// Why (with --apply).
    #[arg(long, value_name = "TEXT")]
    pub reason: Option<String>,
    /// Keep the trajectories whose fields match, as `trajectories list
    /// --filter` does.
    #[arg(long, value_name = "TERMS", default_value = "")]
    pub filter: String,
    /// How many trajectories are done at once.
    #[arg(long, value_name = "N", default_value_t = splinter_sdk::counterfactuals::DEFAULT_CONCURRENCY)]
    pub concurrency: usize,
    /// Start the batch's run as a detached job and return once it is
    /// launched.
    #[arg(long)]
    pub detach: bool,
    /// Who asks (default: this controller's owner name).
    #[arg(long, value_name = "NAME")]
    pub author: Option<String>,
}
