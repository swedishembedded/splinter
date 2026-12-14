// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data curation in which every
// derived trajectory leads back to the trial it came from, for its clients.
// If your team needs expertise in curating agent trajectories for training,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! The grammar of `derive`: what is derived from a run's trials through the
//! factory's own mechanisms.

use std::path::PathBuf;

use clap::{Args, Subcommand};

/// `derive ...`.
#[derive(Debug, Subcommand)]
pub enum DeriveCommand {
    /// Exclude a trial from every later dataset that reads the project's
    /// review file (`reviews: reviews/decisions.jsonl` on a dataset): a
    /// rejection naming the trial and its trace, appended to that file. The
    /// run and its datasets are not changed; an approval of the same trial
    /// admits it again.
    Exclude {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The attempt stage.
        #[arg(long, value_name = "STAGE")]
        stage: String,
        /// The trial's slot (`pass/task/index`).
        #[arg(long, value_name = "SLOT")]
        slot: String,
        /// Why, in the reviewer's words.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        /// Who decided (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        reviewer: Option<String>,
    },
    /// Approve a trial in the project's review file: an approval naming the
    /// trial and its trace, which admits a trial an earlier rejection
    /// excluded and is the person's label curation reads. The run and its
    /// datasets are not changed.
    Approve {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The attempt stage.
        #[arg(long, value_name = "STAGE")]
        stage: String,
        /// The trial's slot (`pass/task/index`).
        #[arg(long, value_name = "SLOT")]
        slot: String,
        /// Why, in the reviewer's words.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        /// Who decided (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        reviewer: Option<String>,
    },
    /// Continue chosen failed trials from where they went wrong, in a fork of
    /// their run: the recipe with the fork-correction stages added for those
    /// trials' tasks (attempts.failures, an agent stage that locates each fork
    /// point, an attempt stage given continue_from), carried out at once, or
    /// as a detached job with --detach.
    /// With --solved-alone, a dataset also writes each continuation as what
    /// should have happened (continued: counterfactual).
    Corrections(Box<CorrectionsArgs>),
}

/// `derive corrections`.
#[derive(Debug, Args)]
pub struct CorrectionsArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The attempt stage of the trials.
    #[arg(long, value_name = "STAGE")]
    pub stage: String,
    /// A trial to continue, by slot (repeat for more): the last failed
    /// attempt of its task in the stage.
    #[arg(long = "slot", value_name = "SLOT", required = true)]
    pub slots: Vec<String>,
    /// The model role that locates where each attempt went wrong.
    #[arg(long, value_name = "ROLE")]
    pub teacher: String,
    /// The locating instruction, a file of the task repository.
    #[arg(long, value_name = "FILE")]
    pub instruction: String,
    /// The JSON Schema of a fork point (`keep_through`, `guidance`), a file
    /// of the task repository.
    #[arg(long, value_name = "FILE")]
    pub output_schema: String,
    /// The model role that continues (default: the stage's own).
    #[arg(long, value_name = "ROLE")]
    pub model: Option<String>,
    /// The continuation's seed; a fresh one is drawn and printed when none
    /// is given.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// An attempt stage that ran the continued tasks' later steps alone
    /// (repeat for more): also write the continuations as what should have
    /// happened.
    #[arg(long, value_name = "STAGE")]
    pub solved_alone: Vec<String>,
    /// With --solved-alone: the model role the counterfactual records are
    /// for (default: the stage's model).
    #[arg(long, value_name = "ROLE", requires = "solved_alone")]
    pub target: Option<String>,
    /// The derived run's directory.
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Make the fork here, then carry it out as a detached job (`splinter
    /// resume DIR` with this command's global flags) and return once it is
    /// launched, as `run --detach` does; `splinter project status` follows
    /// it, and `splinter project recover` restarts it if it dies.
    #[arg(long)]
    pub detach: bool,
}
