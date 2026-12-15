// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements command-line tools that a script or an agent
// drives as surely as a person, for its clients. If your team needs
// expertise in machine-readable interfaces to learning systems, you can
// procure our services by sending an email to info@swedishembedded.com.

//! `splinter query`: the typed, paginated reads of factory runs.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use splinter_sdk::query::{DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE};

/// Which page of a listing.
#[derive(Clone, Copy, Debug, Args)]
pub struct PageArgs {
    /// The page, from 1.
    #[arg(long, value_name = "N", default_value_t = 1,
        value_parser = clap::value_parser!(u64).range(1..))]
    pub page: u64,
    /// Items per page.
    #[arg(long, value_name = "K", default_value_t = DEFAULT_PAGE_SIZE,
        value_parser = clap::value_parser!(u64).range(1..=MAX_PAGE_SIZE))]
    pub page_size: u64,
}

/// The reads.
#[derive(Debug, Subcommand)]
pub enum QueryCommand {
    /// The project in a directory (default: the working directory): what its
    /// splinter.yaml pins (run roots, state root, job attempt root, bindings),
    /// and every run under its run roots with the verdict `project status`
    /// gives it, why, and the job that runs its controller.
    Project {
        /// The project directory.
        #[arg(value_name = "DIR")]
        dir: Option<PathBuf>,
    },
    /// The run directories under the given roots (default: the working
    /// directory), each with its recipe, its stages by state, when it last
    /// changed and its controller lease.
    Runs {
        /// The roots searched, each to a few levels deep.
        #[arg(value_name = "DIR")]
        roots: Vec<PathBuf>,
    },
    /// A run's stages: each with its operation, state, where its product came
    /// from (ran, reused, imported by fork, halted, waiting, running, failed),
    /// timings and product digest.
    Stages {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
    },
    /// An attempt stage's trials, by page, filtered: terms separated by
    /// spaces, all of which hold, each FIELD OP VALUE with fields grade
    /// (passed, failed, uncounted), status, task, model (= != ~), guided
    /// (true, false), duration (seconds, or with s, m or h), tokens and
    /// interventions (corrections a person sent while it ran) (= != < <= >
    /// >=), for example 'grade=failed duration>5m' or 'interventions>0'.
    Trials {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The attempt stage, or with --arm the evaluation stage.
        #[arg(long, value_name = "STAGE")]
        stage: String,
        /// The evaluation arm whose trials to read, from the product the
        /// evaluation's result names.
        #[arg(long, value_enum, value_name = "ARM")]
        arm: Option<ArmArg>,
        /// Which trials.
        #[arg(long, value_name = "EXPR")]
        filter: Option<String>,
        /// Which page.
        #[command(flatten)]
        page: PageArgs,
    },
    /// One trial with its trace read into steps: role, content, tool calls
    /// with arguments and results, timestamps and usage.
    Trial {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The attempt stage, or with --arm the evaluation stage.
        #[arg(long, value_name = "STAGE")]
        stage: String,
        /// The evaluation arm the trial is of.
        #[arg(long, value_enum, value_name = "ARM")]
        arm: Option<ArmArg>,
        /// The slot, as a trial names it (`pass/task/index`).
        #[arg(long, value_name = "SLOT")]
        slot: String,
        /// An earlier attempt at the slot (default: the one that finished
        /// it).
        #[arg(long, value_name = "N")]
        attempt: Option<u32>,
        /// Which page of the trace's steps.
        #[command(flatten)]
        page: PageArgs,
    },
    /// A dataset stage's records, by page, each with the trial, slot and
    /// trace it was made from and which messages it supervises.
    Records {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The dataset stage.
        #[arg(long, value_name = "NAME")]
        dataset: String,
        /// The validation records instead of the training records.
        #[arg(long)]
        validation: bool,
        /// Which page.
        #[command(flatten)]
        page: PageArgs,
    },
    /// A training stage's progress: each step brain reported, committed or
    /// still training.
    Progress {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The training stage.
        #[arg(long, value_name = "STAGE")]
        stage: String,
        /// Which page of the points.
        #[command(flatten)]
        page: PageArgs,
    },
    /// A run's evaluations: decision, arms, paired outcomes and the interval
    /// of the per-task difference (a protected one's signed aggregate).
    Evaluations {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The seed of the bootstrap intervals; a fresh one is drawn and
        /// printed when none is given.
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// Two or more runs compared evaluation by evaluation: each run's
    /// measures with their intervals, and for every pair of runs either the
    /// candidates paired per task or every difference (task set, plan, seed,
    /// baseline, the candidate's base, protocol) that makes them
    /// incomparable.
    Compare {
        /// The run directories.
        #[arg(value_name = "RUN", required = true, num_args = 2..)]
        runs: Vec<PathBuf>,
        /// The seed of the bootstrap intervals; a fresh one is drawn and
        /// printed when none is given.
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// Where a run ran, as its records say: the jobs that ran its controller
    /// (launcher, nodes, ranks, every attempt's state), each training
    /// stage's devices, the brain servers its stages reached and its
    /// baseline record; a kind it recorded nothing of says so. Nothing is
    /// sampled live.
    Compute {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
    },
    /// What each candidate of a run cost: its training stage's devices and
    /// its arm of every evaluation of it (attempts, tokens, provider cost,
    /// seconds); a total any trial did not record is absent, never 0.
    Costs {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
    },
    /// A loop's generations (`splinter loop run --out DIR`): each
    /// generation's run, release, what it decided on its own held-out tasks
    /// and on retention, and its evaluations.
    Loop {
        /// The loop's directory.
        #[arg(value_name = "DIR")]
        dir: PathBuf,
        /// The seed of the bootstrap intervals; a fresh one is drawn and
        /// printed when none is given.
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// A study's arms (`splinter study run STUDY --out DIR`) in its order:
    /// each cell with the axis values that make it, its run once run, and
    /// its evaluations.
    Study {
        /// The study, relative to the task repository.
        #[arg(value_name = "STUDY")]
        study: PathBuf,
        /// The study's directory.
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// The seed of the bootstrap intervals; a fresh one is drawn and
        /// printed when none is given.
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// A probe's result (`splinter probe RUN --out DIR`), read again from its
    /// run and the run it forked: whether the knob moved its variable, and
    /// each evaluation, probe against control.
    Probe {
        /// The probe's run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The seed of the bootstrap intervals; a fresh one is drawn and
        /// printed when none is given.
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// The project's saved views (views/NAME.yaml, `splinter.view/v1`):
    /// named queries of trials, records or stages over its runs.
    View {
        /// What to do with them.
        #[command(subcommand)]
        command: ViewCommand,
    },
    /// A run's event log from a line on; pass back the `next` line printed to
    /// follow it.
    Events {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The first line to read, from 0.
        #[arg(long, value_name = "N", default_value_t = 0)]
        since: u64,
        /// The most events to read.
        #[arg(long, value_name = "K", default_value_t = DEFAULT_PAGE_SIZE,
            value_parser = clap::value_parser!(u64).range(1..=MAX_PAGE_SIZE))]
        limit: u64,
    },
}

/// An evaluation's arm.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum ArmArg {
    /// The model the candidate is measured against.
    Baseline,
    /// The candidate.
    Candidate,
}

/// What a saved view lists.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum ViewKindArg {
    /// An attempt stage's trials.
    Trials,
    /// A dataset's records.
    Records,
    /// A run's stages.
    Stages,
}

/// `query view ...`.
#[derive(Debug, Subcommand)]
pub enum ViewCommand {
    /// Every saved view of the project, each with why it does not load
    /// when it does not.
    List,
    /// One saved view, as saved.
    Show {
        /// The view's name.
        #[arg(value_name = "NAME")]
        name: String,
    },
    /// The rows a saved view lists, by page.
    Run {
        /// The view's name.
        #[arg(value_name = "NAME")]
        name: String,
        /// Which page.
        #[command(flatten)]
        page: PageArgs,
    },
    /// Check a view and save it as views/NAME.yaml, whole or not at all,
    /// replacing one of that name.
    Save(Box<ViewSaveArgs>),
}

/// `query view save`.
#[derive(Debug, Args)]
pub struct ViewSaveArgs {
    /// The view's name: letters, digits, `.`, `_` and `-`.
    #[arg(value_name = "NAME")]
    pub name: String,
    /// What it lists.
    #[arg(long, value_enum)]
    pub kind: ViewKindArg,
    /// A run directory it reads, relative to the project (repeat for
    /// more); every run under the project's run roots when none is given.
    #[arg(long = "run", value_name = "DIR")]
    pub runs: Vec<String>,
    /// Only runs of this recipe.
    #[arg(long, value_name = "NAME")]
    pub recipe: Option<String>,
    /// A trials view's attempt stage (or evaluation arm).
    #[arg(long, value_name = "STAGE")]
    pub stage: Option<String>,
    /// A records view's dataset stage.
    #[arg(long, value_name = "NAME")]
    pub dataset: Option<String>,
    /// A records view of the validation records.
    #[arg(long)]
    pub validation: bool,
    /// A trials view's filter, as `query trials --filter` takes it.
    #[arg(long, value_name = "EXPR")]
    pub filter: Option<String>,
    /// A column to sort by, `-` prefixed for descending (repeat for more,
    /// in order).
    #[arg(long, value_name = "COLUMN", allow_hyphen_values = true)]
    pub sort: Vec<String>,
    /// A column to show (repeat for more, in order); the kind's defaults
    /// when none is given.
    #[arg(long = "column", value_name = "COLUMN")]
    pub columns: Vec<String>,
}
