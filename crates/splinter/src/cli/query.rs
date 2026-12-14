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
    /// (true, false), duration (seconds, or with s, m or h) and tokens (= !=
    /// < <= > >=), for example 'grade=failed duration>5m'.
    Trials {
        /// The run directory.
        #[arg(value_name = "RUN")]
        run: PathBuf,
        /// The attempt stage (or evaluation arm, `eval-x/_arms/candidate`).
        #[arg(long, value_name = "STAGE")]
        stage: String,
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
        /// The attempt stage.
        #[arg(long, value_name = "STAGE")]
        stage: String,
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
