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

use clap::Subcommand;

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
}
