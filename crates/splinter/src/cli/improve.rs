// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the choice between retraining, a better
// harness, more search or no change at all, on measured cost-adjusted gain,
// for its clients. If your team needs expertise in deciding how an agent
// should be improved before spending a training budget, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The grammar of `improve`.

use std::path::PathBuf;

use clap::Args;

/// `improve`.
#[derive(Debug, Args)]
pub struct ImproveArgs {
    /// Improvement experiments, each a TOML file: the capability (a task
    /// set), the incumbent, the interventions to consider (more samples,
    /// another episode protocol, retrieval from stored sources, a trained
    /// candidate, no change) and what a success is worth. Each intervention
    /// is measured against the incumbent on the same tasks, those that train
    /// nothing first, and the one with the greatest net value is chosen, or
    /// none; nothing is applied. The report says whether training is
    /// permitted: only when a harness or retrieval arm was measured and none
    /// of the arms that train nothing is worth applying.
    #[arg(required = true, value_name = "EXPERIMENT")]
    pub experiments: Vec<PathBuf>,
    /// Beside the choices, what applying one intervention to every
    /// experiment would have come to.
    #[arg(long)]
    pub compare_fixed: bool,
    /// Write the decision of the one experiment given here as an
    /// improvement decision file (`splinter.improvement-decision/1`): what
    /// it means for training the capability. A learning-factory recipe's
    /// `model.train` stage names it as `improvement: FILE` and trains only
    /// when it permits training.
    #[arg(long, value_name = "FILE")]
    pub decision: Option<PathBuf>,
}
