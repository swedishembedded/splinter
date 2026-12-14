// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! `project ...`: the runs of the project in the working directory and what
//! each needs, and their dead controllers restarted.

use clap::Subcommand;

/// `project ...`.
#[derive(Debug, Subcommand)]
pub enum ProjectCommand {
    /// Every run under the project's run roots, read without writing to it:
    /// its stages, its lease, the job that runs its controller, and what it
    /// needs (`complete`, `running`, `resumable`, `changed`, `cancelled` or
    /// `attention`, with why and what a person can do).
    Status,
    /// Reconcile the jobs, then restart the controller of every `resumable`
    /// run once, and list every run that needs a person; a dry run that
    /// changes nothing unless --apply is given. An external job whose fate is
    /// unknown is never submitted again.
    Recover {
        /// Act: reconcile the jobs and restart the controllers.
        #[arg(long)]
        apply: bool,
    },
}
