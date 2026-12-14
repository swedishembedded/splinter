// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! `attempts ...`: the attempts running now, followed, corrected and
//! attached to through sven.

use std::path::PathBuf;

use clap::{Args, Subcommand};

/// `attempts ...`.
#[derive(Debug, Subcommand)]
pub enum AttemptsCommand {
    /// The attempts running now in the given runs (else every run of the
    /// project), as their worker recorded them: each with its session's id
    /// and socket and whether it is live, gone (with why) or never served a
    /// live session (with why). An attempt without a result is never shown
    /// as a success.
    Live(LiveArgs),
    /// Follow one running attempt's session until its run ends: its
    /// messages, tool calls and results, tokens and state, one line each.
    /// Read-only; Ctrl-C stops following and the attempt goes on.
    Follow(AttemptArgs),
    /// Send a correction to one running attempt: one line that steers the
    /// turn it is running (or is its next message when none runs). Sven
    /// records it in the attempt's trajectory as a person's intervention.
    Correct(CorrectArgs),
    /// Hand this terminal to one running attempt's session in sven's
    /// full-screen interface (`sven attach --tui`); detaching gives it back
    /// and the attempt goes on. The same session: never a second agent.
    Attach(AttemptArgs),
}

/// `attempts live`.
#[derive(Debug, Args)]
pub struct LiveArgs {
    /// The run directories; none: every run of the project.
    #[arg(value_name = "RUN")]
    pub runs: Vec<PathBuf>,
}

/// One running attempt.
#[derive(Debug, Args)]
pub struct AttemptArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The attempt, as `attempts live` names it (`stage/task#slot.attempt`,
    /// or `stage/task#slot` for the slot's latest attempt).
    #[arg(value_name = "ATTEMPT")]
    pub attempt: String,
}

/// `attempts correct`.
#[derive(Debug, Args)]
pub struct CorrectArgs {
    /// The attempt.
    #[command(flatten)]
    pub attempt: AttemptArgs,
    /// The correction: one line.
    #[arg(value_name = "TEXT")]
    pub text: String,
}
