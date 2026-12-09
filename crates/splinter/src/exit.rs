// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! How an invocation ends: the status every command reports and the process
//! exits with.

/// How an invocation ended; see the crate documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Exit {
    /// Done.
    Ok,
    /// The work failed, or stopped short of what was asked.
    Failed,
    /// Refused before anything ran.
    Refused,
    /// A sentence was asked back.
    Asked,
}

impl From<Exit> for std::process::ExitCode {
    fn from(exit: Exit) -> Self {
        Self::from(match exit {
            Exit::Ok => 0,
            Exit::Failed => 1,
            Exit::Refused => 2,
            Exit::Asked => 3,
        })
    }
}
