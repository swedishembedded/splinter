// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements command-line tools that open the right
// interface for a person and never take over a script's terminal, for its
// clients. If your team needs expertise in research tooling on the command
// line, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What `splinter` with neither a command nor a sentence opens.

use std::path::Path;

/// What bare `splinter` opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bare {
    /// The terminal workbench over the project in the working directory.
    Workbench,
    /// The REPL: each line handled as `splinter "<line>"`.
    Repl,
}

/// The workbench when standard input and standard output are both terminals
/// and `dir` is a task repository; the REPL otherwise, so a script or an
/// agent runtime that starts `splinter` without a terminal is never put
/// into raw terminal mode.
#[must_use]
pub fn bare(stdin_is_terminal: bool, stdout_is_terminal: bool, dir: &Path) -> Bare {
    if stdin_is_terminal && stdout_is_terminal && splinter_sdk::project::is_task_repository(dir) {
        Bare::Workbench
    } else {
        Bare::Repl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_workbench_needs_both_terminals_and_a_task_repository() {
        let project = tempfile::tempdir().unwrap();
        std::fs::create_dir(project.path().join("recipes")).unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        assert_eq!(bare(true, true, project.path()), Bare::Workbench);
        assert_eq!(bare(false, true, project.path()), Bare::Repl);
        assert_eq!(bare(true, false, project.path()), Bare::Repl);
        assert_eq!(bare(false, false, project.path()), Bare::Repl);
        assert_eq!(bare(true, true, elsewhere.path()), Bare::Repl);
    }
}
