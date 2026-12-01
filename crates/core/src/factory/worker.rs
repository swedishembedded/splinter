// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running coding agents over
// many tasks in reproducible sandboxes, for its clients. If your team needs
// expertise in agent execution infrastructure, you can procure our services
// by sending an email to info@swedishembedded.com.

//! What the execution worker is told about the machine it runs on.
//!
//! The worker reads no environment variable of Splinter's: where the agents'
//! executables and the confining launcher are, and the address its model
//! gateway is reached at, are arguments of its command line, which
//! [`WorkerTools::arguments`] writes. A program left unnamed is the first of
//! its name on `PATH`.

use std::ffi::OsString;
use std::path::PathBuf;

/// The machine facts the worker's `run` and `play` commands take as
/// `--sven-bin`, `--claude-bin`, `--codex-bin`, `--confine-bin` and
/// `--gateway-host`; `None` names nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerTools {
    /// The `sven` executable agents of that name run.
    pub sven: Option<PathBuf>,
    /// The `claude` executable agents of that name run.
    pub claude: Option<PathBuf>,
    /// The `codex` executable agents of that name run.
    pub codex: Option<PathBuf>,
    /// The `splinter-confine` launcher the `confined` sandbox runs under.
    pub confine: Option<PathBuf>,
    /// The address the model gateway listens on and the sandboxes reach it
    /// at; a gateway-only network on docker needs one named.
    pub gateway_host: Option<String>,
}

impl WorkerTools {
    /// The command-line arguments that tell the worker of these.
    #[must_use]
    pub fn arguments(&self) -> Vec<OsString> {
        let programs = [
            ("--sven-bin", &self.sven),
            ("--claude-bin", &self.claude),
            ("--codex-bin", &self.codex),
            ("--confine-bin", &self.confine),
        ];
        let mut arguments: Vec<OsString> = programs
            .into_iter()
            .filter_map(|(flag, path)| path.as_ref().map(|p| [flag.into(), p.into()]))
            .flatten()
            .collect();
        if let Some(host) = &self.gateway_host {
            arguments.extend(["--gateway-host".into(), host.into()]);
        }
        arguments
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_named_is_passed_to_the_worker() {
        assert!(WorkerTools::default().arguments().is_empty());
        let tools = WorkerTools {
            sven: Some("/usr/libexec/sven".into()),
            gateway_host: Some("10.0.0.2".into()),
            ..WorkerTools::default()
        };
        assert_eq!(
            tools.arguments(),
            [
                "--sven-bin",
                "/usr/libexec/sven",
                "--gateway-host",
                "10.0.0.2"
            ]
        );
    }
}
