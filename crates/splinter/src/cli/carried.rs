// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers that run detached
// with exactly the settings they were started with, for its clients. If your
// team needs expertise in durable machine-learning orchestration, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The global flags a detached controller is started with: every global flag
//! this command line gave, as it gave it, so the job carries out the run on
//! the same machine settings, with no environment read to learn them.

use std::path::Path;

use clap::builder::ValueHint;
use clap::parser::ValueSource;
use clap::{ArgAction, ArgMatches, CommandFactory};

use super::Cli;

/// Global flags that change only how this process prints, or that the
/// controller is given from the configuration instead (the state root and
/// the attempt root, which a project may pin).
const NOT_CARRIED: &[&str] = &["json", "yaml", "verbose", "state", "job_attempt_root"];

/// Every global flag `matches` holds from the command line, each as one
/// `--name=value` argument (a value that starts with a dash stays a value),
/// a path that names something relative to `cwd` made absolute: the job's
/// working directory is its attempt directory. A program named by its bare
/// name stays as given, to be found on `PATH` as here.
#[must_use]
pub fn controller_flags(matches: &ArgMatches, cwd: &Path) -> Vec<String> {
    let command = Cli::command();
    let mut flags = Vec::new();
    for arg in command.get_arguments() {
        let id = arg.get_id().as_str();
        if !arg.is_global_set()
            || NOT_CARRIED.contains(&id)
            || matches.value_source(id) != Some(ValueSource::CommandLine)
        {
            continue;
        }
        let Some(long) = arg.get_long() else {
            continue;
        };
        if !arg.get_action().takes_values() {
            let times = match arg.get_action() {
                ArgAction::Count => usize::from(matches.get_count(id)),
                _ => 1,
            };
            flags.extend(std::iter::repeat_n(format!("--{long}"), times));
            continue;
        }
        let path = matches!(
            arg.get_value_hint(),
            ValueHint::AnyPath
                | ValueHint::FilePath
                | ValueHint::DirPath
                | ValueHint::ExecutablePath
        );
        for value in matches.get_raw(id).into_iter().flatten() {
            let value = Path::new(value);
            let value = if path && value.is_relative() && cwd.join(value).exists() {
                cwd.join(value)
            } else {
                value.to_path_buf()
            };
            flags.push(format!("--{long}={}", value.to_string_lossy()));
        }
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(args: &[&str], cwd: &Path) -> Vec<String> {
        let matches = Cli::command().try_get_matches_from(args).unwrap();
        controller_flags(&matches, cwd)
    }

    #[test]
    fn the_global_flags_given_are_carried_as_given_wherever_they_stood() {
        let cwd = tempfile::tempdir().unwrap();
        std::fs::write(cwd.path().join("machine.yaml"), "").unwrap();
        let carried = flags(
            &[
                "splinter",
                "--json",
                "--config",
                "machine.yaml",
                "--state",
                "state",
                "run",
                "recipes/a.yaml",
                "--out",
                "runs/a",
                "--slurm-arg",
                "--partition=debug",
                "--sven-bin",
                "sven",
                "--allow-remote",
            ],
            cwd.path(),
        );
        assert_eq!(
            carried,
            [
                format!("--config={}", cwd.path().join("machine.yaml").display()),
                "--sven-bin=sven".to_owned(),
                "--slurm-arg=--partition=debug".to_owned(),
                "--allow-remote".to_owned(),
            ],
            "presentation and the configured roots are not carried; a path is made absolute"
        );
        assert!(flags(&["splinter", "resume", "runs/a"], cwd.path()).is_empty());
    }
}
