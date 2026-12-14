// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs from one command line, for its clients. If your team
// needs expertise in authoring tasks for agent training and evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `tasks new` and `tasks validate`: a project's own tasks, written and
//! checked without a recipe.

use std::path::PathBuf;

use clap::Args;

/// `tasks new`.
#[derive(Debug, Args)]
pub struct NewTaskArgs {
    /// The task's id in its collection: its path below the collection's
    /// root, its split first (`train/001-first`).
    #[arg(value_name = "ID")]
    pub id: String,
    /// The collection file the task joins, relative to the project.
    #[arg(long, value_name = "FILE", default_value = splinter_sdk::authoring::DEFAULT_COLLECTION)]
    pub collection: String,
    /// The whole task as one `splinter.task/v1` file, in place of the flags
    /// below.
    #[arg(long, value_name = "FILE", conflicts_with_all = [
        "instruction", "name", "family", "environment", "file", "expect", "verify",
        "verify_file", "solution", "tool", "agent_timeout", "verifier_timeout",
    ])]
    pub spec: Option<PathBuf>,
    /// What the agent is asked.
    #[arg(long, value_name = "TEXT", required_unless_present = "spec")]
    pub instruction: Option<String>,
    /// The task's name; its id when not given.
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,
    /// The family it is grouped and split by.
    #[arg(long, value_name = "FAMILY")]
    pub family: Option<String>,
    /// The environment file it runs in, relative to the project (its image
    /// and tools).
    #[arg(long, value_name = "FILE")]
    pub environment: Option<String>,
    /// A file of the workspace the agent starts in, and the host file that
    /// holds its text; repeat for more.
    #[arg(long, value_name = "PATH=HOST_FILE", value_parser = file_pair)]
    pub file: Vec<(String, PathBuf)>,
    /// A file the workspace must hold when the task is solved, compared
    /// byte for byte with every other file (the files verifier); repeat for
    /// more.
    #[arg(long, value_name = "PATH=HOST_FILE", value_parser = file_pair)]
    pub expect: Vec<(String, PathBuf)>,
    /// The verifier as a shell command, run after the agent from the
    /// verifier's directory, writing the reward to /logs/verifier/reward.txt;
    /// in place of --expect.
    #[arg(long, value_name = "COMMAND", conflicts_with = "expect")]
    pub verify: Option<String>,
    /// A file of the verifier's directory beside the command; repeat for
    /// more.
    #[arg(long, value_name = "PATH=HOST_FILE", value_parser = file_pair, requires = "verify")]
    pub verify_file: Vec<(String, PathBuf)>,
    /// The reference solution: a host file holding a shell script, run in
    /// the workspace.
    #[arg(long, value_name = "HOST_FILE")]
    pub solution: Option<PathBuf>,
    /// A tool offered at this task beside its environment's, an MCP server
    /// over stdio: `NAME=COMMAND ARG...` (the command and its arguments
    /// split at spaces); repeat for more.
    #[arg(long, value_name = "NAME=COMMAND", value_parser = tool)]
    pub tool: Vec<splinter_sdk::authoring::Tool>,
    /// The agent's time limit, in seconds.
    #[arg(long, value_name = "SECONDS")]
    pub agent_timeout: Option<u32>,
    /// The verifier's time limit, in seconds.
    #[arg(long, value_name = "SECONDS")]
    pub verifier_timeout: Option<u32>,
}

/// `tasks validate`.
#[derive(Debug, Args)]
pub struct ValidateTasksArgs {
    /// The tasks, as `ID` (held by one collection of the project) or
    /// `COLLECTION:ID`; every task of the project when none is named.
    #[arg(value_name = "TASK")]
    pub tasks: Vec<String>,
    /// The environment file the attempts run in, relative to the project.
    #[arg(long, value_name = "FILE")]
    pub environment: Option<String>,
    /// The seed the attempts are drawn by (drawn and printed when not
    /// given).
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// The directory the attempts' runs are made under, one per collection
    /// (default: runs/validate-HEX, named by what is run).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
}

fn file_pair(text: &str) -> Result<(String, PathBuf), String> {
    match text.split_once('=') {
        Some((path, host)) if !path.is_empty() && !host.is_empty() => {
            Ok((path.to_owned(), PathBuf::from(host)))
        }
        _ => Err(format!("{text:?} is not PATH=HOST_FILE")),
    }
}

fn tool(text: &str) -> Result<splinter_sdk::authoring::Tool, String> {
    let (name, command) = text
        .split_once('=')
        .ok_or_else(|| format!("{text:?} is not NAME=COMMAND"))?;
    let mut words = command.split_whitespace().map(str::to_owned);
    let program = words
        .next()
        .ok_or_else(|| format!("{text:?} names no command"))?;
    if name.trim().is_empty() {
        return Err(format!("{text:?} names no tool"));
    }
    Ok(splinter_sdk::authoring::Tool {
        name: name.trim().to_owned(),
        command: program,
        args: words.collect(),
    })
}
