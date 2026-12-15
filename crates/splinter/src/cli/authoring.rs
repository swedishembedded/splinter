// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs from one command line, for its clients. If your team
// needs expertise in authoring tasks for agent training and evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `tasks new`, `tasks validate` and `tasks run`: a project's own tasks,
//! written, checked and run without a recipe; and `capability`, what a
//! model should learn.

use std::path::PathBuf;

use clap::{Args, Subcommand};

/// `capability ...`.
#[derive(Debug, Subcommand)]
pub enum CapabilityCommand {
    /// List the project's capabilities (capabilities/NAME.yaml), each read
    /// and checked; one that is not valid is listed with why.
    List,
    /// Show a capability as it is read: its description, the collections
    /// it is learned from and measured on, its objectives, acceptance
    /// criteria and retention requirements.
    Show {
        /// Its name.
        #[arg(value_name = "NAME")]
        name: String,
    },
    /// Where capabilities stand, judged by the project's evaluations and
    /// never by a training loss: not measured, baseline measured, in
    /// development, improvement measured, acceptance criteria met or
    /// regression found, each with its evidence.
    Status {
        /// The capabilities; every one when none is named.
        #[arg(value_name = "NAME")]
        names: Vec<String>,
        /// The seed of the evaluations' bootstrap intervals (drawn and
        /// printed when not given).
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// Evaluate a candidate on the capability's collections (held out,
    /// transfer, retention, negative control, efficiency, baseline; the
    /// sealed final one with --final), each against the base it was trained
    /// from under the same agent, budget and environment, and with
    /// --promote decide its release by the capability's requirements: a
    /// fork of the candidate's run whose recipe is generated (kept as the
    /// new run's recipe.yaml) and whose plans are written under
    /// evaluations/CAPABILITY/, reusing everything the run computed, started
    /// as a detached job.
    Evaluate(Box<EvaluateArgs>),
}

/// `capability evaluate`.
#[derive(Debug, Args)]
pub struct EvaluateArgs {
    /// The capability.
    #[arg(value_name = "CAPABILITY")]
    pub capability: String,
    /// The candidate: its run and the training stage that made it.
    #[arg(long, value_name = "RUN#STAGE")]
    pub candidate: String,
    /// Add a promotion that releases the candidate when every requirement
    /// of the capability is met.
    #[arg(long)]
    pub promote: bool,
    /// The purposes the promotion requires (target, transfer, retention);
    /// every one evaluated when none is named. The capability's retention
    /// limit is judged whatever they are.
    #[arg(long, value_name = "PURPOSE", requires = "promote", value_parser = purpose)]
    pub requires: Vec<splinter_sdk::capabilities::evaluate::Purpose>,
    /// Examine the sealed final collection too, through the capability's
    /// protected plan.
    #[arg(long = "final")]
    pub final_collection: bool,
    /// The agent every arm runs.
    #[arg(long, value_name = "NAME", default_value = splinter_sdk::capabilities::evaluate::DEFAULT_AGENT)]
    pub agent: String,
    /// The environment file every arm runs in, relative to the project.
    #[arg(long, value_name = "FILE", default_value = splinter_sdk::authoring::DEFAULT_ENVIRONMENT)]
    pub environment: String,
    /// Attempts per task and arm.
    #[arg(long, value_name = "N", default_value_t = splinter_sdk::capabilities::evaluate::DEFAULT_ATTEMPTS)]
    pub attempts: u32,
    /// The seed every plan's attempts draw from (drawn and printed when not
    /// given).
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// The agent turns one attempt may take (with --max-completion-tokens).
    #[arg(long, value_name = "N", requires = "max_completion_tokens")]
    pub max_turns: Option<u64>,
    /// The completion tokens one attempt may spend (with --max-turns).
    #[arg(long, value_name = "N", requires = "max_turns")]
    pub max_completion_tokens: Option<u64>,
    /// The new run's directory (default: RUN-evaluated beside the
    /// candidate's run).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// Print the generated recipe and plans, and run nothing (the plans are
    /// written, named by their content).
    #[arg(long)]
    pub plan: bool,
}

fn purpose(text: &str) -> Result<splinter_sdk::capabilities::evaluate::Purpose, String> {
    use splinter_sdk::capabilities::evaluate::Purpose;
    Purpose::ALL
        .into_iter()
        .find(|p| p.name() == text)
        .ok_or_else(|| format!("{text:?} is not a purpose: target, transfer or retention"))
}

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

/// `tasks run`.
#[derive(Debug, Args)]
pub struct RunTasksArgs {
    /// The tasks, as `ID` (held by one collection of the project) or
    /// `COLLECTION:ID`, all of one collection.
    #[arg(value_name = "TASK", required = true)]
    pub tasks: Vec<String>,
    /// The model the agent is given, by the role the run names it with and
    /// its reference (`policy=brain:Qwen/Qwen3-4B`); left out for an agent
    /// that brings its own.
    #[arg(long, value_name = "ROLE=REF", value_parser = role_model)]
    pub model: Option<(String, String)>,
    /// The agent: a profile of the project (`profiles/NAME.yaml`, as a
    /// recipe's `agents:` section states one) or an agent the execution
    /// worker runs by name (`sven`, `claude-code`).
    #[arg(long, value_name = "PROFILE")]
    pub agent: String,
    /// The environment file the attempts run in, relative to the project.
    #[arg(long, value_name = "FILE")]
    pub environment: Option<String>,
    /// Attempts per task.
    #[arg(long, value_name = "N", default_value_t = splinter_sdk::authoring::DEFAULT_ATTEMPTS)]
    pub attempts: u32,
    /// The seed the attempts are drawn by (drawn and printed when not
    /// given).
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// The run directory (default: runs/tasks-HEX, named by the generated
    /// recipe).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// Print the generated recipe and its plan, and run nothing.
    #[arg(long)]
    pub plan: bool,
    /// Carry the run out as a detached job and return once it is launched
    /// (what happens without --wait); `splinter project status` follows
    /// it.
    #[arg(long, conflicts_with = "wait")]
    pub detach: bool,
    /// Carry the run out in this process, to its end.
    #[arg(long)]
    pub wait: bool,
}

fn role_model(text: &str) -> Result<(String, String), String> {
    match text.split_once('=') {
        Some((role, model)) if !role.trim().is_empty() && !model.trim().is_empty() => {
            Ok((role.trim().to_owned(), model.trim().to_owned()))
        }
        _ => Err(format!("{text:?} is not ROLE=REF")),
    }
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
