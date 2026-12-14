// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research tools that can be driven by keys,
// mouse or typed commands alike, for its clients. If your team needs
// expertise in command-driven interfaces, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The `:` command line: the same commands the keys run, and the ones that
//! take an argument.

use crate::bindings::Cmd;
use crate::control::CampaignRead;
use crate::ids::View;

/// A command typed on the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// A command a key also runs.
    Run(Cmd),
    /// Sort the pane by a column.
    Sort {
        /// The column's name.
        column: String,
        /// Largest first.
        descending: bool,
    },
    /// Filter the pane (`None`: remove the filter).
    Filter(Option<String>),
    /// Search the pane.
    Search(String),
    /// Save the trials filter and sort in force as the project's view.
    Save(String),
    /// List the project's saved views, or run the one named.
    Saved(Option<String>),
    /// Correct the marked trials (else the selected one): the teacher role,
    /// the locating instruction and the fork point's schema.
    Correct {
        /// The teacher role.
        teacher: String,
        /// The instruction file.
        instruction: String,
        /// The schema file.
        output_schema: String,
    },
    /// Correct the running attempt selected in the Attempts view: one line
    /// that steers the turn it runs.
    Steer(String),
    /// Read the compute of the run in focus.
    Compute,
    /// Read what a loop, a study or a probe left behind.
    Campaign(crate::control::CampaignRead),
    /// A sentence, routed as `splinter "SENTENCE"` routes it: a line of
    /// several words whose first names no command.
    Sentence(String),
}

/// What every command is called, for the error that lists them.
const NAMES: &str = "q, quit, help, new, task, config, view NAME, a view's name, sort COLUMN [asc|desc], filter [EXPR], search TEXT, save NAME, saved [NAME], compute, loop DIR, study STUDY DIR, probe RUN, accept-routine, batch, steer TEXT, correct TEACHER INSTRUCTION SCHEMA, back, forward, raw, axis";

/// `line` (without the `:`) as a command.
///
/// # Errors
/// The line names no command, or its argument is wrong.
pub fn parse(line: &str) -> Result<Command, String> {
    let line = line.trim();
    let (name, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let rest = rest.trim();
    let view = |name: &str| match name {
        "run" => Some(View::Runs),
        "trial" => Some(View::Trials),
        "conv" => Some(View::Conversation),
        _ => View::ALL.into_iter().find(|v| v.name() == name),
    };
    Ok(match name {
        "q" | "quit" | "q!" => Command::Run(Cmd::ForceQuit),
        "help" | "h" => Command::Run(Cmd::Help),
        "new" => Command::Run(Cmd::NewRun),
        "config" => Command::Run(Cmd::ProjectConfig),
        "task" => Command::Run(Cmd::NewTask),
        "import" => Command::Run(Cmd::ImportTasks),
        "accept-routine" => Command::Run(Cmd::AcceptRoutine),
        "batch" => Command::Run(Cmd::CurationBatch),
        "back" => Command::Run(Cmd::Back),
        "forward" => Command::Run(Cmd::Forward),
        "raw" => Command::Run(Cmd::CycleRaw),
        "axis" => Command::Run(Cmd::CycleAxis),
        "view" => Command::Run(Cmd::View(view(rest).ok_or_else(|| {
            let names: Vec<&str> = View::ALL.iter().map(|v| v.name()).collect();
            format!("no view `{rest}`: {}", names.join(", "))
        })?)),
        "sort" => {
            let mut words = rest.split_whitespace();
            let column = words
                .next()
                .ok_or("sort needs a column: :sort reward desc")?
                .to_owned();
            let descending = match words.next() {
                None | Some("asc") => false,
                Some("desc") => true,
                Some(other) => return Err(format!("`{other}`: sort order is asc or desc")),
            };
            Command::Sort { column, descending }
        }
        "filter" => Command::Filter((!rest.is_empty()).then(|| rest.to_owned())),
        "search" if !rest.is_empty() => Command::Search(rest.to_owned()),
        "save" if !rest.is_empty() => Command::Save(rest.to_owned()),
        "saved" => Command::Saved((!rest.is_empty()).then(|| rest.to_owned())),
        "loop" if !rest.is_empty() => Command::Campaign(CampaignRead::Loop {
            dir: rest.to_owned(),
        }),
        "probe" if !rest.is_empty() => Command::Campaign(CampaignRead::Probe {
            run: rest.to_owned(),
        }),
        "compute" => Command::Compute,
        "steer" if rest.is_empty() => {
            return Err("steer TEXT: the correction, one line".into());
        }
        "steer" => Command::Steer(rest.to_owned()),
        "correct" => {
            let words: Vec<&str> = rest.split_whitespace().collect();
            match words.as_slice() {
                [teacher, instruction, schema] => Command::Correct {
                    teacher: (*teacher).to_owned(),
                    instruction: (*instruction).to_owned(),
                    output_schema: (*schema).to_owned(),
                },
                _ => return Err(
                    "correct needs the teacher role, the instruction and the fork point's schema: \
                         :correct ROLE INSTRUCTION SCHEMA"
                        .into(),
                ),
            }
        }
        "study" => {
            let mut words = rest.split_whitespace();
            match (words.next(), words.next(), words.next()) {
                (Some(study), Some(out), None) => Command::Campaign(CampaignRead::Study {
                    study: study.to_owned(),
                    out: out.to_owned(),
                }),
                _ => {
                    return Err(
                        "study needs the study file and its directory: :study STUDY DIR".into(),
                    )
                }
            }
        }
        "" => return Err("type a command (:help lists the keys)".into()),
        other => match view(other) {
            Some(v) => Command::Run(Cmd::View(v)),
            None if !rest.is_empty() => Command::Sentence(line.to_owned()),
            None => return Err(format!("no command `{other}` ({NAMES}), or a sentence")),
        },
    })
}
