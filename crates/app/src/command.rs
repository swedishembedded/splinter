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
}

/// What every command is called, for the error that lists them.
const NAMES: &str = "q, quit, help, view NAME, runs, trials, conversation, events, sort COLUMN [asc|desc], filter [EXPR], search TEXT, back, forward, raw";

/// `line` (without the `:`) as a command.
///
/// # Errors
/// The line names no command, or its argument is wrong.
pub fn parse(line: &str) -> Result<Command, String> {
    let line = line.trim();
    let (name, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let rest = rest.trim();
    let view = |name: &str| match name {
        "runs" | "run" => Some(View::Runs),
        "trials" | "trial" => Some(View::Trials),
        "conversation" | "conv" => Some(View::Conversation),
        "events" => Some(View::Events),
        _ => None,
    };
    Ok(match name {
        "q" | "quit" | "q!" => Command::Run(Cmd::ForceQuit),
        "help" | "h" => Command::Run(Cmd::Help),
        "back" => Command::Run(Cmd::Back),
        "forward" => Command::Run(Cmd::Forward),
        "raw" => Command::Run(Cmd::CycleRaw),
        "view" => Command::Run(Cmd::View(view(rest).ok_or_else(|| {
            format!("no view `{rest}`: runs, trials, conversation, events")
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
        "" => return Err("type a command (:help lists the keys)".into()),
        other => match view(other) {
            Some(v) => Command::Run(Cmd::View(v)),
            None => return Err(format!("no command `{other}` ({NAMES})")),
        },
    })
}
