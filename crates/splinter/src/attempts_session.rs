// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! `attempts live`, `attempts follow`, `attempts correct` and `attempts
//! attach`: argument handling and output only; the work is
//! `splinter_sdk::attempts`'.

use std::path::PathBuf;
use std::time::Duration;

use serde::Serialize;
use splinter_sdk::attempts::{self, LiveError, LiveEvent, LiveStatus, Next, RunningAttempt};
use splinter_sdk::project::{discover, Project};
use splinter_sdk::{Config, Error};

use crate::cli::{AttemptArgs, AttemptsCommand, Command, CorrectArgs, LiveArgs};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// How many events a follower holds that were not printed yet.
const FOLLOW_CAPACITY: usize = 1024;

/// Run `command` when it is about running attempts; hand it back otherwise.
pub fn route(
    config: &Config,
    format: Format,
    command: Command,
) -> Result<Result<Exit, Error>, Box<Command>> {
    Ok(match command {
        Command::Attempts(AttemptsCommand::Live(args)) => live(config, format, &args),
        Command::Attempts(AttemptsCommand::Follow(args)) => follow(config, format, &args),
        Command::Attempts(AttemptsCommand::Correct(args)) => correct(config, format, &args),
        Command::Attempts(AttemptsCommand::Attach(args)) => attach(config, &args),
        other => return Err(Box::new(other)),
    })
}

fn refused(e: &LiveError) -> Error {
    Error::Refused(e.to_string())
}

/// `text` safe to print on one line: control characters shown as spaces.
fn one_line(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// One running attempt, as `attempts live` shows it.
#[derive(Serialize)]
struct Shown {
    run: PathBuf,
    attempt: String,
    started_at: Option<String>,
    agent: Option<String>,
    model: Option<String>,
    sandbox: Option<String>,
    session_id: Option<String>,
    socket: Option<PathBuf>,
    /// `live`, `gone` or `unavailable`.
    status: &'static str,
    /// The session's state, when it is live and said.
    state: Option<&'static str>,
    /// Why it is gone or never live.
    reason: Option<String>,
}

impl Shown {
    fn of(running: RunningAttempt) -> Self {
        let a = running.attempt;
        let (status, state, reason) = match running.status {
            LiveStatus::Live(state) => ("live", state.map(|s| s.as_str()), None),
            LiveStatus::Gone(why) => ("gone", None, Some(why)),
            LiveStatus::Unavailable(why) => ("unavailable", None, Some(why)),
            LiveStatus::Finished => ("finished", None, None),
        };
        Self {
            run: running.run,
            attempt: a.name(),
            started_at: a.started_at,
            agent: a.identity.agent,
            model: a.identity.model,
            sandbox: a.identity.sandbox,
            session_id: a.session_id,
            socket: a.socket,
            status,
            state,
            reason,
        }
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct LiveList(Vec<Shown>);

impl Report for LiveList {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no attempt is running\n".into();
        }
        self.0
            .iter()
            .map(|s| {
                let detail = match (s.status, s.state, &s.reason) {
                    ("live", state, _) => format!("live ({})", state.unwrap_or("state unknown")),
                    (status, _, Some(why)) => format!("{status}: {}", one_line(why)),
                    (status, _, None) => status.to_owned(),
                };
                format!(
                    "{}  {}  {}  model {}  session {}\n",
                    s.run.display(),
                    one_line(&s.attempt),
                    detail,
                    s.model.as_deref().map_or("unknown".into(), one_line),
                    s.session_id.as_deref().unwrap_or("none"),
                )
            })
            .collect()
    }
}

fn live(config: &Config, format: Format, args: &LiveArgs) -> Result<Exit, Error> {
    let runs = if args.runs.is_empty() {
        let project =
            Project::load(&config.working_dir).map_err(|e| Error::Refused(e.to_string()))?;
        discover(&project)
    } else {
        args.runs.clone()
    };
    let shown: Vec<Shown> = attempts::live_attempts(config, &runs)
        .into_iter()
        .map(Shown::of)
        .collect();
    emit(format, &LiveList(shown));
    Ok(Exit::Ok)
}

/// One event as a line of text.
fn event_line(event: &LiveEvent) -> Option<String> {
    Some(match event {
        LiveEvent::Session { id, state } => format!(
            "session {id} ({})",
            state.map_or("state unknown", |s| s.as_str())
        ),
        LiveEvent::History(entries) => entries
            .iter()
            .map(|(role, text)| format!("{role}: {}", one_line(text)))
            .collect::<Vec<_>>()
            .join("\n"),
        LiveEvent::UserMessage(text) => format!("human: {}", one_line(text)),
        LiveEvent::Steered(text) => format!("correction delivered: {}", one_line(text)),
        LiveEvent::Text(text) => format!("assistant: {}", one_line(text)),
        LiveEvent::ToolCall {
            name, arguments, ..
        } => format!(
            "tool call {}: {}",
            one_line(name),
            one_line(&arguments.to_string())
        ),
        LiveEvent::ToolResult {
            name,
            output,
            is_error,
            ..
        } => format!(
            "tool {} {}: {}",
            one_line(name),
            if *is_error { "failed" } else { "result" },
            one_line(output)
        ),
        LiveEvent::Tokens { input, output } => format!(
            "tokens: {} in, {} out",
            input.map_or("-".into(), |n| n.to_string()),
            output.map_or("-".into(), |n| n.to_string())
        ),
        LiveEvent::Error(text) => format!("error: {}", one_line(text)),
        LiveEvent::State(state) => format!("state: {}", state.as_str()),
        LiveEvent::Dropped(n) => format!("({n} events lost: what follows is incomplete)"),
        LiveEvent::Refused { code, message } => {
            format!("refused ({code}): {}", one_line(message))
        }
        LiveEvent::TextDelta(_) | LiveEvent::TurnComplete => return None,
    })
}

fn follow(config: &Config, format: Format, args: &AttemptArgs) -> Result<Exit, Error> {
    let attempt = attempts::find(&args.run, &args.attempt).map_err(|e| refused(&e))?;
    let mut follower =
        attempts::follow(config, &attempt, FOLLOW_CAPACITY).map_err(|e| refused(&e))?;
    loop {
        match follower.next(Duration::from_millis(500)) {
            Next::Event(event) => {
                if format.machine() {
                    format.print(&EventLine(&event));
                } else if let Some(line) = event_line(&event) {
                    println!("{line}");
                }
            }
            Next::Waiting => {}
            Next::Ended(None) => return Ok(Exit::Ok),
            Next::Ended(Some(why)) => {
                eprintln!("splinter: {}", one_line(&why));
                return Ok(Exit::Failed);
            }
        }
    }
}

/// One event as data: its line of text and its kind.
struct EventLine<'a>(&'a LiveEvent);

impl Serialize for EventLine<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde_json::json!({ "kind": self.0.kind(), "text": event_line(self.0) })
            .serialize(serializer)
    }
}

/// What `attempts correct` did.
#[derive(Serialize)]
struct Corrected {
    attempt: String,
    session_id: Option<String>,
}

impl Report for Corrected {
    fn human(&self) -> String {
        format!(
            "sent to {} (session {}); its trajectory records it as an intervention\n",
            one_line(&self.attempt),
            self.session_id.as_deref().unwrap_or("unknown")
        )
    }
}

fn correct(config: &Config, format: Format, args: &CorrectArgs) -> Result<Exit, Error> {
    let attempt =
        attempts::find(&args.attempt.run, &args.attempt.attempt).map_err(|e| refused(&e))?;
    attempts::correct(config, &attempt, &args.text).map_err(|e| refused(&e))?;
    emit(
        format,
        &Corrected {
            attempt: attempt.name(),
            session_id: attempt.session_id.clone(),
        },
    );
    Ok(Exit::Ok)
}

fn attach(config: &Config, args: &AttemptArgs) -> Result<Exit, Error> {
    let attempt = attempts::find(&args.run, &args.attempt).map_err(|e| refused(&e))?;
    let status = attempts::attach(config, &attempt).map_err(|e| refused(&e))?;
    Ok(if status.success() {
        Exit::Ok
    } else {
        Exit::Failed
    })
}
