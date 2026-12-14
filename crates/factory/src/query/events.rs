// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers whose every change is
// a line a reader can follow from where it stopped, for its clients. If your
// team needs expertise in observable machine-learning orchestration, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A run's event log (`state/events.jsonl`) from a line on: one event per
//! line the controller appended after each committed change. The log is a
//! trail, never the truth (a crash between a commit and its line loses the
//! line); a reader follows it by passing back the `next` line it was given.

use std::io::BufRead as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Page, QueryError};

/// One event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Its line in the log, from 0.
    pub line: u64,
    /// When, in Unix seconds; absent on a line that does not say.
    pub at: Option<u64>,
    /// What changed (`stage.transition`, `slot.finished`, ...); absent on a
    /// line that is not an event (a torn last line).
    pub kind: Option<String>,
    /// What it changed (a stage identity, a slot).
    pub subject: Option<String>,
    /// The change's detail, as recorded; the line's text when it is not
    /// an event.
    pub detail: Value,
}

/// The events from a line on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Events {
    /// The events, in the order appended.
    pub items: Vec<Event>,
    /// The line to read from next.
    pub next: u64,
    /// Whether lines past `next` were already there.
    pub more: bool,
}

/// The events of the run `run` from line `since`, at most `page.limit` of
/// them (`page.offset` is not used: the line is the cursor).
///
/// # Errors
/// The run is not a run, or its log cannot be read.
pub fn events(run: &Path, since: u64, page: Page) -> Result<Events, QueryError> {
    super::require(run)?;
    let path = run.join(splinter_store::factory::runstate::EVENTS_FILE);
    let mut out = Events {
        items: Vec::new(),
        next: since,
        more: false,
    };
    let Ok(file) = std::fs::File::open(&path) else {
        return Ok(out);
    };
    for (line, text) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line as u64;
        if line < since {
            continue;
        }
        if out.items.len() as u64 >= page.limit {
            out.more = true;
            break;
        }
        let text = text.map_err(|e| QueryError::read(&path, e))?;
        let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        out.items.push(Event {
            line,
            at: value["at"].as_u64(),
            kind: value["kind"].as_str().map(str::to_owned),
            subject: value["subject"].as_str().map(str::to_owned),
            detail: if value.is_null() {
                Value::String(text)
            } else {
                value["detail"].clone()
            },
        });
        out.next = line + 1;
    }
    Ok(out)
}
