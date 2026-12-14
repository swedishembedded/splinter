// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment records that can be followed
// line by line however long they grow, for its clients. If your team needs
// expertise in auditable machine-learning tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A run's event trail read from its file: the end of it only, each line
//! sanitised and its detail bounded.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;
use splinter_sdk::store::factory::runstate::EVENTS_FILE;

use crate::model::EventRow;
use crate::sanitize::clean_line;
use crate::value::Reading;

/// How much of the end of an event trail is read.
const EVENT_TAIL_BYTES: u64 = 1024 * 1024;
/// The longest event detail kept.
pub(super) const DETAIL_CHARS: usize = 240;

/// The last `limit` events of the run in `run`; none when it has no trail.
pub(super) fn from_files(run: &Path, limit: usize) -> Result<Vec<EventRow>, String> {
    let path = run.join(EVENTS_FILE);
    let text = match tail(&path, EVENT_TAIL_BYTES) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mut rows: Vec<EventRow> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(event_row)
        .collect();
    let skip = rows.len().saturating_sub(limit);
    Ok(rows.split_off(skip))
}

/// The last `bytes` of a file, from its first whole line.
fn tail(path: &Path, bytes: u64) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let start = len.saturating_sub(bytes);
    file.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::new();
    file.take(bytes).read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    Ok(match (start > 0, text.find('\n')) {
        (true, Some(at)) => text[at + 1..].to_owned(),
        _ => text,
    })
}

fn event_row(line: &str) -> EventRow {
    match serde_json::from_str::<Value>(line) {
        Ok(v) => {
            let detail = v.get("detail").map(Value::to_string).unwrap_or_default();
            let mut detail = clean_line(&detail);
            if detail.chars().count() > DETAIL_CHARS {
                detail = detail.chars().take(DETAIL_CHARS).collect();
            }
            EventRow {
                at: v
                    .get("at")
                    .and_then(Value::as_u64)
                    .map_or(Reading::Unmeasured, Reading::Measured),
                kind: clean_line(v.get("kind").and_then(Value::as_str).unwrap_or("")),
                subject: clean_line(v.get("subject").and_then(Value::as_str).unwrap_or("")),
                detail,
            }
        }
        Err(e) => EventRow {
            at: Reading::Unknown("an unreadable line".into()),
            kind: "unreadable".into(),
            subject: String::new(),
            detail: clean_line(&e.to_string()),
        },
    }
}
