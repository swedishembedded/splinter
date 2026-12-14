// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The attempts of a run that serve, or served, their session live, found
//! from what their worker recorded: whoever restarts (a controller, a
//! workbench) finds them again.
//!
//! The execution worker writes `agent/live.json` (`splinter.live/1`) in an
//! attempt's trial directory before the agent starts: the slot and attempt,
//! when it started, who ran where, and either the session's durable id with
//! its control socket or why there is no live view. An unfinished stage
//! keeps its trials under `work/<stage>/.../harbor/job/<trial>/`; a trial
//! Harbor finished has its `result.json`. A trial without one is still
//! running, or was cut short: which of the two only its socket can say,
//! and nothing here reports it as finished, let alone passed.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::factory::execution::SlotKey;

/// The record's file in a trial's `agent/` directory.
pub const LIVE_FILE: &str = "live.json";
/// The record's schema.
pub const LIVE_SCHEMA: &str = "splinter.live/1";
/// The most attempts read of one run.
pub const MAX_ATTEMPTS: usize = 10_000;
/// The largest record read.
const MAX_RECORD_BYTES: u64 = 64 * 1024;
/// How deep below `work/` a Harbor job is looked for (`<stage>/batches/<n>`
/// and an evaluation's arms beneath it).
const MAX_DEPTH: usize = 5;

/// Who ran where, as the worker recorded it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveIdentity {
    /// The agent adapter.
    #[serde(default)]
    pub agent: Option<String>,
    /// The model, `connection/model`, when the run bound one.
    #[serde(default)]
    pub model: Option<String>,
    /// The sandbox provider.
    #[serde(default)]
    pub sandbox: Option<String>,
    /// The environment's image, when it names one.
    #[serde(default)]
    pub image: Option<String>,
}

#[derive(Deserialize)]
struct Record {
    schema: String,
    slot: SlotKey,
    attempt: u32,
    #[serde(default)]
    started_at: Option<String>,
    #[serde(default)]
    identity: LiveIdentity,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    socket: Option<PathBuf>,
    #[serde(default)]
    unavailable: Option<String>,
}

/// One attempt that recorded a live session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveAttempt {
    /// The slot it fills (its pass is the stage's id).
    pub slot: SlotKey,
    /// The attempt's number.
    pub attempt: u32,
    /// Its trial directory.
    pub trial: PathBuf,
    /// When it started (RFC 3339), as recorded.
    pub started_at: Option<String>,
    /// Who ran where.
    pub identity: LiveIdentity,
    /// The session's durable id, when it served one.
    pub session_id: Option<String>,
    /// Its control socket, when it served one.
    pub socket: Option<PathBuf>,
    /// Why there is no live view, when there is none.
    pub unavailable: Option<String>,
    /// Harbor finished the trial: its result is written.
    pub finished: bool,
}

impl LiveAttempt {
    /// How it is named: `stage/task#slot.attempt`.
    #[must_use]
    pub fn name(&self) -> String {
        format!(
            "{}/{}#{}.{}",
            self.slot.pass, self.slot.task, self.slot.slot, self.attempt
        )
    }
}

fn record(trial: &Path) -> Option<LiveAttempt> {
    use std::io::Read as _;
    let path = trial.join("agent").join(LIVE_FILE);
    let mut text = String::new();
    std::fs::File::open(&path)
        .ok()?
        .take(MAX_RECORD_BYTES)
        .read_to_string(&mut text)
        .ok()?;
    let record: Record = serde_json::from_str(&text).ok()?;
    (record.schema == LIVE_SCHEMA).then(|| LiveAttempt {
        slot: record.slot,
        attempt: record.attempt,
        trial: trial.to_path_buf(),
        started_at: record.started_at,
        identity: record.identity,
        session_id: record.session_id,
        socket: record.socket,
        unavailable: record.unavailable,
        finished: trial.join("result.json").is_file(),
    })
}

fn directories(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    found.sort();
    found
}

fn walk(dir: &Path, depth: usize, found: &mut Vec<LiveAttempt>) {
    let job = dir.join("harbor").join("job");
    if job.is_dir() {
        for trial in directories(&job) {
            if found.len() >= MAX_ATTEMPTS {
                return;
            }
            found.extend(record(&trial));
        }
        return;
    }
    if depth == 0 {
        return;
    }
    for sub in directories(dir) {
        if found.len() >= MAX_ATTEMPTS {
            return;
        }
        walk(&sub, depth - 1, found);
    }
}

/// The attempts of the run in `run` whose stage is still unfinished and
/// whose worker recorded a live session (served or not), at most
/// [`MAX_ATTEMPTS`], ordered by where they are kept. An unreadable record
/// is passed over.
#[must_use]
pub fn attempts(run: &Path) -> Vec<LiveAttempt> {
    let mut found = Vec::new();
    walk(&run.join("work"), MAX_DEPTH, &mut found);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trial(run: &Path, path: &str, record: &serde_json::Value, finished: bool) -> PathBuf {
        let trial = run.join(path);
        std::fs::create_dir_all(trial.join("agent")).unwrap();
        std::fs::write(trial.join("agent").join(LIVE_FILE), record.to_string()).unwrap();
        if finished {
            std::fs::write(trial.join("result.json"), "{}").unwrap();
        }
        trial
    }

    #[test]
    fn the_attempts_a_worker_recorded_live_are_found_again_running_or_finished() {
        let dir = tempfile::tempdir().unwrap();
        let slot = |task: &str| serde_json::json!({"pass": "attempts", "task": task, "slot": 0});
        let running = trial(
            dir.path(),
            "work/attempts/batches/0/harbor/job/a__1",
            &serde_json::json!({"schema": LIVE_SCHEMA, "slot": slot("a"), "attempt": 0,
                "started_at": "2026-12-14T10:00:00Z", "identity": {"agent": "sven", "model": "m/x"},
                "session_id": "s-1", "socket": dir.path().join("control.sock")}),
            false,
        );
        trial(
            dir.path(),
            "work/attempts/batches/1/harbor/job/b__1",
            &serde_json::json!({"schema": LIVE_SCHEMA, "slot": slot("b"), "attempt": 1,
                "unavailable": "the specification turned it off"}),
            true,
        );
        trial(
            dir.path(),
            "work/attempts/batches/1/harbor/job/c__1",
            &serde_json::json!({"schema": "something/else"}),
            false,
        );
        let found = attempts(dir.path());
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].trial, running);
        assert_eq!(found[0].name(), "attempts/a#0.0");
        assert_eq!(found[0].session_id.as_deref(), Some("s-1"));
        assert_eq!(found[0].identity.model.as_deref(), Some("m/x"));
        assert!(!found[0].finished);
        assert!(found[1].finished && found[1].socket.is_none());
        assert!(found[1].unavailable.is_some());
    }
}
