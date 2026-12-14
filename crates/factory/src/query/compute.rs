// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments whose every result
// names the hardware that produced it, for its clients. If your team needs
// expertise in attributable, reproducible machine-learning runs, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a run records of where it ran, read back and never sampled:
//!
//! - **stages**: each committed training stage's account of the devices
//!   brain held for it (`report.json`'s `account`: the devices, the wall
//!   time, the time of each phase) and the device-seconds counted from it;
//! - **servers**: every brain server a committed stage reached, as it said
//!   it was when the stage ran (`revisions.json`'s `served`: endpoint,
//!   build, backend, device report), with the stages that reached it;
//! - **baseline**: the run's `baseline-v1` record ([`BASELINE_FILE`]), the
//!   machine a registered experiment was frozen on, when the run keeps one.
//!
//! A kind the run recorded nothing of is [`Recorded::Absent`] with why; a
//! value a record does not state is absent, never `0`. The jobs that ran a
//! run's controller are the state root's records, not the run's; the SDK's
//! compute read adds them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::baseline::{Baseline, SCHEMA as BASELINE_SCHEMA};
use splinter_core::revision::{EngineBuild, StageRevisions, REVISIONS_FILE};

use super::QueryError;

/// The run's `baseline-v1` record, beside its recipe: what `splinter
/// baseline` printed for the experiment, kept with it.
pub const BASELINE_FILE: &str = "baseline.json";

/// A training stage's report, which carries brain's account of the job.
const REPORT_FILE: &str = "report.json";

/// What a run recorded of one kind, or why it recorded none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Recorded<T> {
    /// What it recorded.
    Recorded(T),
    /// It recorded nothing of the kind, and why that is.
    Absent(String),
}

impl<T> Recorded<T> {
    /// Why nothing was recorded, when nothing was.
    #[must_use]
    pub fn absent(&self) -> Option<&str> {
        match self {
            Recorded::Recorded(_) => None,
            Recorded::Absent(why) => Some(why),
        }
    }
}

/// `items` recorded, or absent for `why` when there are none.
fn listed<T>(items: Vec<T>, why: &str) -> Recorded<Vec<T>> {
    if items.is_empty() {
        Recorded::Absent(why.to_owned())
    } else {
        Recorded::Recorded(items)
    }
}

/// The devices brain accounted for one training stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageDevices {
    /// The stage key.
    pub key: String,
    /// Its operation.
    pub operation: String,
    /// The devices the job held, as brain names them (`cuda:0`).
    pub devices: Vec<String>,
    /// How long the job ran, in seconds.
    pub wall_seconds: Option<f64>,
    /// How long each phase brain timed took, in seconds
    /// (`waiting_for_card`, ...).
    pub phases: BTreeMap<String, f64>,
    /// The devices times the time the job ran, its wait for a card left
    /// out; absent unless the account states both.
    pub device_seconds: Option<f64>,
}

/// One brain server the run's stages reached.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Server {
    /// Its endpoint.
    pub endpoint: String,
    /// Its build, when it reported one.
    pub engine: Option<EngineBuild>,
    /// Its compute backend, when it reported one.
    pub backend: Option<String>,
    /// Its device report as it gave it: the host and every device it
    /// schedules on.
    pub hardware: Value,
    /// The stages that reached it, by key.
    pub stages: Vec<String>,
}

/// What a run records of where it ran.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Compute {
    /// The run directory.
    pub run: PathBuf,
    /// Each committed training stage's devices, by key.
    pub stages: Recorded<Vec<StageDevices>>,
    /// The brain servers its committed stages reached, by endpoint.
    pub servers: Recorded<Vec<Server>>,
    /// Its `baseline-v1` record.
    pub baseline: Recorded<Baseline>,
}

fn json_of(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The devices of the stage `key` by its report's account, when it has one
/// that names any.
fn devices_of(view: &Path, key: &str, operation: &str) -> Option<StageDevices> {
    let report = json_of(&view.join(REPORT_FILE))?;
    let account = report.get("account")?;
    let devices: Vec<String> = account["devices"]
        .as_array()?
        .iter()
        .filter_map(|d| d.as_str().map(str::to_owned))
        .collect();
    if devices.is_empty() {
        return None;
    }
    let wall_seconds = account["wall_secs"].as_f64();
    let phases: BTreeMap<String, f64> = account["phases_secs"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(phase, secs)| Some((phase.clone(), secs.as_f64()?)))
        .collect();
    Some(StageDevices {
        key: key.to_owned(),
        operation: operation.to_owned(),
        devices,
        device_seconds: wall_seconds.and(report["device_seconds"].as_f64()),
        wall_seconds,
        phases,
    })
}

/// The run's baseline record, refused when the file is there and is not one.
fn baseline_of(run: &Path) -> Result<Recorded<Baseline>, QueryError> {
    let path = run.join(BASELINE_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Recorded::Absent(format!(
                "the run keeps no {BASELINE_SCHEMA} record ({BASELINE_FILE})"
            )));
        }
        Err(e) => return Err(QueryError::read(&path, e)),
    };
    let baseline: Baseline = serde_json::from_slice(&bytes).map_err(|e| QueryError::Read {
        path: path.clone(),
        reason: e.to_string(),
    })?;
    if baseline.schema != BASELINE_SCHEMA {
        return Err(QueryError::Read {
            path,
            reason: format!("is {}, not {BASELINE_SCHEMA}", baseline.schema),
        });
    }
    Ok(Recorded::Recorded(baseline))
}

/// What the run `run` records of where it ran, its state read by a reader
/// on the host `host` (its database on its controller's host, its plain
/// files on any other).
///
/// # Errors
/// The run is not a run, its state cannot be read, or its baseline file is
/// not a `baseline-v1` record.
pub fn recorded(run: &Path, host: &str) -> Result<Compute, QueryError> {
    super::require(run)?;
    let (_, snapshot) = crate::run::snapshot_of(run, host, splinter_core::clock::unix_now())
        .map_err(|e| QueryError::read(run, e))?;
    let mut stages = Vec::new();
    let mut servers: Vec<Server> = Vec::new();
    for stage in snapshot.map(|s| s.stages).unwrap_or_default() {
        let record = stage.record;
        if record.state.as_str() != "completed" {
            continue;
        }
        let Ok(view) = crate::view::confined(run, &record.name) else {
            continue;
        };
        stages.extend(devices_of(&view, &record.name, &record.kind));
        let revisions: Option<StageRevisions> = json_of(&view.join(REVISIONS_FILE))
            .and_then(|value| serde_json::from_value(value).ok());
        for served in revisions.map(|r| r.served).unwrap_or_default() {
            match servers.iter_mut().find(|s| s.endpoint == served.endpoint) {
                Some(known) => known.stages.push(record.name.clone()),
                None => servers.push(Server {
                    endpoint: served.endpoint,
                    engine: served.engine,
                    backend: served.backend,
                    hardware: served.hardware,
                    stages: vec![record.name.clone()],
                }),
            }
        }
    }
    // Stages committed at once are listed by key, so a read is the same
    // whichever finished first.
    stages.sort_by(|a, b| a.key.cmp(&b.key));
    for server in &mut servers {
        server.stages.sort();
    }
    servers.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
    Ok(Compute {
        run: run.to_path_buf(),
        stages: listed(
            stages,
            "no committed stage recorded the devices brain held for it",
        ),
        servers: listed(servers, "no committed stage reached a brain server"),
        baseline: baseline_of(run)?,
    })
}
