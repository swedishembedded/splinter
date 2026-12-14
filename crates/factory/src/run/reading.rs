// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers whose state can be
// surveyed from any machine without disturbing the run, for its clients. If
// your team needs expertise in observing cluster jobs over shared file
// systems, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A run read by someone other than its controller, on whichever host.
//!
//! SQLite in WAL mode shares its index through memory, so the run's
//! database is only ever opened on the host its controller runs on (the
//! lease owner's host name is the reader's). Everywhere else the run is
//! read from its plain files alone (`splinter_store::factory::observed`):
//! the status the controller publishes, the event log and the committed
//! product manifests. Which one was read is part of the answer
//! ([`ReadFrom`]). Nothing is written either way.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_store::factory::observed;
use splinter_store::factory::runstate::{RunState, StatusSnapshot, DB_FILE};

use super::lease::{holder_gone, host_of};
use super::{controller_owner, require_run, LeaseStatus, RunError};

/// Where a reader read a run's state from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadFrom {
    /// The run's database, on its controller's host.
    Database,
    /// The run's plain files, on any other host (or before any controller
    /// ran it).
    Files,
}

impl ReadFrom {
    /// The source as it is serialized.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Database => "database",
            Self::Files => "files",
        }
    }
}

/// One stage's state as the run state records it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StageStatus {
    /// The stage key.
    pub key: String,
    /// Its state.
    pub state: String,
    /// Its product, when committed.
    pub product: Option<Digest>,
    /// Why it failed, when it did.
    pub error: Option<String>,
    /// Its rollout slots by state, for a rollout or eval arm.
    pub slots: BTreeMap<String, usize>,
    /// Whether its product is being committed now (its publish is in
    /// flight).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub committing: bool,
}

/// A run's state as a reader read it, and where from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RunReading {
    /// Where it was read from.
    pub source: ReadFrom,
    /// Its stages (none when the run holds no state yet).
    pub stages: Vec<StageStatus>,
    /// Its controller lease, when a controller ever took it.
    pub lease: Option<LeaseStatus>,
}

/// Where a reader on the host `host` reads the run in `run` from: its
/// database when the run's controller lease (as its plain files record it)
/// is held, or was last held, by a controller of `host`; its plain files
/// otherwise.
///
/// # Errors
/// The run's plain files cannot be read.
pub fn source_for(run: &Path, host: &str) -> Result<ReadFrom, RunError> {
    if !run.join(DB_FILE).is_file() {
        return Ok(ReadFrom::Files);
    }
    let lease = observed::lease(run).map_err(observed_error)?;
    Ok(
        match lease.as_ref().and_then(|lease| host_of(&lease.owner)) {
            Some(owner) if owner == host => ReadFrom::Database,
            _ => ReadFrom::Files,
        },
    )
}

/// The run in `run` as of `now` (Unix seconds), read by a reader on the host
/// `host` (the name its controllers give [`controller_owner`]) from where
/// [`source_for`] says, without writing anything.
///
/// # Errors
/// The run is not a run, or its state cannot be read.
pub fn read_run(run: &Path, host: &str, now: u64) -> Result<RunReading, RunError> {
    require_run(run)?;
    read_state(run, host, now)
}

/// [`read_run`] of a directory that may not hold a run's lock.
fn read_state(run: &Path, host: &str, now: u64) -> Result<RunReading, RunError> {
    let (source, snapshot) = snapshot_of(run, host, now)?;
    let committing = observed::committing(run).map_err(observed_error)?;
    let me = controller_owner(host);
    Ok(match snapshot {
        Some(snapshot) => reading(source, snapshot, &committing, &me, now),
        None => RunReading {
            source,
            stages: Vec::new(),
            lease: None,
        },
    })
}

/// The run state of the run in `run` as of `now`, every stage's record with
/// its slot counts and the lease, read by a reader on the host `host` from
/// where [`source_for`] says; `None` when the run holds no state yet. What a
/// reader that needs more of a stage than [`StageStatus`] reads.
///
/// # Errors
/// The run state cannot be read.
pub fn snapshot_of(
    run: &Path,
    host: &str,
    now: u64,
) -> Result<(ReadFrom, Option<StatusSnapshot>), RunError> {
    let source = source_for(run, host)?;
    let snapshot = match source {
        ReadFrom::Database => match RunState::open_read_only(run)? {
            Some(state) => Some(state.status(now)?),
            None => None,
        },
        ReadFrom::Files => observed::read(run).map_err(observed_error)?,
    };
    Ok((source, snapshot))
}

fn reading(
    source: ReadFrom,
    snapshot: StatusSnapshot,
    committing: &[Digest],
    me: &str,
    now: u64,
) -> RunReading {
    let stages = snapshot
        .stages
        .into_iter()
        .map(|stage| StageStatus {
            committing: committing.contains(&stage.record.stage_id),
            key: stage.record.name,
            state: stage.record.state.to_string(),
            product: stage.record.product,
            error: stage.record.error,
            slots: stage
                .slots
                .into_iter()
                .map(|(state, count)| (state, usize::try_from(count).unwrap_or(usize::MAX)))
                .collect(),
        })
        .collect();
    let lease = snapshot.lease.map(|lease| LeaseStatus {
        live: lease.expires_at > now && !holder_gone(me, &lease.owner),
        owner: lease.owner,
        token: lease.token,
        expires_at: lease.expires_at,
    });
    RunReading {
        source,
        stages,
        lease,
    }
}

/// What the run in `run` has done, stage by stage, read by a reader on the
/// host `host` as [`read_run`] reads it (no stage when the run holds no
/// state yet).
///
/// # Errors
/// The run state cannot be read.
pub fn status(run: &Path, host: &str) -> Result<Vec<StageStatus>, RunError> {
    Ok(read_run(run, host, splinter_core::clock::unix_now())?.stages)
}

/// The controller lease of the run in `run` as of `now` (Unix seconds),
/// judged by a reader on the host `host`, read as [`read_run`] reads it;
/// `None` when no controller ever took it.
///
/// # Errors
/// The run state cannot be read.
pub fn lease_status(run: &Path, host: &str, now: u64) -> Result<Option<LeaseStatus>, RunError> {
    Ok(read_state(run, host, now)?.lease)
}

fn observed_error(e: observed::ObservedError) -> RunError {
    RunError::Io {
        path: e.path,
        message: e.reason,
    }
}
