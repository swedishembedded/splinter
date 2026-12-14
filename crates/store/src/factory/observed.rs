// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that can be watched
// from any machine sharing their files, for its clients. If your team needs
// expertise in observing cluster jobs without disturbing them, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A run's state read from plain files alone, never its database: what a
//! reader on another host than the controller's reads, since SQLite in WAL
//! mode shares its index through memory and must be read where it is
//! written.
//!
//! Three files say it, each for what it is authoritative or freshest on:
//!
//! - the status file the writer publishes (`runstate::STATUS_FILE`): every
//!   stage with its slot counts, and the lease as last renewed;
//! - the event log (`runstate::EVENTS_FILE`): each stage's and lease's
//!   changes, one line per commit, which stands in for a status file a
//!   crash left behind (or that an older controller never wrote);
//! - the committed product manifests (`products/<stage>.json`), the commit
//!   point: a stage whose product is committed is completed, whatever a
//!   lagging status or a lost event line says.
//!
//! Of a stage known to both the status and the log, the record with the
//! higher version wins (the status on a tie, for its slot counts); of the
//! lease, the higher token (the status on a tie, for its renewals). Nothing
//! is created, locked or written.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde_json::Value;
use splinter_core::digest::Digest;

use super::products::ProductManifest;
use super::runstate::{
    bounded, LeaseRecord, StageRecord, StageSnapshot, StageState, StatusSnapshot, EVENTS_FILE,
    STATUS_FILE, STATUS_SCHEMA,
};

/// Why a run's plain files could not be read.
#[derive(Debug, thiserror::Error)]
#[error("{path}: {reason}")]
pub struct ObservedError {
    /// The file.
    pub path: PathBuf,
    /// Why.
    pub reason: String,
}

fn failed(path: &Path, reason: impl ToString) -> ObservedError {
    ObservedError {
        path: path.to_path_buf(),
        reason: reason.to_string(),
    }
}

/// The state of the run in `run` from its plain files; `None` when they
/// record nothing (no controller ever ran it). `published_at` is the status
/// file's, or 0 when there is none.
///
/// # Errors
/// A file exists but cannot be read, or the status file is not one this
/// code reads.
pub fn read(run: &Path) -> Result<Option<StatusSnapshot>, ObservedError> {
    let status = published(run)?;
    let Replayed {
        mut stages,
        lease: logged_lease,
    } = replayed(run)?;
    let (published_at, status_lease) = match status {
        Some(status) => {
            for stage in status.stages {
                let id = stage.record.stage_id.clone();
                if stages
                    .get(&id)
                    .is_none_or(|logged| stage.record.version >= logged.record.version)
                {
                    stages.insert(id, stage);
                } else if let Some(logged) = stages.get_mut(&id) {
                    logged.slots = stage.slots;
                }
            }
            (status.published_at, status.lease)
        }
        None => (0, None),
    };
    let lease = match (status_lease, logged_lease) {
        (Some(published), Some(logged)) if logged.token > published.token => Some(logged),
        (Some(published), _) => Some(published),
        (None, logged) => logged,
    };
    let committed = committed(run)?;
    for (stage, product) in &committed {
        if let Some(known) = stages.get_mut(stage) {
            known.record.state = StageState::Completed;
            known.record.product = Some(product.clone());
            known.record.error = None;
        }
    }
    if stages.is_empty() && lease.is_none() && committed.is_empty() {
        return Ok(None);
    }
    let mut stages: Vec<StageSnapshot> = stages.into_values().collect();
    stages.sort_by(|a, b| {
        (&a.record.name, &a.record.stage_id).cmp(&(&b.record.name, &b.record.stage_id))
    });
    Ok(Some(StatusSnapshot {
        schema: STATUS_SCHEMA.to_owned(),
        published_at,
        lease,
        stages,
    }))
}

/// The controller lease the plain files record: the status file's, or, when
/// there is none, the one the event log last describes. What a reader looks
/// at first to tell which host the controller runs on.
///
/// # Errors
/// A file exists but cannot be read.
pub fn lease(run: &Path) -> Result<Option<LeaseRecord>, ObservedError> {
    match published(run)? {
        Some(status) => Ok(status.lease),
        None => Ok(replayed(run)?.lease),
    }
}

/// The stages whose publish is in flight (`pending/` holds their intent and
/// no product is committed yet): what a reader shows as being committed.
///
/// # Errors
/// The directory exists but cannot be read.
pub fn committing(run: &Path) -> Result<Vec<Digest>, ObservedError> {
    let dir = run.join("pending");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| failed(&dir, e))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(hex) = name.strip_suffix(".json") else {
            continue;
        };
        if run.join("products").join(&name).is_file() {
            continue;
        }
        if let Ok(stage) = Digest::parse(&format!("sha256:{hex}")) {
            out.push(stage);
        }
    }
    out.sort();
    Ok(out)
}

/// The status file, when the writer published one.
fn published(run: &Path) -> Result<Option<StatusSnapshot>, ObservedError> {
    let path = run.join(STATUS_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(failed(&path, e)),
    };
    let status: StatusSnapshot = serde_json::from_slice(&bytes).map_err(|e| failed(&path, e))?;
    if status.schema != STATUS_SCHEMA {
        return Err(failed(
            &path,
            format!("schema {:?}, not {STATUS_SCHEMA:?}", status.schema),
        ));
    }
    Ok(Some(status))
}

/// What the event log describes.
#[derive(Default)]
struct Replayed {
    /// Every stage it names, by id.
    stages: BTreeMap<Digest, StageSnapshot>,
    /// The lease as its last change left it.
    lease: Option<LeaseRecord>,
}

/// The stages and lease the event log describes. A line that does not
/// parse (the torn last line of a crash) is passed over.
fn replayed(run: &Path) -> Result<Replayed, ObservedError> {
    let path = run.join(EVENTS_FILE);
    let mut stages = BTreeMap::new();
    let mut lease: Option<LeaseRecord> = None;
    let file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Replayed::default()),
        Err(e) => return Err(failed(&path, e)),
    };
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| failed(&path, e))?;
        let Ok(event) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let (Some(kind), Some(subject), Some(at)) = (
            event["kind"].as_str(),
            event["subject"].as_str(),
            event["at"].as_u64(),
        ) else {
            continue;
        };
        let detail = &event["detail"];
        match kind {
            "stage.pending" => {
                let Ok(stage_id) = Digest::parse(subject) else {
                    continue;
                };
                let text = |key: &str| detail[key].as_str().unwrap_or_default().to_owned();
                stages.entry(stage_id.clone()).or_insert(StageSnapshot {
                    record: StageRecord {
                        stage_id,
                        name: text("name"),
                        kind: text("kind"),
                        state: StageState::Pending,
                        version: 0,
                        product: None,
                        error: None,
                        updated_at: at,
                    },
                    slots: BTreeMap::new(),
                });
            }
            "stage.transition" => {
                let (Ok(stage_id), Ok(state)) = (
                    Digest::parse(subject),
                    serde_json::from_value::<StageState>(detail["to"].clone()),
                ) else {
                    continue;
                };
                let Some(known) = stages.get_mut(&stage_id) else {
                    continue;
                };
                known.record.state = state;
                known.record.version = detail["version"].as_u64().unwrap_or(known.record.version);
                known.record.product = detail["product"]
                    .as_str()
                    .and_then(|p| Digest::parse(p).ok());
                known.record.error = detail["error"].as_str().map(|e| bounded(e.to_owned()));
                known.record.updated_at = at;
            }
            "lease.acquired" | "lease.renewed" | "lease.taken_over" => {
                let (Some(token), expires_at) =
                    (detail["token"].as_u64(), detail["expires_at"].as_u64())
                else {
                    continue;
                };
                lease = Some(LeaseRecord {
                    owner: subject.to_owned(),
                    token,
                    expires_at: expires_at.unwrap_or(at),
                });
            }
            "lease.released" => {
                if let Some(held) = lease.as_mut().filter(|l| l.owner == subject) {
                    held.expires_at = at;
                }
            }
            _ => {}
        }
    }
    Ok(Replayed { stages, lease })
}

/// Every committed product's stage and digest, by its commit point.
fn committed(run: &Path) -> Result<BTreeMap<Digest, Digest>, ObservedError> {
    let dir = run.join("products");
    let mut out = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Ok(out);
    };
    for entry in entries {
        let path = entry.map_err(|e| failed(&dir, e))?.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let bytes = std::fs::read(&path).map_err(|e| failed(&path, e))?;
        let manifest: ProductManifest =
            serde_json::from_slice(&bytes).map_err(|e| failed(&path, e))?;
        // The commit point is named by its stage.
        if path
            .file_stem()
            .is_some_and(|stem| *stem == *manifest.stage.hex())
        {
            out.insert(manifest.stage.clone(), manifest.digest());
        }
    }
    Ok(out)
}
