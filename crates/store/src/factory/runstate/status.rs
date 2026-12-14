// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that can be watched
// from any machine sharing their files, for its clients. If your team needs
// expertise in observing cluster jobs without disturbing them, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The run's status file, `<run>/state/status.json`: what the database
//! holds about the run's stages, their slots and the lease, as a plain
//! file a reader on any host can read.
//!
//! SQLite in WAL mode shares its index through memory (`-shm`), so the
//! database must only be read on the host that writes it, and reading it
//! at all needs write access to `-shm`. A reader elsewhere (a login node
//! watching a controller inside a cluster job, over a network file system)
//! reads this file, the event log and the committed product manifests
//! instead (`crate::factory::observed`).
//!
//! **A derived view, never a source of truth.** The writer rewrites it
//! after its commits, whole, into a temporary sibling renamed over it, so a
//! reader sees one complete snapshot or the previous one. It is not synced:
//! a crash may leave it behind the database, which nothing reads it to
//! decide. A stage transition and a lease change are published as they are
//! committed; slot, attempt and group changes at most once per second of
//! the writer's clock, and the heartbeat's renewal publishes whatever is
//! pending, so the file lags the database by at most one heartbeat period.
//! Writers in several threads or processes take `state/status.lock` around
//! reading and replacing, so a later snapshot is never replaced by an
//! earlier one (on a file system that offers no locks, until the next
//! publish).
//!
//! **Bounded.** One entry per stage the run state knows, slot counts by
//! state rather than slots, and each stage error cut to
//! [`MAX_STATUS_ERROR_BYTES`].

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::{optional, LeaseRecord, RunState, RunStateError, StageRecord};

/// The status file's path below the run directory.
pub const STATUS_FILE: &str = "state/status.json";

/// The schema tag of the status file.
pub const STATUS_SCHEMA: &str = "splinter.run-status/1";

/// The most bytes of a stage's error the status keeps; a longer one is cut
/// at a character boundary and marked.
pub const MAX_STATUS_ERROR_BYTES: usize = 4096;

/// The lock file writers hold while they read and replace the status.
const LOCK_FILE: &str = "state/status.lock";

/// A run's state as a reader that is not its controller sees it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusSnapshot {
    /// Always [`STATUS_SCHEMA`].
    pub schema: String,
    /// When it was taken, in Unix seconds of the writer's clock.
    pub published_at: u64,
    /// The controller lease, when a controller ever took it.
    pub lease: Option<LeaseRecord>,
    /// Every stage the run state knows, ordered by name then id.
    pub stages: Vec<StageSnapshot>,
}

/// One stage of a [`StatusSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageSnapshot {
    /// The stage as stored (its error bounded).
    #[serde(flatten)]
    pub record: StageRecord,
    /// How many of its rollout slots are in each state, for a stage that
    /// runs slots.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slots: BTreeMap<String, u64>,
}

impl RunState {
    /// The run's state as of `now` (Unix seconds), read from the database:
    /// what the status file holds once published.
    ///
    /// # Errors
    /// The database refused a read.
    pub fn status(&self, now: u64) -> Result<StatusSnapshot, RunStateError> {
        snapshot(&self.conn(), now)
    }

    /// Rewrites the status file after a commit at `at`. A stage or lease
    /// change (`urgent`) is always published; any other at most once per
    /// second of `at`.
    pub(super) fn publish(
        &self,
        conn: &Connection,
        at: u64,
        urgent: bool,
    ) -> Result<(), RunStateError> {
        let mut last = self
            .published
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !urgent && *last == Some(at) {
            return Ok(());
        }
        let io = |context: String| move |source| RunStateError::Io { context, source };
        let lock_path = self.root.join(LOCK_FILE);
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(io(format!("open {}", lock_path.display())))?;
        // SAFETY: flock takes a descriptor this function owns for the call;
        // the lock is released when `lock` is closed at the end of scope.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX) } != 0 {
            let error = std::io::Error::last_os_error();
            // A file system that offers no locks (some cluster file systems
            // mounted without them) is published to unlocked: at worst an
            // earlier snapshot replaces a later one until the next publish.
            let unsupported = matches!(
                error.raw_os_error(),
                Some(libc::ENOLCK | libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP)
            );
            if !unsupported {
                return Err(io(format!("lock {}", lock_path.display()))(error));
            }
        }
        let status = snapshot(conn, at)?;
        let bytes = serde_json::to_vec(&status)
            .map_err(|e| RunStateError::Corrupt(format!("status snapshot: {e}")))?;
        replace(&self.root.join(STATUS_FILE), &bytes).map_err(io(format!(
            "publish {}",
            self.root.join(STATUS_FILE).display()
        )))?;
        *last = Some(at);
        Ok(())
    }
}

/// Writes `bytes` to a temporary sibling of `path` and renames it over
/// `path`, unsynced: the file is a derived view a crash may leave behind.
fn replace(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temp = PathBuf::from(format!(
        "{}.{}.{}.tmp",
        path.display(),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let written = crate::faults::space("status: bytes written")
        .and_then(|()| OpenOptions::new().write(true).create_new(true).open(&temp))
        .and_then(|mut file| file.write_all(bytes))
        .and_then(|()| fs::rename(&temp, path));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written
}

/// The snapshot of the database behind `conn` at `now`.
fn snapshot(conn: &Connection, now: u64) -> Result<StatusSnapshot, RunStateError> {
    let lease = optional(conn.query_row(
        "SELECT owner, token, expires_at FROM lease WHERE id = 1",
        [],
        |row| {
            Ok(LeaseRecord {
                owner: row.get(0)?,
                token: row.get(1)?,
                expires_at: row.get(2)?,
            })
        },
    ))?;
    let mut slots: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut counted = conn.prepare(
        "SELECT ss.stage_id, s.state, count(*) FROM stage_slots ss
         JOIN slots s ON s.pass = ss.pass GROUP BY ss.stage_id, s.state",
    )?;
    let rows = counted.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, u64>(2)?,
        ))
    })?;
    for row in rows {
        let (stage, state, count) = row?;
        slots.entry(stage).or_default().insert(state, count);
    }
    let stages = super::stages::list_in(conn)?
        .into_iter()
        .map(|mut record| {
            record.error = record.error.map(bounded);
            StageSnapshot {
                slots: slots.remove(record.stage_id.as_str()).unwrap_or_default(),
                record,
            }
        })
        .collect();
    Ok(StatusSnapshot {
        schema: STATUS_SCHEMA.to_owned(),
        published_at: now,
        lease,
        stages,
    })
}

/// `error` cut to [`MAX_STATUS_ERROR_BYTES`] at a character boundary.
#[must_use]
pub fn bounded(error: String) -> String {
    if error.len() <= MAX_STATUS_ERROR_BYTES {
        return error;
    }
    let mut end = MAX_STATUS_ERROR_BYTES;
    while !error.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} [cut]", &error[..end])
}
