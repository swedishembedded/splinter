// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training runs whose controller can die and
// come back without losing a step of the curve or training twice, for its
// clients. If your team needs expertise in recoverable training on a shared
// model service, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The record of the brain job a training attempt follows, kept in its
//! attempt directory beside its progress file.
//!
//! A controller killed while its job trains leaves the job running on the
//! server: brain keeps a job and its event stream until a client forgets it.
//! The next controller of the attempt reads this record and follows that job
//! to its end before asking for the run again, so the frames the job sent
//! while no controller listened reach the progress file too: brain replays a
//! job's frames from its start, and the first `logged - frames_before` of
//! them are the ones the dead controller logged already, so they are passed
//! over and every frame is logged once. A job the server no longer knows (it
//! restarted, or the record expired), or one that did not succeed, is asked
//! for again under the run's resume key, as before the record existed.
//!
//! The record is written (atomically) as soon as a job is created and removed
//! once the job has been followed to its end, whatever the end. A record that
//! keeps outcomes ([`JobRecord::keeping_outcome`], for a job that makes
//! something once, a merge or an export) also writes what a job that
//! succeeded answered ([`OUTCOME_FILE`]) before the job is forgotten, so the
//! same request carried on after its process died is answered from it,
//! never asked of brain again. A job whose
//! end is unknown, because its brain could not be reached for longer than
//! the stream is reopened, keeps its record: its state is unknown, so it is
//! followed again, never replaced by a second job.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The file the record is kept in, in the attempt directory.
pub const JOB_RECORD_FILE: &str = "brain-job.json";

/// The file a record that keeps outcomes writes a succeeded job's answer
/// to, in the attempt directory.
pub const OUTCOME_FILE: &str = "brain-job-outcome.json";

/// A succeeded job's answer, as written in [`OUTCOME_FILE`].
#[derive(Debug, Serialize, Deserialize)]
struct Outcome {
    /// The request it answered (its model, action and params), by digest.
    request: String,
    /// What it answered.
    outputs: serde_json::Value,
}

/// The job a controller follows, as written in [`JOB_RECORD_FILE`].
#[derive(Debug, Serialize, Deserialize)]
struct Recorded {
    /// The endpoint the job runs on.
    url: String,
    /// Its id there.
    id: String,
    /// The frames in the progress file when the job was created: the ones
    /// after them are this job's.
    frames_before: u64,
}

/// A job to follow again: where it runs, and how many of its frames from
/// its start are logged already.
pub(super) struct Prior {
    pub(super) url: String,
    pub(super) id: String,
    pub(super) skip: u64,
}

/// The job record of one attempt directory whose progress file holds
/// `logged` frames.
pub(crate) struct JobRecord {
    path: PathBuf,
    logged: u64,
    /// Where a succeeded job's answer is kept, for a record that keeps one.
    outcome: Option<PathBuf>,
}

impl JobRecord {
    /// The record in `attempt_dir`, whose progress file holds `logged`
    /// frames now.
    pub(crate) fn of(attempt_dir: &Path, logged: u64) -> Self {
        Self {
            path: attempt_dir.join(JOB_RECORD_FILE),
            logged,
            outcome: None,
        }
    }

    /// The record in `attempt_dir` as [`Self::of`], also keeping what a job
    /// that succeeded answered.
    pub(crate) fn keeping_outcome(attempt_dir: &Path, logged: u64) -> Self {
        Self {
            outcome: Some(attempt_dir.join(OUTCOME_FILE)),
            ..Self::of(attempt_dir, logged)
        }
    }

    /// What a job asked with `request` (its identity, [`request_identity`])
    /// answered when it succeeded, if this record keeps outcomes and kept
    /// one for that request.
    pub(super) fn kept(&self, request: &str) -> Option<serde_json::Value> {
        let text = std::fs::read_to_string(self.outcome.as_ref()?).ok()?;
        let kept: Outcome = serde_json::from_str(&text).ok()?;
        (kept.request == request).then_some(kept.outputs)
    }

    /// Keeps `outputs`, what the job asked with `request` answered, when this
    /// record keeps outcomes. One that cannot be written is reported: a later
    /// controller asks brain again.
    pub(super) fn keep(&self, request: &str, outputs: &serde_json::Value) {
        let Some(path) = &self.outcome else { return };
        let kept = Outcome {
            request: request.to_owned(),
            outputs: outputs.clone(),
        };
        let partial = path.with_extension("json.partial");
        let written = serde_json::to_vec(&kept)
            .map_err(std::io::Error::other)
            .and_then(|bytes| std::fs::write(&partial, bytes))
            .and_then(|()| std::fs::rename(&partial, path));
        if let Err(e) = written {
            eprintln!(
                "brain: the answer of a finished job could not be kept in {}: {e}",
                path.display()
            );
        }
    }

    /// The job an earlier controller recorded, when it runs on one of
    /// `urls` and the progress file holds at least the frames it had when
    /// the job was created. A record that cannot be read is reported and
    /// dropped: the run is asked for again.
    pub(super) fn prior(&self, urls: &[String]) -> Option<Prior> {
        let text = std::fs::read_to_string(&self.path).ok()?;
        let recorded = match serde_json::from_str::<Recorded>(&text) {
            Ok(recorded) => recorded,
            Err(e) => {
                eprintln!(
                    "brain: the job record {} cannot be read ({e}); the run is asked for again",
                    self.path.display()
                );
                return None;
            }
        };
        if !urls.contains(&recorded.url) || self.logged < recorded.frames_before {
            return None;
        }
        Some(Prior {
            skip: self.logged - recorded.frames_before,
            url: recorded.url,
            id: recorded.id,
        })
    }

    /// Records the job `id` on `url`, created when the progress file held
    /// `frames_before` frames. A record that cannot be written is reported:
    /// the job still runs, and a later controller asks for the run again.
    pub(super) fn write(&self, url: &str, id: &str, frames_before: u64) {
        let record = Recorded {
            url: url.to_owned(),
            id: id.to_owned(),
            frames_before,
        };
        let partial = self.path.with_extension("json.partial");
        let written = serde_json::to_vec(&record)
            .map_err(std::io::Error::other)
            .and_then(|bytes| std::fs::write(&partial, bytes))
            .and_then(|()| std::fs::rename(&partial, &self.path));
        if let Err(e) = written {
            eprintln!(
                "brain: job {id} on {url} could not be recorded in {}: {e}",
                self.path.display()
            );
        }
    }

    /// The attempt directory the record is kept in.
    pub(super) fn dir(&self) -> &Path {
        self.path.parent().unwrap_or(&self.path)
    }

    /// The frames the progress file held when this controller began.
    pub(super) fn logged(&self) -> u64 {
        self.logged
    }

    /// Removes the record: its job has ended.
    pub(super) fn remove(&self) {
        match std::fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!(
                "brain: the job record {} could not be removed: {e}",
                self.path.display()
            ),
        }
    }
}

/// The identity of a job's request: its model, action and params, by digest.
pub(super) fn request_identity(model: &str, action: &str, params: &serde_json::Value) -> String {
    let call = serde_json::json!({"model": model, "action": action, "params": params});
    splinter_core::digest::Digest::of(call.to_string().as_bytes())
        .hex()
        .to_owned()
}

#[cfg(test)]
#[path = "job_record_tests.rs"]
mod tests;
