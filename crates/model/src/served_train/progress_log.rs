// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training runs whose progress is kept on disk
// beside the run, so a terminal that reconnects can draw the whole curve, for
// its clients. If your team needs expertise in observable training jobs, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The progress frames of a training job, kept in its attempt directory.
//!
//! brain streams a training job's progress as frames (`{"type": "step",
//! "step", "steps", "loss", ...}`, stage frames between them); each is
//! appended to [`PROGRESS_FILE`] as one JSON line, the value brain sent (a
//! loss it could not represent is `null` and stays `null`). The file is only
//! ever appended to: a job continued under its resume key after a restart
//! adds its frames after the ones already there, so a step that does not
//! follow the step before it marks where a job was started again. A last
//! line a crash cut short is removed when the file is opened again, so the
//! next frame starts a line of its own, and the file holds as many lines as
//! frames were logged whole.

use std::fs::{File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::error::PolicyError;

/// The file a training job's progress frames are appended to, in its attempt
/// directory.
pub const PROGRESS_FILE: &str = "progress.jsonl";

/// The open progress file of one job.
pub struct ProgressLog {
    path: PathBuf,
    file: File,
    /// The frames the file holds.
    frames: u64,
    /// Whether a write has failed (reported once on stderr).
    failed: bool,
}

impl ProgressLog {
    /// The progress file of `attempt_dir` (created with the directory when
    /// missing), opened to append, a torn last line removed.
    ///
    /// # Errors
    /// The directory or the file cannot be created, opened, read or cut.
    pub fn open(attempt_dir: &Path) -> Result<Self, PolicyError> {
        std::fs::create_dir_all(attempt_dir).map_err(|source| PolicyError::Io {
            path: attempt_dir.to_path_buf(),
            source,
        })?;
        let path = attempt_dir.join(PROGRESS_FILE);
        let io = |source| PolicyError::Io {
            path: path.clone(),
            source,
        };
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&path)
            .map_err(io)?;
        let mut held = Vec::new();
        file.read_to_end(&mut held).map_err(io)?;
        let whole = held
            .iter()
            .rposition(|b| *b == b'\n')
            .map_or(0, |at| at + 1);
        if whole < held.len() {
            file.set_len(whole as u64).map_err(io)?;
        }
        let frames = held[..whole].iter().filter(|b| **b == b'\n').count() as u64;
        Ok(Self {
            path,
            file,
            frames,
            failed: false,
        })
    }

    /// The frames the file holds: those it held whole when opened and those
    /// appended since.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Appends `frame` as one line, written whole in one call so a crash
    /// leaves at most the last line torn. A failed write does not stop the
    /// job, whose product does not depend on the file: it is reported on
    /// stderr once.
    pub fn append(&mut self, frame: &Value) {
        let line = format!("{frame}\n");
        match self.file.write_all(line.as_bytes()) {
            Ok(()) => self.frames += 1,
            Err(e) => {
                if !self.failed {
                    eprintln!(
                    "brain train: the progress file {} could not be written, its frames from here on are lost: {e}",
                    self.path.display()
                );
                }
                self.failed = true;
            }
        }
    }
}
