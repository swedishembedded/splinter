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
//! follow the step before it marks where a job was started again.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::error::PolicyError;

/// The file a training job's progress frames are appended to, in its attempt
/// directory.
pub const PROGRESS_FILE: &str = "progress.jsonl";

/// The open progress file of one job.
pub(super) struct ProgressLog {
    path: PathBuf,
    file: File,
    /// Whether a write has failed (reported once on stderr).
    failed: bool,
}

impl ProgressLog {
    /// The progress file of `attempt_dir` (created with the directory when
    /// missing), opened to append.
    ///
    /// # Errors
    /// The directory or the file cannot be created or opened.
    pub(super) fn open(attempt_dir: &Path) -> Result<Self, PolicyError> {
        std::fs::create_dir_all(attempt_dir).map_err(|source| PolicyError::Io {
            path: attempt_dir.to_path_buf(),
            source,
        })?;
        let path = attempt_dir.join(PROGRESS_FILE);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|source| PolicyError::Io {
                path: path.clone(),
                source,
            })?;
        Ok(Self {
            path,
            file,
            failed: false,
        })
    }

    /// Appends `frame` as one line, written whole in one call so a crash
    /// leaves at most the last line torn. A failed write does not stop the
    /// job, whose product does not depend on the file: it is reported on
    /// stderr once.
    pub(super) fn append(&mut self, frame: &Value) {
        let line = format!("{frame}\n");
        if let Err(e) = self.file.write_all(line.as_bytes()) {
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
