// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training runs whose loss curve can be read
// back from the run itself, live or long after, for its clients. If your
// team needs expertise in observable model training, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A training stage's progress: the frames brain sent while it trained, read
//! back as typed points.
//!
//! The trainer appends every frame to `progress.jsonl` in the stage's working
//! directory (`work/<stage>/<candidate>/`), and the stage commits the file
//! with its product, so the points of a committed stage are read from its
//! view and those of a stage still training (or that died training) from its
//! working directory. Only `step` frames are points. The file is appended to
//! across restarts, so a step that does not follow the step before it starts
//! a new segment: the job was started again. A value brain could not
//! represent was sent as `null` and is absent here, never 0; a line that is
//! not JSON (the last one, torn by a crash) is counted, not guessed at.

use std::collections::BTreeMap;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use splinter_model::served_train::PROGRESS_FILE;

use super::ObserveError;
use crate::view::confined;

/// One optimiser step brain reported.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgressPoint {
    /// Which run of the job reported it: 0, then one more each time the job
    /// was started again (its step did not follow the step before).
    pub segment: u32,
    /// The step.
    pub step: u64,
    /// The steps the job was asked for, when the frame said.
    pub steps: Option<u64>,
    /// The training loss; absent when brain could not represent it.
    pub loss: Option<f64>,
    /// The wall-clock seconds since the job started, as brain reported them.
    pub seconds: Option<f64>,
    /// Every other number the frame carried, nested names joined with `.`
    /// (`lr`, `pg.kl`); a field sent as `null` is present and absent-valued.
    pub values: BTreeMap<String, Option<f64>>,
}

/// Where a stage's progress was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgressSource {
    /// The committed product's view.
    Committed,
    /// The working directory of a stage not committed (training, or failed).
    Working,
    /// Nowhere: the stage keeps no progress (not a training stage, or one
    /// committed before progress was kept).
    Absent,
}

/// The frames of a progress file, read.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProgressRead {
    /// The lines read.
    pub frames: u64,
    /// Lines that were not a JSON object (a torn last line).
    pub unreadable: u64,
    /// The step frames, in the order sent.
    pub points: Vec<ProgressPoint>,
}

/// A training stage's progress.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    /// The stage key.
    pub stage: String,
    /// Where it was read from.
    pub source: ProgressSource,
    /// The file, relative to the run directory; absent with
    /// [`ProgressSource::Absent`].
    pub file: Option<String>,
    /// The lines read.
    pub frames: u64,
    /// Lines that were not a JSON object.
    pub unreadable: u64,
    /// The step frames, in the order sent.
    pub points: Vec<ProgressPoint>,
}

/// Where the progress of the stage `stage` of the run in `run` is kept,
/// without reading it: its committed view's file, else the most recently
/// written file of its working directory, else nowhere.
///
/// # Errors
/// The stage key leads outside the run.
pub fn progress_file(
    run: &Path,
    stage: &str,
) -> Result<(ProgressSource, Option<PathBuf>), ObserveError> {
    let view = confined(run, stage).map_err(refused)?;
    if view.join("manifest.json").is_file() {
        let file = view.join(PROGRESS_FILE);
        return Ok(if file.is_file() {
            (ProgressSource::Committed, Some(file))
        } else {
            (ProgressSource::Absent, None)
        });
    }
    let work = confined(run, &format!("work/{stage}")).map_err(refused)?;
    Ok(match latest_in(&work) {
        Some(file) => (ProgressSource::Working, Some(file)),
        None => (ProgressSource::Absent, None),
    })
}

fn refused(e: crate::view::ReadError) -> ObserveError {
    ObserveError::Read {
        path: e.path,
        reason: e.message,
    }
}

/// The progress of the stage `stage` of the run in `run`, read whole from
/// where [`progress_file`] finds it.
///
/// # Errors
/// The stage key leads outside the run, or a file cannot be read.
pub fn progress_of(run: &Path, stage: &str) -> Result<Progress, ObserveError> {
    let (source, file) = progress_file(run, stage)?;
    let read = match &file {
        Some(path) => read_progress(path)?,
        None => ProgressRead::default(),
    };
    let root = run.canonicalize().map_err(|e| ObserveError::Read {
        path: run.to_path_buf(),
        reason: e.to_string(),
    })?;
    Ok(Progress {
        stage: stage.to_owned(),
        source,
        file: file.and_then(|f| {
            f.strip_prefix(&root)
                .ok()
                .map(|p| p.to_string_lossy().into_owned())
        }),
        frames: read.frames,
        unreadable: read.unreadable,
        points: read.points,
    })
}

/// One checkpoint brain evaluated while it trained.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// The step it was taken at.
    pub step: u64,
    /// The mean training loss since the evaluation before it.
    pub train_loss: Option<f64>,
    /// The mean per-token loss on the monitoring records.
    pub monitor_loss: Option<f64>,
}

/// The checkpoints a committed training stage's report records.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Checkpoints {
    /// The step whose checkpoint became the candidate, when the report says.
    pub selected_step: Option<u64>,
    /// Every checkpoint evaluated on the monitoring records, in step order.
    pub evaluated: Vec<Checkpoint>,
}

/// The checkpoints of the stage `stage` of the run in `run`: `None` while it
/// is not committed, or when its report records no training curve (a stage
/// that trains nothing, or a trainer that monitored nothing).
///
/// # Errors
/// The stage key leads outside the run, or its report is not JSON.
pub fn checkpoints_of(run: &Path, stage: &str) -> Result<Option<Checkpoints>, ObserveError> {
    let view = confined(run, stage).map_err(refused)?;
    if !view.join("manifest.json").is_file() {
        return Ok(None);
    }
    let path = view.join("report.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(ObserveError::Read {
                path,
                reason: e.to_string(),
            })
        }
    };
    let report: Value = serde_json::from_str(&text).map_err(|e| ObserveError::Read {
        path: path.clone(),
        reason: e.to_string(),
    })?;
    let curve = &report["curve"];
    if !curve.is_object() {
        return Ok(None);
    }
    let mut evaluated: Vec<Checkpoint> = curve["points"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| {
            Some(Checkpoint {
                step: p["step"].as_u64()?,
                train_loss: p["train_loss"].as_f64(),
                monitor_loss: p["monitor_loss"].as_f64(),
            })
        })
        .collect();
    evaluated.sort_by_key(|c| c.step);
    Ok(Some(Checkpoints {
        selected_step: curve["selected_step"].as_u64(),
        evaluated,
    }))
}

/// The most recently written progress file of a candidate directory under
/// `work`; a working directory holds one per candidate identity.
fn latest_in(work: &Path) -> Option<PathBuf> {
    std::fs::read_dir(work)
        .ok()?
        .flatten()
        .map(|entry| entry.path().join(PROGRESS_FILE))
        // A link is not followed: it could lead out of the run.
        .filter(|file| file.symlink_metadata().is_ok_and(|m| m.is_file()))
        .filter_map(|file| Some((file.metadata().ok()?.modified().ok()?, file)))
        .max()
        .map(|(_, file)| file)
}

/// The points of the progress file at `path`, read whole; a last line
/// without its end (torn by a crash) is counted as unreadable.
///
/// # Errors
/// The file cannot be read.
pub fn read_progress(path: &Path) -> Result<ProgressRead, ObserveError> {
    let mut cursor = ProgressCursor::default();
    let mut points = cursor.read_new(path)?.points;
    points.extend(cursor.finish(path)?);
    Ok(ProgressRead {
        frames: cursor.frames,
        unreadable: cursor.unreadable,
        points,
    })
}

/// What a [`ProgressCursor`] read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Appended {
    /// The step frames appended since the last read, in the order sent.
    pub points: Vec<ProgressPoint>,
    /// The file was shorter than what was read before (replaced): it was
    /// read again from its start, and what was read before no longer holds.
    pub restarted: bool,
}

/// A reader of a progress file that is still being appended to: each read
/// takes the whole lines written since the last, so a file watched while a
/// stage trains is read once, not again on every look. A line still being
/// written is left for the next read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProgressCursor {
    /// Bytes of whole lines read.
    offset: u64,
    last_step: Option<u64>,
    segment: u32,
    frames: u64,
    unreadable: u64,
}

impl ProgressCursor {
    /// The lines read.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Lines that were not a JSON object.
    #[must_use]
    pub fn unreadable(&self) -> u64 {
        self.unreadable
    }

    /// The step frames of the whole lines appended to `path` since the last
    /// read.
    ///
    /// # Errors
    /// The file cannot be read.
    pub fn read_new(&mut self, path: &Path) -> Result<Appended, ObserveError> {
        let failed = |e: std::io::Error| ObserveError::Read {
            path: path.to_path_buf(),
            reason: e.to_string(),
        };
        let mut file = std::fs::File::open(path).map_err(failed)?;
        let len = file.metadata().map_err(failed)?.len();
        let restarted = len < self.offset;
        if restarted {
            *self = ProgressCursor::default();
        }
        file.seek(SeekFrom::Start(self.offset)).map_err(failed)?;
        let mut bytes = Vec::new();
        file.take(len - self.offset)
            .read_to_end(&mut bytes)
            .map_err(failed)?;
        // Only whole lines: the rest is still being written.
        let whole = bytes
            .iter()
            .rposition(|b| *b == b'\n')
            .map_or(0, |at| at + 1);
        self.offset += whole as u64;
        let points = String::from_utf8_lossy(&bytes[..whole])
            .lines()
            .filter_map(|line| self.take(line))
            .collect();
        Ok(Appended { points, restarted })
    }

    /// The last line of `path` when it has no end, taken as a frame: the
    /// file is complete and will not grow.
    fn finish(&mut self, path: &Path) -> Result<Option<ProgressPoint>, ObserveError> {
        let bytes = std::fs::read(path).map_err(|e| ObserveError::Read {
            path: path.to_path_buf(),
            reason: e.to_string(),
        })?;
        let rest = bytes.get(self.offset as usize..).unwrap_or_default();
        self.offset += rest.len() as u64;
        Ok(self.take(&String::from_utf8_lossy(rest)))
    }

    /// One line: a point when it is a step frame.
    fn take(&mut self, line: &str) -> Option<ProgressPoint> {
        if line.trim().is_empty() {
            return None;
        }
        self.frames += 1;
        let Ok(Value::Object(frame)) = serde_json::from_str::<Value>(line) else {
            self.unreadable += 1;
            return None;
        };
        if frame.get("type").and_then(Value::as_str) != Some("step") {
            return None;
        }
        let Some(step) = frame.get("step").and_then(Value::as_u64) else {
            self.unreadable += 1;
            return None;
        };
        if self.last_step.is_some_and(|last| step <= last) {
            self.segment += 1;
        }
        self.last_step = Some(step);
        let number = |name: &str| frame.get(name).and_then(Value::as_f64);
        let mut values = BTreeMap::new();
        for (name, value) in &frame {
            if !matches!(
                name.as_str(),
                "type" | "step" | "steps" | "loss" | "seconds"
            ) {
                numbers(name, value, &mut values);
            }
        }
        Some(ProgressPoint {
            segment: self.segment,
            step,
            steps: frame.get("steps").and_then(Value::as_u64),
            loss: number("loss"),
            seconds: number("seconds"),
            values,
        })
    }
}

/// The numbers under `value`, named from `name` with nested names joined by
/// `.`; `null` is kept as absent, text and lists are left out.
fn numbers(name: &str, value: &Value, into: &mut BTreeMap<String, Option<f64>>) {
    match value {
        Value::Null => {
            into.insert(name.to_owned(), None);
        }
        Value::Number(n) => {
            into.insert(name.to_owned(), n.as_f64());
        }
        Value::Object(fields) => {
            for (inner, value) in fields {
                numbers(&format!("{name}.{inner}"), value, into);
            }
        }
        Value::Bool(_) | Value::String(_) | Value::Array(_) => {}
    }
}
