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
use std::io::BufRead as _;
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

/// The progress of the stage `stage` of the run in `run`: its committed
/// view's file, else the most recently written file of its working
/// directory, else none.
///
/// # Errors
/// The stage key leads outside the run, or a file cannot be read.
pub fn progress_of(run: &Path, stage: &str) -> Result<Progress, ObserveError> {
    let refused = |e: crate::view::ReadError| ObserveError::Read {
        path: e.path,
        reason: e.message,
    };
    let view = confined(run, stage).map_err(refused)?;
    let committed = view.join("manifest.json").is_file();
    let (source, file) = if committed {
        let file = view.join(PROGRESS_FILE);
        if file.is_file() {
            (ProgressSource::Committed, Some(file))
        } else {
            (ProgressSource::Absent, None)
        }
    } else {
        let work = confined(run, &format!("work/{stage}")).map_err(refused)?;
        match latest_in(&work) {
            Some(file) => (ProgressSource::Working, Some(file)),
            None => (ProgressSource::Absent, None),
        }
    };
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

/// The points of the progress file at `path`, read line by line.
///
/// # Errors
/// The file cannot be read.
pub fn read_progress(path: &Path) -> Result<ProgressRead, ObserveError> {
    let failed = |e: std::io::Error| ObserveError::Read {
        path: path.to_path_buf(),
        reason: e.to_string(),
    };
    let reader = std::io::BufReader::new(std::fs::File::open(path).map_err(failed)?);
    let mut read = ProgressRead::default();
    let mut last_step: Option<u64> = None;
    let mut segment = 0;
    for line in reader.lines() {
        let line = line.map_err(failed)?;
        if line.trim().is_empty() {
            continue;
        }
        read.frames += 1;
        let Ok(Value::Object(frame)) = serde_json::from_str::<Value>(&line) else {
            read.unreadable += 1;
            continue;
        };
        if frame.get("type").and_then(Value::as_str) != Some("step") {
            continue;
        }
        let Some(step) = frame.get("step").and_then(Value::as_u64) else {
            read.unreadable += 1;
            continue;
        };
        if last_step.is_some_and(|last| step <= last) {
            segment += 1;
        }
        last_step = Some(step);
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
        read.points.push(ProgressPoint {
            segment,
            step,
            steps: frame.get("steps").and_then(Value::as_u64),
            loss: number("loss"),
            seconds: number("seconds"),
            values,
        });
    }
    Ok(read)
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
