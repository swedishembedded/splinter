// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training monitors that follow a run as it
// grows without reading it again on every look, for its clients. If your
// team needs expertise in observable model training, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A training stage's curves, followed as its progress file grows.
//!
//! The file is found where the factory keeps it (the committed view, else
//! the stage's working directory); each look reads only the lines appended
//! since the last, folding them into one bounded history per series. A file
//! that moved (the stage committed) or was replaced is read again from its
//! start. Wall-clock seconds restart with each job, so a later job's are
//! carried on from where the job before it stopped.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use splinter_sdk::factory::observe::progress::{
    checkpoints_of, progress_file, Checkpoints, ProgressCursor, ProgressPoint, ProgressSource,
};

use crate::history::{Sample, Tiered};
use crate::model::{CurveSource, Series, TrainingCurves};
use crate::sanitize::clean_line;

/// The most series kept of one stage; more are counted, not kept.
pub const MAX_SERIES: usize = 64;
/// The name the training loss is shown under.
pub const LOSS: &str = "loss";

/// What is held between looks at one stage.
#[derive(Clone, Debug, Default)]
pub(super) struct Follower {
    file: Option<PathBuf>,
    cursor: ProgressCursor,
    series: BTreeMap<String, Tiered>,
    dropped: BTreeMap<String, ()>,
    jobs: u32,
    last_step: Option<u64>,
    steps: Option<u64>,
    /// The segment of the last point and the seconds it reported.
    last: Option<(u32, Option<f64>)>,
    /// Seconds carried over from the jobs before the current one.
    carried: f64,
}

impl Follower {
    /// The curves of `stage` in the run in `run` after reading what was
    /// appended since the last look.
    pub(super) fn look(&mut self, run: &Path, stage: &str) -> Result<TrainingCurves, String> {
        let (source, file) = progress_file(run, stage).map_err(|e| clean_line(&e.to_string()))?;
        if file != self.file {
            *self = Follower {
                file: file.clone(),
                ..Follower::default()
            };
        }
        if let Some(path) = &file {
            let appended = self
                .cursor
                .read_new(path)
                .map_err(|e| clean_line(&e.to_string()))?;
            if appended.restarted {
                *self = Follower {
                    file: file.clone(),
                    cursor: self.cursor.clone(),
                    ..Follower::default()
                };
            }
            for point in &appended.points {
                self.take(point);
            }
        }
        let marks = match source {
            ProgressSource::Committed => {
                checkpoints_of(run, stage).map_err(|e| clean_line(&e.to_string()))?
            }
            ProgressSource::Working | ProgressSource::Absent => None,
        };
        let relative = file.as_ref().and_then(|f| {
            let root = run.canonicalize().ok()?;
            f.strip_prefix(&root)
                .ok()
                .map(|p| clean_line(&p.to_string_lossy()))
        });
        let (frames, unreadable) = (self.cursor.frames(), self.cursor.unreadable());
        let mut curves = self.curves(source, relative, frames, unreadable);
        mark(&mut curves, marks);
        Ok(curves)
    }

    /// The curves of the points taken so far, read from `file` (`frames`
    /// lines, `unreadable` of them not frames); no checkpoint is known.
    pub(super) fn curves(
        &self,
        source: ProgressSource,
        file: Option<String>,
        frames: u64,
        unreadable: u64,
    ) -> TrainingCurves {
        let mut series: Vec<Series> = self
            .series
            .iter()
            .map(|(name, history)| Series {
                name: name.clone(),
                history: history.clone(),
            })
            .collect();
        // The loss first; the rest by name.
        series.sort_by_key(|s| s.name != LOSS);
        TrainingCurves {
            source: match source {
                ProgressSource::Committed => CurveSource::Committed,
                ProgressSource::Working => CurveSource::Working,
                ProgressSource::Absent => CurveSource::Absent,
            },
            file,
            frames,
            unreadable,
            jobs: self.jobs,
            last_step: self.last_step,
            steps: self.steps,
            series,
            dropped: self.dropped.len(),
            selected_step: None,
            checkpoints: Vec::new(),
        }
    }

    /// Folds one point into the curves.
    pub(super) fn take(&mut self, point: &ProgressPoint) {
        match self.last {
            None => self.jobs = 1,
            Some((segment, seconds)) if segment != point.segment => {
                self.jobs += 1;
                self.carried += seconds.unwrap_or(0.0);
            }
            Some(_) => {}
        }
        self.last = Some((point.segment, point.seconds));
        self.last_step = Some(point.step);
        self.steps = point.steps.or(self.steps);
        let elapsed = point.seconds.map(|s| s + self.carried);
        let mut push = |name: &str, value: Option<f64>| {
            let name = clean_line(name);
            if !self.series.contains_key(&name) && self.series.len() >= MAX_SERIES {
                self.dropped.insert(name, ());
                return;
            }
            self.series.entry(name).or_default().push(Sample {
                step: point.step,
                elapsed,
                value,
            });
        };
        push(LOSS, point.loss);
        for (name, value) in &point.values {
            push(name, *value);
        }
    }
}

/// Places the checkpoints a committed stage's report records, and the step
/// selected, on `curves`.
pub(super) fn mark(curves: &mut TrainingCurves, marks: Option<Checkpoints>) {
    curves.selected_step = marks.as_ref().and_then(|m| m.selected_step);
    curves.checkpoints = marks
        .map(|m| m.evaluated.into_iter().map(|c| c.step).collect())
        .unwrap_or_default();
}
