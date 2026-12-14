// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements review workflows whose every decision about
// training data is seen again where the data is, for its clients. If your
// team needs expertise in human review of machine-learning datasets, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The project's review file, read through the shared `splinter.review/v1`
//! reader, and each decision placed on what it concerns: a trial by its
//! typed name or by a path inside its own files (as `splinter view` names
//! what it decides about), its task, or a dataset record. A decision that
//! names a run concerns that run only.

use std::path::Path;

use splinter_sdk::review::{self, Recorded, PROJECT_REVIEWS};

use crate::model::{RecordRow, RecordSplit, ReviewMark, Reviewed, RunId, TrialRow};
use crate::sanitize::clean_line;

/// Every decision of a project's review file.
pub(super) struct ProjectReviews {
    recorded: Vec<Recorded>,
}

impl ProjectReviews {
    /// The decisions of the review file of the project in `root`; a missing
    /// file holds none.
    pub(super) fn of_project(root: &Path) -> Self {
        Self {
            recorded: review::read(&root.join(PROJECT_REVIEWS)),
        }
    }

    /// The decisions about `run`'s things whose target `about` places, in
    /// the order written.
    fn placed(&self, run: &RunId, about: impl Fn(&str) -> Option<Reviewed>) -> Vec<ReviewMark> {
        let name = Path::new(&run.0)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        self.recorded
            .iter()
            .filter(|r| r.review.run.is_none() || r.review.run == name)
            .filter_map(|r| {
                Some(ReviewMark {
                    about: about(&r.review.target)?,
                    decision: r.review.decision,
                    note: clean_line(&r.review.note),
                    reviewer: clean_line(&r.review.reviewer),
                    at: r.at,
                })
            })
            .collect()
    }

    /// `trials` of `run`, each with the decisions about it and its task.
    pub(super) fn on_trials(&self, run: &RunId, trials: &mut [TrialRow]) {
        if self.recorded.is_empty() {
            return;
        }
        for trial in trials {
            let named = format!("trial:{}:{}", trial.key.stage, trial.key.label());
            let task = format!("task:{}", trial.key.task);
            trial.reviews = self.placed(run, |target| {
                if target == named {
                    return Some(Reviewed::Trial);
                }
                if target == task {
                    return Some(Reviewed::Task);
                }
                let path = clean_line(target.trim_start_matches("./").trim_end_matches('/'));
                trial
                    .files
                    .iter()
                    .any(|file| &path == file || path.starts_with(&format!("{file}/")))
                    .then_some(Reviewed::File(path))
            });
        }
    }

    /// `records` of `dataset`'s `split` in `run`, each with the decisions
    /// about it.
    pub(super) fn on_records(
        &self,
        run: &RunId,
        dataset: &str,
        split: RecordSplit,
        records: &mut [RecordRow],
    ) {
        if self.recorded.is_empty() {
            return;
        }
        for record in records {
            let named = format!("record:{dataset}:{}:{}", split.as_str(), record.line);
            record.reviews =
                self.placed(run, |target| (target == named).then_some(Reviewed::Record));
        }
    }
}
