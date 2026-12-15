// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from how customers
// judged an agent's work, for its clients. If your team needs expertise in
// turning verification results and review feedback into training signal,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! The records a host keeps beside an execution's trajectory, read from
//! disk ([`splinter_core::host_review`] says what each one is).
//!
//! They are read only for a trajectory named `trajectory.json`, the layout a
//! host uploads an execution in: a directory of ordinary session files holds
//! no review, and a review beside one of many sessions would say nothing
//! about which.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_core::annotation::{AnnotationBody, Producer};
use splinter_core::digest::Digest;
use splinter_core::host_review::{
    Feedback, RunSummary, ACCEPTANCE_PRODUCER, CORRECTION_PRODUCER, FEEDBACK_FILE, RUN_RECORDS,
    SUMMARY_FILE, TRAJECTORY_FILE, VERIFICATION_PRODUCER,
};

/// The largest summary or review read, in bytes.
pub const MAX_REVIEW_BYTES: u64 = 1024 * 1024;

/// What a host recorded about one execution, as annotation bodies by
/// producer: the verification and acceptance verdicts are about the whole
/// execution, each correction about one step.
#[derive(Clone, Debug, Default)]
pub struct HostReview {
    /// Verdicts about the whole execution, each with its producer.
    pub verdicts: Vec<(Producer, AnnotationBody)>,
    /// One step label per correction.
    pub corrections: Vec<(Producer, AnnotationBody)>,
}

fn producer(name: &str) -> Producer {
    Producer {
        name: name.into(),
        version: "1".into(),
    }
}

/// Whether `file` is a file of an execution directory that is not its
/// trajectory: a summary or a review beside a `trajectory.json`, which no
/// reader takes as a session.
#[must_use]
pub fn is_review_file(file: &Path) -> bool {
    let named = |name: &str| file.file_name().is_some_and(|n| n == name);
    (named(SUMMARY_FILE) || named(FEEDBACK_FILE))
        && file
            .parent()
            .is_some_and(|dir| dir.join(TRAJECTORY_FILE).is_file())
}

/// The review recorded beside the trajectory `file`; `None` when it is no
/// execution directory's trajectory or nothing was recorded beside it.
///
/// # Errors
///
/// A summary or review that cannot be read or does not hold what it says
/// it holds, naming the file.
pub fn read_host_review(file: &Path) -> Result<Option<HostReview>, String> {
    if file.file_name().is_none_or(|n| n != TRAJECTORY_FILE) {
        return Ok(None);
    }
    let Some(dir) = file.parent() else {
        return Ok(None);
    };
    let summary: Option<RunSummary> = read_json(&dir.join(SUMMARY_FILE))?;
    let feedback: Option<Feedback> = read_json(&dir.join(FEEDBACK_FILE))?;
    if summary.is_none() && feedback.is_none() {
        return Ok(None);
    }
    let mut review = HostReview::default();
    if let Some(summary) = summary {
        let mut records = BTreeMap::new();
        for name in RUN_RECORDS {
            let path = dir.join(name);
            if path.is_file() {
                let file =
                    std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                let digest = Digest::sha256_of_reader(file)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                records.insert(name.to_string(), digest);
            }
        }
        review
            .verdicts
            .push((producer(VERIFICATION_PRODUCER), summary.verdict(&records)));
    }
    if let Some(feedback) = feedback {
        feedback
            .validate()
            .map_err(|why| format!("{}: {why}", dir.join(FEEDBACK_FILE).display()))?;
        review
            .verdicts
            .push((producer(ACCEPTANCE_PRODUCER), feedback.verdict()));
        review.corrections = feedback
            .correction_labels()
            .into_iter()
            .map(|label| (producer(CORRECTION_PRODUCER), label))
            .collect();
    }
    Ok(Some(review))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>, String> {
    let size = match std::fs::metadata(path) {
        Ok(meta) => meta.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if size > MAX_REVIEW_BYTES {
        return Err(format!(
            "{}: {size} bytes, more than the {MAX_REVIEW_BYTES} read",
            path.display()
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| format!("{}: {e}", path.display()))
}
