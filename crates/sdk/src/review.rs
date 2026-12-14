// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements review workflows that keep a person's
// decisions about training data in the repository they concern, for its
// clients. If your team needs expertise in human review of machine-learning
// datasets, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Review decisions: a person's approval, rejection or note about something
//! a run holds, appended as one `splinter.review/v1` JSON line to a review
//! file of the task repository (`reviews/decisions.jsonl` by default).
//!
//! Every surface that records a decision (the browser view of
//! `splinter view --reviews`, the terminal workbench) writes it through
//! [`append`], so a file holds one format whoever wrote it. A line is
//! appended whole under a process-wide lock and is never rewritten; a later
//! decision about the same target supersedes an earlier one when read
//! ([`read`] gives them back in the order written).

use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

/// The schema of a review line.
pub const REVIEW_SCHEMA: &str = "splinter.review/v1";
/// The project's review file, relative to the task repository.
pub const PROJECT_REVIEWS: &str = "reviews/decisions.jsonl";

/// Appends in this process wait for each other, so lines never interleave.
static WRITING: Mutex<()> = Mutex::new(());

/// What a person decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Fit for what it is used for.
    Approved,
    /// Not fit.
    Rejected,
    /// A remark, deciding nothing.
    Note,
}

impl Decision {
    /// The decision as a review line writes it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::Approved => "approved",
            Decision::Rejected => "rejected",
            Decision::Note => "note",
        }
    }

    /// The decision a review line names, if it is one.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "approved" => Some(Decision::Approved),
            "rejected" => Some(Decision::Rejected),
            "note" => Some(Decision::Note),
            _ => None,
        }
    }
}

/// One decision, before it is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Review {
    /// The run it concerns, by its directory's name.
    pub run: Option<String>,
    /// What it concerns: a path inside the run (the browser view), or a
    /// typed name (`trial:STAGE:TASK#SLOT.ATTEMPT`, `task:ID`,
    /// `record:DATASET:SPLIT:LINE`).
    pub target: String,
    /// What was decided.
    pub decision: Decision,
    /// Why, in the person's words; may be empty.
    pub note: String,
    /// Who decided; may be empty.
    pub reviewer: String,
}

impl Review {
    /// The review line written for this decision at `at` (Unix seconds).
    #[must_use]
    pub fn line(&self, at: u64) -> Value {
        json!({
            "schema": REVIEW_SCHEMA,
            "run": self.run,
            "target": self.target, "decision": self.decision.as_str(),
            "note": self.note,
            "reviewer": self.reviewer,
            "at": at,
        })
    }
}

/// Appends `review` to the review file `file` (created with its directory
/// when missing), stamped with the current time; the line written.
///
/// # Errors
/// The target is empty, or the file cannot be written.
pub fn append(file: &Path, review: &Review) -> Result<Value, String> {
    if review.target.trim().is_empty() {
        return Err("a decision names what it is about".into());
    }
    let at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = review.line(at);
    let _held = WRITING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(parent) = file.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
        .and_then(|mut f| writeln!(f, "{line}"))
        .map_err(|e| format!("cannot write {}: {e}", file.display()))?;
    Ok(line)
}

/// Every review line of `file`, in the order written; a line of another
/// schema or that does not parse is left out, a missing file holds none.
#[must_use]
pub fn decisions(file: &Path) -> Vec<Value> {
    std::fs::read_to_string(file)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|d| d["schema"] == REVIEW_SCHEMA)
        .collect()
}

/// One decision as a review file holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    /// What was decided, about what, by whom.
    pub review: Review,
    /// When, in Unix seconds, when the line says.
    pub at: Option<u64>,
}

/// Every decision of `file` that names a target and a decision, in the
/// order written; what [`decisions`] reads, typed. Each surface that shows
/// decisions back reads them through this, so a decision written by any of
/// them is read the same way.
#[must_use]
pub fn read(file: &Path) -> Vec<Recorded> {
    decisions(file)
        .iter()
        .filter_map(|line| {
            let text = |key: &str| line[key].as_str().unwrap_or_default().to_owned();
            let target = text("target");
            let decision = Decision::parse(line["decision"].as_str()?)?;
            (!target.trim().is_empty()).then(|| Recorded {
                review: Review {
                    run: line["run"].as_str().map(str::to_owned),
                    target,
                    decision,
                    note: text("note"),
                    reviewer: text("reviewer"),
                },
                at: line["at"].as_u64(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decision_is_one_line_of_the_review_schema_read_back_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("reviews/decisions.jsonl");
        let review = Review {
            run: Some("vim".into()),
            target: "trial:local:train/001#0.0".into(),
            decision: Decision::Rejected,
            note: "wrong file".into(),
            reviewer: "me".into(),
        };
        let written = append(&file, &review).unwrap();
        append(
            &file,
            &Review {
                decision: Decision::Note,
                ..review.clone()
            },
        )
        .unwrap();
        let read = decisions(&file);
        assert_eq!(read.len(), 2);
        assert_eq!(read[0], written);
        assert_eq!(read[0]["schema"], REVIEW_SCHEMA);
        assert_eq!(read[0]["decision"], "rejected");
        assert_eq!(read[1]["decision"], "note");
        assert!(append(
            &file,
            &Review {
                target: " ".into(),
                ..review.clone()
            }
        )
        .is_err());

        // Read back typed, with a line of another schema and one that names
        // no decision left out.
        std::fs::OpenOptions::new()
            .append(true)
            .open(&file)
            .and_then(|mut f| {
                writeln!(f, "{{\"schema\":\"other/v1\",\"target\":\"x\"}}")?;
                writeln!(
                    f,
                    "{{\"schema\":\"{REVIEW_SCHEMA}\",\"target\":\"x\",\"decision\":\"maybe\"}}"
                )
            })
            .unwrap();
        let typed = super::read(&file);
        assert_eq!(typed.len(), 2);
        assert_eq!(typed[0].review, review);
        assert_eq!(typed[0].at, written["at"].as_u64());
        assert_eq!(typed[1].review.decision, Decision::Note);
        assert!(super::read(&dir.path().join("missing.jsonl")).is_empty());
    }
}
