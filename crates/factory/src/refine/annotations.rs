// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The annotation file: one `splinter.annotation/v1` JSON line per event,
//! appended and never rewritten.
//!
//! An event names the trace it concerns by digest, who wrote it (`author`)
//! and when (`at`, Unix seconds), and is one of:
//!
//! - `disposition`: one or more messages of the trace (`messages`, each a
//!   [`MessageId`]) set to `supervise`, `context-only` or `omit`, or
//!   `restore`d to the projection's own decision, with a `reason`;
//! - `note`: free text about one or more messages;
//! - `commit`: the trace's annotations committed as the derived trajectory
//!   `derived`, made from the annotation revision `revision`;
//! - `replay`: a derived trajectory replayed, with the replay's run, stage
//!   and slot, its trace, and whether the verifier passed it;
//! - `counterfactual`: a counterfactual derived from the trace, with its
//!   transformation, branch point and reason. It is not a commit: a dataset
//!   never applies it to the recorded trial's record.
//!
//! The effective disposition of a message is its latest `disposition`
//! event's (none after a `restore`); every earlier one stays in the history.
//! A trace's annotation revision is the digest of its disposition and note
//! events in the order written: what a commit was made from.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::{digest_of, Digest};

use super::{Disposition, MessageId, TransformationKind};
use crate::project_records::{self, RecordError};

/// The schema of an annotation line.
pub const ANNOTATION_SCHEMA: &str = "splinter.annotation/v1";
/// The project's annotation file, relative to the project.
pub const ANNOTATIONS_FILE: &str = "annotations/messages.jsonl";

/// A disposition as an annotation sets it, or its removal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Marking {
    /// In the context and in the loss.
    Supervise,
    /// In the context, out of the loss.
    ContextOnly,
    /// Out of both.
    Omit,
    /// Back to the projection's own decision.
    Restore,
}

impl Marking {
    /// The disposition it sets; `None` for [`Marking::Restore`].
    #[must_use]
    pub fn disposition(self) -> Option<Disposition> {
        match self {
            Self::Supervise => Some(Disposition::Supervise),
            Self::ContextOnly => Some(Disposition::ContextOnly),
            Self::Omit => Some(Disposition::Omit),
            Self::Restore => None,
        }
    }
}

/// What an annotation event says.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Annotation {
    /// Messages set to a disposition, or restored.
    Disposition {
        /// The messages.
        messages: Vec<MessageId>,
        /// What they are set to.
        disposition: Marking,
        /// Why, in the author's words.
        reason: String,
    },
    /// A remark about messages, deciding nothing.
    Note {
        /// The messages.
        messages: Vec<MessageId>,
        /// The remark.
        text: String,
    },
    /// The trace's annotations committed as a derived trajectory.
    Commit {
        /// The derived trajectory's content identifier.
        derived: Digest,
        /// The annotation revision it was made from.
        revision: Digest,
    },
    /// A derived trajectory replayed and verified.
    Replay {
        /// The derived trajectory.
        derived: Digest,
        /// The replay's run directory.
        run: String,
        /// Its attempt stage.
        stage: String,
        /// Its slot.
        slot: String,
        /// The digest of the replay's own trace, when it left one.
        replay_trace: Option<Digest>,
        /// Whether the task's verifier passed it.
        passed: bool,
        /// How it ended, for a person.
        detail: String,
    },
    /// A counterfactual derived from the trace.
    Counterfactual {
        /// The derived trajectory's content identifier.
        derived: Digest,
        /// What was done.
        transformation: TransformationKind,
        /// The last recorded step it keeps, when it cuts the rest.
        branch_point: Option<u64>,
        /// Why, in the author's words.
        reason: String,
    },
}

/// One line of the annotation file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationEvent {
    /// Always [`ANNOTATION_SCHEMA`].
    pub schema: String,
    /// The trace it concerns.
    pub trace: Digest,
    /// What it says.
    #[serde(flatten)]
    pub annotation: Annotation,
    /// Who wrote it.
    pub author: String,
    /// When, in Unix seconds.
    pub at: u64,
}

impl AnnotationEvent {
    /// An event about `trace` by `author`, stamped now.
    #[must_use]
    pub fn now(trace: Digest, annotation: Annotation, author: &str) -> Self {
        Self {
            schema: ANNOTATION_SCHEMA.into(),
            trace,
            annotation,
            author: author.to_owned(),
            at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        }
    }

    /// The messages it names, when it names any.
    #[must_use]
    pub fn messages(&self) -> &[MessageId] {
        match &self.annotation {
            Annotation::Disposition { messages, .. } | Annotation::Note { messages, .. } => {
                messages
            }
            Annotation::Commit { .. }
            | Annotation::Replay { .. }
            | Annotation::Counterfactual { .. } => &[],
        }
    }

    /// What is wrong with it as a line to append: another schema, no
    /// author, no message where it names messages, a message of another
    /// trace, an empty note.
    #[must_use]
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != ANNOTATION_SCHEMA {
            out.push(format!("schema {} is not {ANNOTATION_SCHEMA}", self.schema));
        }
        if self.author.trim().is_empty() {
            out.push("an annotation names its author".into());
        }
        match &self.annotation {
            Annotation::Disposition { messages, .. } | Annotation::Note { messages, .. }
                if messages.is_empty() =>
            {
                out.push("an annotation names at least one message".into());
            }
            Annotation::Note { text, .. } if text.trim().is_empty() => {
                out.push("a note says something".into());
            }
            _ => {}
        }
        for id in self.messages() {
            if id.trace != self.trace {
                out.push(format!(
                    "{id} is a message of another trace than {}",
                    self.trace
                ));
            }
        }
        out
    }
}

/// Appends `event` to the annotation file `file`.
///
/// # Errors
/// The event is not one to append ([`AnnotationEvent::problems`], joined),
/// or the file cannot be written.
pub fn append(file: &Path, event: &AnnotationEvent) -> Result<(), String> {
    let problems = event.problems();
    if !problems.is_empty() {
        return Err(problems.join("; "));
    }
    project_records::append_to(file, event).map_err(|e| e.to_string())
}

/// Every event of an annotation file, in the order written.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationLog {
    /// The events.
    pub events: Vec<AnnotationEvent>,
}

impl AnnotationLog {
    /// The events of the annotation file `file`; none when it does not
    /// exist.
    ///
    /// # Errors
    /// The file cannot be read, or a line of it is not an event.
    pub fn read(file: &Path) -> Result<Self, RecordError> {
        Ok(Self {
            events: project_records::read_from(file)?,
        })
    }

    /// The events of `text`, the content of the annotation file `file`.
    ///
    /// # Errors
    /// A line is not an event.
    pub fn parse(file: &Path, text: &str) -> Result<Self, RecordError> {
        Ok(Self {
            events: project_records::parse_lines(file, text)?,
        })
    }

    /// The events about `trace`, in order.
    pub fn of_trace<'a>(&'a self, trace: &'a Digest) -> impl Iterator<Item = &'a AnnotationEvent> {
        self.events.iter().filter(move |e| &e.trace == trace)
    }

    /// The effective disposition of each step of `trace` that has one.
    #[must_use]
    pub fn effective(&self, trace: &Digest) -> BTreeMap<u64, Disposition> {
        let mut out = BTreeMap::new();
        for event in self.of_trace(trace) {
            if let Annotation::Disposition {
                messages,
                disposition,
                ..
            } = &event.annotation
            {
                for id in messages {
                    match disposition.disposition() {
                        Some(d) => out.insert(id.step, d),
                        None => out.remove(&id.step),
                    };
                }
            }
        }
        out
    }

    /// The annotation revision of `trace`: the digest of its disposition and
    /// note events, in order. `None` when it has none.
    #[must_use]
    pub fn revision(&self, trace: &Digest) -> Option<Digest> {
        let decided: Vec<&AnnotationEvent> = self
            .of_trace(trace)
            .filter(|e| {
                matches!(
                    e.annotation,
                    Annotation::Disposition { .. } | Annotation::Note { .. }
                )
            })
            .collect();
        (!decided.is_empty()).then(|| digest_of(&decided))
    }

    /// The derived trajectory `trace` was last committed as, with the
    /// revision it was made from.
    #[must_use]
    pub fn latest_commit<'a>(&'a self, trace: &'a Digest) -> Option<(&'a Digest, &'a Digest)> {
        self.of_trace(trace)
            .filter_map(|e| match &e.annotation {
                Annotation::Commit { derived, revision } => Some((derived, revision)),
                _ => None,
            })
            .last()
    }

    /// The counterfactuals derived from `trace`, in the order made: each
    /// derived trajectory once, at its first event.
    #[must_use]
    pub fn counterfactuals<'a>(&'a self, trace: &'a Digest) -> Vec<&'a AnnotationEvent> {
        let mut seen = std::collections::BTreeSet::new();
        self.of_trace(trace)
            .filter(|e| match &e.annotation {
                Annotation::Counterfactual { derived, .. } => seen.insert(derived.clone()),
                _ => false,
            })
            .collect()
    }

    /// The replays recorded of the derived trajectory `derived`, in order.
    pub fn replays<'a>(&'a self, derived: &'a Digest) -> impl Iterator<Item = &'a AnnotationEvent> {
        self.events.iter().filter(
            move |e| matches!(&e.annotation, Annotation::Replay { derived: d, .. } if d == derived),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disposition(trace: &Digest, steps: &[u64], marking: Marking) -> AnnotationEvent {
        AnnotationEvent::now(
            trace.clone(),
            Annotation::Disposition {
                messages: steps
                    .iter()
                    .map(|s| MessageId::new(trace.clone(), *s))
                    .collect(),
                disposition: marking,
                reason: "because".into(),
            },
            "me",
        )
    }

    #[test]
    fn a_later_disposition_supersedes_an_earlier_one_which_stays_in_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(ANNOTATIONS_FILE);
        let trace = Digest::of(b"t");
        let other = Digest::of(b"o");
        append(&file, &disposition(&trace, &[2, 3], Marking::Omit)).unwrap();
        append(&file, &disposition(&trace, &[3], Marking::ContextOnly)).unwrap();
        append(&file, &disposition(&other, &[2], Marking::Supervise)).unwrap();
        let log = AnnotationLog::read(&file).unwrap();
        assert_eq!(log.events.len(), 3);
        assert_eq!(
            log.effective(&trace),
            BTreeMap::from([(2, Disposition::Omit), (3, Disposition::ContextOnly)])
        );
        let before = log.revision(&trace).unwrap();
        append(&file, &disposition(&trace, &[2], Marking::Restore)).unwrap();
        let log = AnnotationLog::read(&file).unwrap();
        assert_eq!(
            log.effective(&trace),
            BTreeMap::from([(3, Disposition::ContextOnly)])
        );
        assert_ne!(log.revision(&trace).unwrap(), before);
        assert_eq!(log.revision(&Digest::of(b"none")), None);

        // A message of another trace, or no author, is refused.
        let mut wrong = disposition(&trace, &[2], Marking::Omit);
        wrong.annotation = Annotation::Disposition {
            messages: vec![MessageId::new(other.clone(), 2)],
            disposition: Marking::Omit,
            reason: String::new(),
        };
        assert!(append(&file, &wrong).is_err());
        let mut anonymous = disposition(&trace, &[2], Marking::Omit);
        anonymous.author = " ".into();
        assert!(append(&file, &anonymous).is_err());
    }
}
