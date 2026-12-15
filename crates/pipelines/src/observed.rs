// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A developer's recorded sven sessions taken in as experiences to learn from.
//!
//! Each file (or every `*.json` under a directory, in path order) is read as
//! a session the way `session add` reads one - validated, refused for an
//! unknown ATIF key, holding a user step, its recognised secrets removed
//! when the intake asks ([`splinter_knowledge::capture::read_session`]) - but without asking
//! the claims projection whether it can render it: an observed session is
//! rendered as the conversation it was. Then:
//!
//! * the session is cut at its compactions ([`splinter_data::observed::segments`]),
//!   and each stretch is the experience of an *observed* task
//!   ([`Environment::OBSERVED`], spec `{"project"}`) whose instruction is the
//!   stretch's first user turn: the person's request, or the summary the agent
//!   was given after a compaction;
//! * its agent steps are labelled ([`splinter_data::observed::judge_steps`])
//!   by [`splinter_data::observed::LABEL_PRODUCER`], the reason in each
//!   label's evidence;
//! * the session's project (the working directory its recorder or importer
//!   wrote, `unknown` when neither did) and start put it on a side
//!   ([`splinter_data::observed::side`]); the experiences of each side are one
//!   experience set.
//!
//! A trajectory named `trajectory.json` is an execution a host recorded, and
//! what it kept beside it is read too ([`splinter_knowledge::capture::host_review`]): the
//! verification verdict of its gates and the customer's acceptance verdict
//! annotate the execution's last experience (the stretch that ended it), and
//! each correction labels the step it names in the experience that holds
//! it. A summary or review that cannot be read refuses the session.
//!
//! The experience is stamped with the session's own start, not the time of
//! the intake, so taking the same sessions in again stores nothing new and
//! returns the same sets.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;

use atif::Trajectory;
use splinter_core::annotation::{Annotation, AnnotationBody, Producer};
use splinter_core::terms::UsagePolicy;
use splinter_data::observed::{experiences, project, side, started, Side, SidePolicy};
use splinter_data::observed::{locate_step, ObservedExperience};
use splinter_knowledge::capture::{read_session, session_terms, Secrets};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_store::experiences::{ExperienceSet, SetId};

use splinter_knowledge::capture::host_review::{is_review_file, read_host_review, HostReview};

/// How sessions are taken in.
#[derive(Clone, Debug)]
pub struct ObservedIntake {
    /// Which side each session lands on.
    pub sides: SidePolicy,
    /// The largest session file read, in bytes.
    pub max_bytes: u64,
    /// Remove the secrets recognised in a session before it is read
    /// ([`splinter_knowledge::redact`]); off, a session is read as said.
    pub redact: bool,
    /// What the operator states about sessions that carry no usage record,
    /// their own; a record's terms can only be narrowed by it. Without it the
    /// experiences are taken under unknown terms and no dataset made from them
    /// can be trained on ([`splinter_knowledge::capture::session_terms`]).
    pub usage_policy: Option<UsagePolicy>,
}

/// The name an intake statement is made under.
const INTAKE_PRODUCER: &str = "splinter-intake";

/// One side's experiences.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SideSet {
    /// Its experience set.
    pub set: SetId,
    /// How many experiences it holds.
    pub experiences: usize,
}

/// A file that was not taken in, and why.
#[derive(Clone, Debug, Serialize)]
pub struct ObservedRefused {
    /// The file.
    pub file: PathBuf,
    /// Why.
    pub reason: String,
}

/// What an intake took in.
#[derive(Clone, Debug, Serialize)]
pub struct IngestedObserved {
    /// The policy that put the sessions on their sides, its seed included:
    /// the same policy over the same sessions gives the same sides.
    pub policy: SidePolicy,
    /// Sessions taken in.
    pub sessions: usize,
    /// Experiences they became, one per stretch between compactions.
    pub segments: usize,
    /// Stretches with no user turn, which have no instruction and are left out.
    pub without_instruction: usize,
    /// The experience set of each side that has experiences, by side name.
    pub sides: BTreeMap<String, SideSet>,
    /// Step labels written, by `label:reason`.
    pub labels: BTreeMap<String, usize>,
    /// Sessions a host recorded a summary or a review for.
    pub reviewed: usize,
    /// Corrections naming a step no experience of their session holds (a
    /// step left out with its stretch), not written.
    pub unplaced_corrections: usize,
    /// Files not taken in.
    pub refused: Vec<ObservedRefused>,
}

/// Takes the sessions under `paths` in as `intake` says; see the module
/// documentation.
///
/// # Errors
///
/// [`OrchestratorError`] when the store cannot be read or written. A file
/// that is not a usable session is in [`IngestedObserved::refused`].
pub fn ingest_observed_sessions(
    ctx: &Context,
    paths: &[PathBuf],
    intake: &ObservedIntake,
) -> Result<IngestedObserved, OrchestratorError> {
    let mut report = IngestedObserved {
        policy: intake.sides.clone(),
        sessions: 0,
        segments: 0,
        without_instruction: 0,
        sides: BTreeMap::new(),
        labels: BTreeMap::new(),
        reviewed: 0,
        unplaced_corrections: 0,
        refused: Vec::new(),
    };
    let admission = crate::tenancy::admission(ctx)?;
    let mut members: BTreeMap<String, Vec<_>> = BTreeMap::new();
    for file in session_files(paths, &mut report.refused) {
        let bytes = match read_capped(&file, intake.max_bytes) {
            Ok(bytes) => bytes,
            Err(reason) => {
                report.refused.push(ObservedRefused { file, reason });
                continue;
            }
        };
        let read = match read_session(&bytes, Secrets::of(intake.redact)) {
            Ok(read) => read,
            Err(refusal) => {
                report.refused.push(ObservedRefused {
                    file,
                    reason: refusal.to_string(),
                });
                continue;
            }
        };
        let terms = match session_terms(&read.trajectory, intake.usage_policy) {
            Ok(terms) => terms,
            Err(refusal) => {
                report.refused.push(ObservedRefused {
                    file,
                    reason: refusal.to_string(),
                });
                continue;
            }
        };
        if let Err(why) = admission.admits(&terms) {
            report.refused.push(ObservedRefused { file, reason: why });
            continue;
        }
        let review = match read_host_review(&file) {
            Ok(review) => review,
            Err(reason) => {
                report.refused.push(ObservedRefused { file, reason });
                continue;
            }
        };
        let session = read.trajectory;
        report.sessions += 1;
        let side_name = side_name(side(
            &project(&session),
            started(&session).as_deref(),
            &intake.sides,
        ));
        let (found, without_instruction) = experiences(&session)?;
        report.without_instruction += without_instruction;
        let store = ctx.experiences();
        for observed in &found {
            ctx.tasks().put(&observed.task)?;
            let id = store.put(&observed.experience)?;
            store.annotate(&Annotation {
                experience: id.clone(),
                producer: Producer {
                    name: INTAKE_PRODUCER.into(),
                    version: "1".into(),
                },
                body: AnnotationBody::Intake {
                    terms: terms.clone(),
                    session_sha256: read.source_sha256.clone(),
                    scrub: read.scrub.clone(),
                },
            })?;
            for label in &observed.labels {
                if let AnnotationBody::StepLabel {
                    label, evidence, ..
                } = &label.body
                {
                    let key = format!(
                        "{}:{}",
                        serde_json::to_value(label)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_default(),
                        evidence["reason"].as_str().unwrap_or_default()
                    );
                    *report.labels.entry(key).or_default() += 1;
                }
                store.annotate(label)?;
            }
            report.segments += 1;
            let list = members.entry(side_name.to_string()).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
        }
        if let Some(review) = review {
            report.reviewed += 1;
            report.unplaced_corrections += annotate_review(ctx, &session, &found, review)?;
        }
    }
    let store = ctx.experiences();
    for (name, list) in members {
        let experiences = list.len();
        let set = store.put_set(&ExperienceSet {
            name: format!("observed sessions: {name}"),
            members: list,
        })?;
        report.sides.insert(name, SideSet { set, experiences });
    }
    Ok(report)
}

/// Writes what a host recorded about one execution: its verdicts on the
/// last of `found` (the stretch that ended it), each correction on the
/// experience holding its step (the session's step id read as the
/// stretch's). Returns how many corrections name a step none holds.
fn annotate_review(
    ctx: &Context,
    session: &Trajectory,
    found: &[ObservedExperience],
    review: HostReview,
) -> Result<usize, OrchestratorError> {
    let store = ctx.experiences();
    let note = |observed: &ObservedExperience, producer: Producer, body: AnnotationBody| {
        Ok::<_, OrchestratorError>(store.annotate(&Annotation {
            experience: observed.experience.id()?,
            producer,
            body,
        })?)
    };
    if let Some(last) = found.last() {
        for (producer, body) in review.verdicts {
            note(last, producer, body)?;
        }
    }
    let mut unplaced = 0;
    for (producer, mut body) in review.corrections {
        let AnnotationBody::StepLabel { step, .. } = &mut body else {
            continue;
        };
        let holder = locate_step(session, *step).and_then(|(stretch, local)| {
            *step = local;
            found.iter().find(|observed| observed.segment == stretch)
        });
        match holder {
            Some(observed) => note(observed, producer, body)?,
            None => unplaced += 1,
        }
    }
    Ok(unplaced)
}

/// The files under `paths`: a file as given, a directory's `*.json` files
/// recursively; all in path order, each once.
fn session_files(paths: &[PathBuf], refused: &mut Vec<ObservedRefused>) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            collect(path, &mut files, refused);
        } else {
            files.push(path.clone());
        }
    }
    files.sort();
    files.dedup();
    files
}

fn collect(dir: &Path, files: &mut Vec<PathBuf>, refused: &mut Vec<ObservedRefused>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => {
            refused.push(ObservedRefused {
                file: dir.to_path_buf(),
                reason: error.to_string(),
            });
            return;
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, files, refused);
        } else if path.extension().is_some_and(|e| e == "json") && !is_review_file(&path) {
            files.push(path);
        }
    }
}

fn read_capped(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > max_bytes {
        return Err(format!("{size} bytes, more than the {max_bytes} taken"));
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

fn side_name(side: Side) -> &'static str {
    match side {
        Side::Train => "train",
        Side::Development => "development",
        Side::Exam => "exam",
    }
}
