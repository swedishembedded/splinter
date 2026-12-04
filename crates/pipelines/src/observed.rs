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
//! unknown ATIF key, holding a user step, every string redacted
//! ([`splinter_knowledge::capture::redact_session`]) - but without asking
//! the claims projection whether it can render it: an observed session is
//! rendered as the conversation it was. Then:
//!
//! * the session is cut at its compactions ([`splinter_data::observed::segments`]),
//!   and each stretch is the experience of an *observed* task
//!   ([`Environment::OBSERVED`], spec `{"project"}`) whose instruction is the
//!   stretch's first user turn: the person's request, or the summary the agent
//!   was given after a compaction;
//! * its agent steps are labelled ([`splinter_data::observed::judge_steps`])
//!   by the producer [`PRODUCER`], the reason in each label's evidence;
//! * the session's project (the working directory its recorder or importer
//!   wrote, `unknown` when neither did) and start put it on a side
//!   ([`splinter_data::observed::side`]); the experiences of each side are one
//!   experience set.
//!
//! The experience is stamped with the session's own start, not the time of
//! the intake, so taking the same sessions in again stores nothing new and
//! returns the same sets.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};
use splinter_core::annotation::{Annotation, AnnotationBody, Producer};
use splinter_core::clock::FixedClock;
use splinter_core::experience::{Environment, Experience, Provenance, Task};
use splinter_data::observed::{judge_steps, segments, side, Side, SidePolicy};
use splinter_knowledge::capture::redact_session;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_store::experiences::{ExperienceSet, SetId};

/// The producer of the step labels intake writes.
pub const PRODUCER: &str = "observed-session";

/// The task kind of an observed session's experiences.
pub const TASK_KIND: &str = "observed-session";

/// How sessions are taken in.
#[derive(Clone, Debug)]
pub struct ObservedIntake {
    /// Which side each session lands on.
    pub sides: SidePolicy,
    /// The largest session file read, in bytes.
    pub max_bytes: u64,
}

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
        refused: Vec::new(),
    };
    let mut members: BTreeMap<String, Vec<_>> = BTreeMap::new();
    for file in session_files(paths, &mut report.refused) {
        let bytes = match read_capped(&file, intake.max_bytes) {
            Ok(bytes) => bytes,
            Err(reason) => {
                report.refused.push(ObservedRefused { file, reason });
                continue;
            }
        };
        let session = match redact_session(&bytes) {
            Ok(session) => session.trajectory,
            Err(refusal) => {
                report.refused.push(ObservedRefused {
                    file,
                    reason: refusal.to_string(),
                });
                continue;
            }
        };
        report.sessions += 1;
        let project = project_of(&session.extra);
        let started = started_of(&session);
        let side_name = side_name(side(&project, started.as_deref(), &intake.sides));
        for part in segments(&session) {
            let Some(instruction) = first_user_text(&part) else {
                report.without_instruction += 1;
                continue;
            };
            let at = part
                .steps
                .iter()
                .find_map(|s| s.timestamp.clone())
                .or_else(|| started.clone())
                .unwrap_or_default();
            let id = store_segment(ctx, &project, &instruction, part, &at, &mut report.labels)?;
            report.segments += 1;
            let list = members.entry(side_name.to_string()).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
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

fn store_segment(
    ctx: &Context,
    project: &str,
    instruction: &str,
    part: atif::Trajectory,
    at: &str,
    labels: &mut BTreeMap<String, usize>,
) -> Result<splinter_core::experience::ExperienceId, OrchestratorError> {
    let environment = Environment::new(Environment::OBSERVED, json!({ "project": project }));
    let task = Task::new(TASK_KIND, Vec::new(), environment, instruction, Vec::new())?;
    ctx.tasks().put(&task)?;
    let solver = part
        .agent
        .model_name
        .clone()
        .unwrap_or_else(|| part.agent.name.clone());
    let judged = judge_steps(&part);
    let experience = Experience::new(
        task,
        part,
        None,
        Provenance::new(solver, &FixedClock::new(at)),
    )?;
    let store = ctx.experiences();
    let id = store.put(&experience)?;
    for judgement in judged {
        let reason = serde_json::to_value(judgement.reason).unwrap_or(Value::Null);
        let key = format!(
            "{}:{}",
            serde_json::to_value(judgement.label)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default(),
            reason.as_str().unwrap_or_default()
        );
        *labels.entry(key).or_default() += 1;
        store.annotate(&Annotation {
            experience: id.clone(),
            producer: Producer {
                name: PRODUCER.into(),
                version: "1".into(),
            },
            body: AnnotationBody::StepLabel {
                step: judgement.step,
                label: judgement.label,
                evidence: json!({ "reason": reason }),
            },
        })?;
    }
    Ok(id)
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
        } else if path.extension().is_some_and(|e| e == "json") {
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

/// The project a session worked in: the working directory its recorder or
/// importer wrote, or `unknown`, one group for every session that names none.
fn project_of(extra: &Option<Value>) -> String {
    let extra = extra.as_ref();
    ["/import/working_directory", "/sven/working_directory"]
        .iter()
        .find_map(|pointer| {
            extra
                .and_then(|e| e.pointer(pointer))
                .and_then(Value::as_str)
        })
        .filter(|p| !p.is_empty())
        .unwrap_or("unknown")
        .to_string()
}

fn started_of(session: &atif::Trajectory) -> Option<String> {
    session
        .extra
        .as_ref()
        .and_then(|e| e.pointer("/sven/created_at"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| session.steps.iter().find_map(|s| s.timestamp.clone()))
}

fn first_user_text(part: &atif::Trajectory) -> Option<String> {
    part.steps
        .iter()
        .find(|s| s.source == atif::StepOrigin::User)
        .and_then(|s| s.message.as_text())
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
}

fn side_name(side: Side) -> &'static str {
    match side {
        Side::Train => "train",
        Side::Development => "development",
        Side::Exam => "exam",
    }
}
