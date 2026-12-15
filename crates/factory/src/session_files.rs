// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A sessions input as every stage that reads one sees it: which files it
//! holds ([`session_files`]) and each file as a session ([`read_session`]),
//! validated by the one reader of sessions
//! ([`splinter_knowledge::capture::read_session`]), its recognised secrets
//! removed when the stage asks (`redact: true`), and completed from the
//! request log beside it. Two stages that read the same input name the same
//! step of the same session alike only because they read it here. What a
//! host kept beside an execution's `trajectory.json` (its summary and the
//! customer's review) is read with it, as observed intake reads it, and
//! placed on the stretches it is about ([`annotate`]); the
//! summary and review files are never sessions.

use std::path::{Path, PathBuf};

use atif::Trajectory;
use splinter_core::annotation::{Annotation, AnnotationBody};
use splinter_core::digest::Digest;
use splinter_core::factory::items::ITEMS_FILE;
use splinter_data::observed::{locate_step, ObservedExperience};
use splinter_knowledge::capture::host_review::{is_review_file, read_host_review, HostReview};
use splinter_knowledge::capture::Secrets;

/// Why a file of a sessions input is not read as a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unread {
    /// It is not a session.
    NotASession(String),
    /// Its request log cannot be read: it is never learned from under a
    /// prompt it was not held under.
    RequestLogUnreadable(String),
    /// The summary or review a host kept beside it cannot be read: it is
    /// never learned from without what its customer said of it.
    ReviewUnreadable(String),
}

impl Unread {
    /// The exclusion reason a stage records it under, and its detail.
    #[must_use]
    pub fn reason(self) -> (&'static str, String) {
        match self {
            Self::NotASession(why) => ("not_a_session", why),
            Self::RequestLogUnreadable(why) => ("request_log_unreadable", why),
            Self::ReviewUnreadable(why) => ("review_unreadable", why),
        }
    }
}

/// A session read from a file of a sessions input.
#[derive(Clone, Debug)]
pub struct SessionFile {
    /// The session, completed from the request log beside it.
    pub trajectory: Trajectory,
    /// The SHA-256 of the file as read; what a dataset built from it names it
    /// by, and a withdrawal of it is keyed by.
    pub sha256: Digest,
    /// What a host recorded beside it, when it is an execution's
    /// `trajectory.json` and anything was recorded.
    pub review: Option<HostReview>,
}

/// Adds what a host recorded about `session` (its `review`) to the
/// experiences `found` read from it: the verdicts to the last one, each
/// correction as a label on the step it names, in the stretch that holds it.
/// Returns how many corrections named a step no experience holds.
///
/// # Errors
/// An experience's id cannot be computed.
pub fn annotate(
    review: &HostReview,
    session: &Trajectory,
    found: &mut [ObservedExperience],
) -> Result<usize, String> {
    let note = |observed: &mut ObservedExperience, producer, body| {
        let experience = observed.experience.id().map_err(|e| e.to_string())?;
        observed.labels.push(Annotation {
            experience,
            producer,
            body,
        });
        Ok::<_, String>(())
    };
    if let Some(last) = found.last_mut() {
        for (producer, body) in &review.verdicts {
            note(last, producer.clone(), body.clone())?;
        }
    }
    let mut unplaced = 0;
    for (producer, body) in &review.corrections {
        let mut body = body.clone();
        let AnnotationBody::StepLabel { step, .. } = &mut body else {
            continue;
        };
        let placed = locate_step(session, *step).and_then(|(stretch, local)| {
            *step = local;
            found
                .iter_mut()
                .find(|observed| observed.segment == stretch)
        });
        match placed {
            Some(observed) => note(observed, producer.clone(), body)?,
            None => unplaced += 1,
        }
    }
    Ok(unplaced)
}

/// The session in `file`, with what its request log says the model was
/// shown.
///
/// # Errors
/// The file cannot be read at all.
pub fn read_session(file: &Path, secrets: Secrets) -> std::io::Result<Result<SessionFile, Unread>> {
    let bytes = std::fs::read(file)?;
    let (mut session, sha256) = match splinter_knowledge::capture::read_session(&bytes, secrets) {
        Ok(session) => (session.trajectory, session.source_sha256),
        Err(refusal) => return Ok(Err(Unread::NotASession(refusal.to_string()))),
    };
    match shown(file) {
        Ok(Some(shown)) => shown.complete(&mut session),
        Ok(None) => {}
        Err(why) => return Ok(Err(Unread::RequestLogUnreadable(why))),
    }
    let review = match read_host_review(file) {
        Ok(review) => review,
        Err(why) => return Ok(Err(Unread::ReviewUnreadable(why))),
    };
    Ok(Ok(SessionFile {
        trajectory: session,
        sha256,
        review,
    }))
}

/// Where a files input at `root` keeps its files: a pinned recipe input keeps
/// what it was bound to under `files/`, beside its own item index; a stage's
/// product is its own root.
#[must_use]
pub fn bound_files(root: &Path) -> PathBuf {
    if root.join(ITEMS_FILE).is_file() && root.join("files").is_dir() {
        root.join("files")
    } else {
        root.to_path_buf()
    }
}

/// Every `*.json` below a sessions input at `root`, by its path relative to
/// the input, in order.
///
/// # Errors
/// A directory cannot be read.
pub fn session_files(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    fn collect(dir: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                collect(&path, files)?;
            } else if path.extension().is_some_and(|e| e == "json") && !is_review_file(&path) {
                files.push(path);
            }
        }
        Ok(())
    }
    let root = bound_files(root);
    let mut files = Vec::new();
    collect(&root, &mut files).map_err(|e| format!("{}: {e}", root.display()))?;
    files.sort();
    Ok(files
        .into_iter()
        .map(|file| {
            let name = file
                .strip_prefix(&root)
                .unwrap_or(&file)
                .display()
                .to_string();
            (name, file)
        })
        .collect())
}

/// What the model was shown in a session, read from the session's request
/// log: the system prompt and the tools of its first request.
struct Shown {
    system_prompt: Option<String>,
    tools: Vec<serde_json::Value>,
}

/// The suffix of a session's request log: `NAME.json` has `NAME.requests.jsonl`
/// beside it (what sven writes with `--record-requests`).
const REQUEST_LOG_SUFFIX: &str = "requests.jsonl";

/// What the request log beside `session_file` says the model was shown; none
/// when the session has no log.
fn shown(session_file: &Path) -> Result<Option<Shown>, String> {
    let log = session_file.with_extension(REQUEST_LOG_SUFFIX);
    if !log.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&log).map_err(|e| e.to_string())?;
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let line: serde_json::Value =
        serde_json::from_str(first).map_err(|e| format!("its first line is not JSON: {e}"))?;
    let request = line
        .get("request")
        .filter(|r| r.get("messages").is_some_and(serde_json::Value::is_array))
        .ok_or("its first line holds no request with messages")?;
    let system_prompt = request["messages"]
        .get(0)
        .filter(|m| m["role"] == "system")
        .and_then(|m| m["content"].as_str())
        .map(str::to_string);
    let tools = request
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(Some(Shown {
        system_prompt,
        tools,
    }))
}

impl Shown {
    /// Gives `session` what its trace left out: the tools the model was
    /// offered, and the system prompt as the step that leads it, the steps
    /// renumbered. What the trace already holds is kept.
    fn complete(self, session: &mut atif::Trajectory) {
        if session.agent.tool_definitions.is_none() && !self.tools.is_empty() {
            session.agent.tool_definitions = Some(self.tools);
        }
        let leads = session
            .steps
            .first()
            .is_some_and(|s| s.source == atif::StepOrigin::System);
        if let (false, Some(prompt)) = (leads, self.system_prompt) {
            session
                .steps
                .insert(0, atif::TraceStep::new(0, atif::StepOrigin::System, prompt));
            for (position, step) in session.steps.iter_mut().enumerate() {
                step.step_id = position as u64 + 1;
            }
        }
    }
}
