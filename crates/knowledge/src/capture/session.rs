// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements session intake that grounds every learned
// fact in exact, traceable bytes, for its clients. If your team needs
// expertise in training-data provenance or secret hygiene, you can
// procure our services by sending an email to info@swedishembedded.com.

//! One recorded session of an agent with a person, captured as a source.
//!
//! The bytes are an ATIF trajectory. They are accepted when they parse, pass
//! ATIF's own validation, can be rendered by the training projection
//! ([`splinter_data::projection_refusal`] names the step that cannot) and
//! hold a user step. A structural key ATIF v1.7 does not define is refused
//! with its JSON path ([`atif_keys`]) instead of being dropped. Every string in the trajectory then has its secrets
//! removed ([`crate::redact`]) before anything is addressed, so a stored
//! part, the origin and anything later shown to a model never hold one; the
//! origin records which step each removal was in. The parts are those of
//! [`crate::session`].
//!
//! The origin also records the SHA-256 of the bytes as read, the number of
//! image segments the text parts leave out, and the namespaced `extra`
//! records of [`PASS_THROUGH_RECORDS`], verbatim and addressed by digest.
//!
//! A session that carries a host's usage record ([`USAGE_RECORD`]) is a
//! customer's: whatever the reader asked, its secrets are removed and every
//! string is put through the personal-data scrubber
//! ([`splinter_data::pii::Scrubber`]); the detectors' version and the counts
//! of what they replaced are recorded ([`PiiScrub`]). The usage record itself
//! is a control record of the host and is kept as written.
//!
//! The same file captured again is the same source: its address covers the
//! redacted content and what the origin records, which for the same bytes is
//! the same.

use std::collections::BTreeMap;

use std::path::Path;

use atif::{validate_trajectory, ContentSegment, MessageBody, StepOrigin, TraceStep, Trajectory};
use serde_json::Value;
use splinter_core::clock::Clock;
use splinter_core::digest::{canonical_json, Digest};
use splinter_core::extra::extra_records;
use splinter_core::session_grant::{unstated_session, usage_terms, UsageRecordError, USAGE_RECORD};
use splinter_core::source::{
    CapturedSource, Origin, PartContent, PiiScrub, Redaction, SourceError,
};
use splinter_core::terms::{Terms, UsagePolicy};
use splinter_data::pii::{Counts, Scrubber, DETECTORS_VERSION};
use splinter_data::{projection_refusal, Unprojectable};

use super::atif_keys::unknown_key;
use super::{read_capped, CaptureError};
use crate::redact::{redact, secret_value_in, Redacted, KIND_CREDENTIAL};
use crate::session::{part_name, Role, TRAJECTORY_PART};

/// The default cap on one session file's size, in bytes: a session is a whole
/// working conversation with its tool output, far larger than a document.
pub const DEFAULT_MAX_SESSION_BYTES: u64 = 64 * 1024 * 1024;

/// The producer-namespaced `extra` records an import keeps in the origin.
/// They are a data contract read from the file, not types of the producer.
pub const PASS_THROUGH_RECORDS: [&str; 3] = ["sven.gate", "sven.memory", USAGE_RECORD];

/// Why a session is not captured.
#[derive(Debug, thiserror::Error)]
pub enum SessionRefusal {
    /// The bytes are not an ATIF trajectory.
    #[error("not an ATIF trajectory: {0}")]
    NotATrajectory(String),
    /// A structural key ATIF v1.7 does not define; importing would drop it.
    #[error("unknown ATIF key at {path}: refusing to drop it silently")]
    UnknownKey {
        /// The JSON path of the key.
        path: String,
    },
    /// A trajectory that breaks ATIF's rules.
    #[error("invalid ATIF: {}", .0.join("; "))]
    Invalid(Vec<String>),
    /// The training projection cannot render it.
    #[error("the training projection refuses it: {0}")]
    Unprojectable(Unprojectable),
    /// Nothing the person said.
    #[error("it has no user step, so nothing in it was taught")]
    NoUserStep,
    /// The usage record cannot be read, so what may be done with the session
    /// is unknown and the session is not taken.
    #[error(transparent)]
    Usage(#[from] UsageRecordError),
    /// The source could not be built.
    #[error(transparent)]
    Source(#[from] SourceError),
    /// The redacted trajectory could not be written.
    #[error("the redacted trajectory could not be written: {0}")]
    Write(serde_json::Error),
}

/// Captures the session file at `path`, refused when it is larger than
/// `max_bytes`; the error names the file. `policy` is what the operator
/// states about a session that carries no usage record
/// ([`session_terms`]).
pub fn capture_session_file(
    path: &Path,
    max_bytes: u64,
    clock: &dyn Clock,
    secrets: Secrets,
    policy: Option<UsagePolicy>,
) -> Result<CapturedSource, CaptureError> {
    let bytes = read_capped(path, max_bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(CaptureError::TooLarge {
            path: path.to_path_buf(),
            limit: max_bytes,
        });
    }
    capture_session_under(&bytes, clock, secrets, policy).map_err(|source| CaptureError::Session {
        path: path.to_path_buf(),
        source,
    })
}

/// A session's trajectory with its secrets removed: what [`redact_session`]
/// reads from the bytes of one.
#[derive(Debug)]
pub struct RedactedSession {
    /// The trajectory, every string of it redacted.
    pub trajectory: Trajectory,
    /// Which step each removal was in, and of what kind.
    pub redactions: Vec<Redaction>,
    /// The SHA-256 of the bytes as read.
    pub source_sha256: Digest,
    /// The personal-data scrub of a session carrying a host's usage record;
    /// `None` for any other session.
    pub scrub: Option<PiiScrub>,
}

/// Reads the ATIF trajectory `bytes` as a session: parsed, refused for a
/// structural key ATIF does not define, validated, holding a user step, and
/// every string redacted. Everything [`capture_session`] does except asking
/// whether the training projection can render it, so a caller that renders a
/// session its own way removes secrets exactly as a captured one has them
/// removed.
pub fn redact_session(bytes: &[u8]) -> Result<RedactedSession, SessionRefusal> {
    read_session(bytes, Secrets::Removed)
}

/// What a reader of a session does with the secrets it recognises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Secrets {
    /// Left as written: the filter recognises shapes, and ordinary words
    /// about a password have the shape of one.
    Kept,
    /// Replaced ([`crate::redact::redact`]).
    Removed,
}

impl Secrets {
    /// What a reader asked with `redact` does: removed when it is set, kept
    /// otherwise.
    #[must_use]
    pub fn of(redact: bool) -> Self {
        if redact {
            Self::Removed
        } else {
            Self::Kept
        }
    }
}

/// Reads the ATIF trajectory `bytes` as [`redact_session`] does, its secrets
/// removed or kept as `secrets` says; kept, it lists no redaction.
pub fn read_session(bytes: &[u8], secrets: Secrets) -> Result<RedactedSession, SessionRefusal> {
    let document: Value =
        serde_json::from_slice(bytes).map_err(|e| SessionRefusal::NotATrajectory(e.to_string()))?;
    if let Some(path) = unknown_key(&document) {
        return Err(SessionRefusal::UnknownKey { path });
    }
    let raw: Trajectory = serde_json::from_value(document)
        .map_err(|e| SessionRefusal::NotATrajectory(e.to_string()))?;
    validate_trajectory(&raw).map_err(|errors| {
        SessionRefusal::Invalid(errors.iter().map(ToString::to_string).collect())
    })?;
    if !raw.steps.iter().any(|s| s.source == StepOrigin::User) {
        return Err(SessionRefusal::NoUserStep);
    }
    let customer = has_usage_record(&raw);
    if secrets == Secrets::Kept && !customer {
        return Ok(RedactedSession {
            trajectory: raw,
            redactions: Vec::new(),
            source_sha256: Digest::sha256_of(bytes),
            scrub: None,
        });
    }
    let mut value = serde_json::to_value(&raw).map_err(SessionRefusal::Write)?;
    let usage = take_usage_record(&mut value);
    let mut found = Found::default();
    redact_trajectory(&mut value, &mut found);
    let scrub = customer.then(|| scrub_personal_data(&mut value));
    put_usage_record(&mut value, usage);
    let trajectory: Trajectory = serde_json::from_value(value)
        .map_err(|e| SessionRefusal::NotATrajectory(format!("after redaction: {e}")))?;
    Ok(RedactedSession {
        trajectory,
        redactions: found.into_redactions(),
        source_sha256: Digest::sha256_of(bytes),
        scrub,
    })
}

/// Whether the trajectory carries a host's usage record: a customer's
/// session, whose secrets and personal data are always removed.
fn has_usage_record(trajectory: &Trajectory) -> bool {
    trajectory
        .extra
        .as_ref()
        .and_then(|extra| extra.get("sven"))
        .and_then(|sven| sven.get("usage_record"))
        .is_some()
}

/// Takes the usage record out of the trajectory `value`, so that nothing
/// rewrites the host's control record (a terms reference can have the shape
/// of a token).
fn take_usage_record(value: &mut Value) -> Option<Value> {
    value
        .get_mut("extra")
        .and_then(|extra| extra.get_mut("sven"))
        .and_then(Value::as_object_mut)
        .and_then(|sven| sven.remove("usage_record"))
}

fn put_usage_record(value: &mut Value, usage: Option<Value>) {
    let Some(usage) = usage else { return };
    if let Some(sven) = value
        .get_mut("extra")
        .and_then(|extra| extra.get_mut("sven"))
        .and_then(Value::as_object_mut)
    {
        sven.insert("usage_record".into(), usage);
    }
}

/// Scrubs personal data from what was said and done in the trajectory
/// `value` (each step's message, reasoning, call arguments and observed
/// results, the notes, and every subagent's the same way) and says what was
/// replaced. Structural fields (ids, timestamps, names, `extra`) are left as
/// written: a timestamp has the shape of a phone number.
fn scrub_personal_data(value: &mut Value) -> PiiScrub {
    let mut counts = Counts::new();
    scrub_said(&Scrubber::new(), value, &mut counts);
    PiiScrub {
        detectors_version: DETECTORS_VERSION,
        counts: counts
            .into_iter()
            .map(|(kind, n)| (kind.label().to_string(), n))
            .collect(),
    }
}

fn scrub_said(scrubber: &Scrubber, trajectory: &mut Value, counts: &mut Counts) {
    let mut add = |value: Option<&mut Value>| {
        if let Some(value) = value {
            for (kind, n) in scrubber.scrub_value(value) {
                *counts.entry(kind).or_insert(0) += n;
            }
        }
    };
    add(trajectory.get_mut("notes"));
    if let Some(Value::Array(steps)) = trajectory.get_mut("steps") {
        for step in steps {
            add(step.get_mut("message"));
            add(step.get_mut("reasoning_content"));
            if let Some(Value::Array(calls)) = step.get_mut("tool_calls") {
                for call in calls {
                    add(call.get_mut("arguments"));
                }
            }
            if let Some(Value::Array(results)) = step
                .get_mut("observation")
                .and_then(|o| o.get_mut("results"))
            {
                for result in results {
                    add(result.get_mut("content"));
                }
            }
        }
    }
    if let Some(Value::Array(nested)) = trajectory.get_mut("subagent_trajectories") {
        for child in nested {
            scrub_said(scrubber, child, counts);
        }
    }
}

/// The terms a session is taken under: those of its usage record, narrowed by
/// the operator's `policy` when it states one, or the policy's alone for a
/// session with no record. A session under neither is [`Terms::unknown`]:
/// nothing was said that lets anyone train on it. A policy never widens a
/// record, and never replaces the record's consent (its owner, scope, expiry
/// and grant).
pub fn session_terms(
    trajectory: &Trajectory,
    policy: Option<UsagePolicy>,
) -> Result<Terms, SessionRefusal> {
    let recorded = usage_terms(trajectory)?;
    let stated = policy.map(|p| p.terms(p.as_str()));
    Ok(match (recorded, stated) {
        (None, None) => unstated_session(),
        (None, Some(stated)) => stated,
        (Some(recorded), None) => recorded,
        (Some(recorded), Some(stated)) => {
            let consent = recorded.consent.clone();
            Terms::combine(&[recorded.clone(), stated]).map_or(recorded, |mut both| {
                both.consent = consent;
                both
            })
        }
    })
}

/// Captures the ATIF trajectory `bytes` as a session source taken under
/// [`session_terms`] with no operator policy; see the module documentation.
pub fn capture_session(
    bytes: &[u8],
    clock: &dyn Clock,
    secrets: Secrets,
) -> Result<CapturedSource, SessionRefusal> {
    capture_session_under(bytes, clock, secrets, None)
}

/// [`capture_session`] with the operator's `policy` for a session that has
/// no usage record.
pub fn capture_session_under(
    bytes: &[u8],
    clock: &dyn Clock,
    secrets: Secrets,
    policy: Option<UsagePolicy>,
) -> Result<CapturedSource, SessionRefusal> {
    let RedactedSession {
        trajectory,
        redactions,
        source_sha256,
        scrub,
    } = read_session(bytes, secrets)?;
    if let Some(refusal) = projection_refusal(&trajectory) {
        return Err(SessionRefusal::Unprojectable(refusal));
    }

    let mut parts = vec![PartContent {
        name: TRAJECTORY_PART.into(),
        media_type: "application/json".into(),
        bytes: canonical_json(&trajectory).map_err(SessionRefusal::Write)?,
    }];
    for step in &trajectory.steps {
        parts.extend(step_parts(step));
    }
    let origin = Origin::Session {
        session_id: trajectory.session_id.clone(),
        agent: format!("{} {}", trajectory.agent.name, trajectory.agent.version),
        redactions,
        source_sha256: Some(source_sha256),
        dropped_images: dropped_images(&trajectory),
        extra_records: extra_records(&trajectory, &PASS_THROUGH_RECORDS)
            .map_err(SessionRefusal::Write)?,
        scrub,
    };
    let terms = session_terms(&trajectory, policy)?;
    Ok(CapturedSource::new(origin, parts, clock)?.with_terms(terms)?)
}

/// The parts of one step: its text, its calls, its observation.
fn step_parts(step: &TraceStep) -> Vec<PartContent> {
    let mut parts = Vec::new();
    let mut push = |role: Role, text: String| {
        if !text.is_empty() {
            parts.push(PartContent {
                name: part_name(step.step_id, role),
                media_type: "text/plain".into(),
                bytes: text.into_bytes(),
            });
        }
    };
    match step.source {
        StepOrigin::System => {}
        StepOrigin::User => push(Role::User, text_of(&step.message)),
        StepOrigin::Agent => {
            push(Role::Agent, text_of(&step.message));
            let calls: Vec<String> = step
                .tool_calls
                .iter()
                .flatten()
                .map(|c| format!("{} {}", c.function_name, c.arguments))
                .collect();
            push(Role::Calls, calls.join("\n"));
            let observed: Vec<String> = step
                .observation
                .iter()
                .flat_map(|o| &o.results)
                .filter_map(|r| r.content.as_ref().map(text_of))
                .collect();
            push(Role::Observation, observed.join("\n"));
        }
    }
    parts
}

/// The conversation of `trajectory` as Markdown: each text part a captured
/// session keeps (what the person and the agent said, the agent's tool calls
/// and what they returned), under a heading naming its part, in order. What
/// a model is shown of a session it reads as a document; images carry none.
#[must_use]
pub fn conversation_markdown(trajectory: &Trajectory) -> String {
    let mut out = String::new();
    for part in trajectory.steps.iter().flat_map(step_parts) {
        out.push_str(&format!(
            "## {}\n\n{}\n\n",
            part.name,
            String::from_utf8_lossy(&part.bytes).trim_end()
        ));
    }
    out
}

/// How many image segments the trajectory holds, in messages and results,
/// subagents included: the parts are text and keep none of them.
fn dropped_images(trajectory: &Trajectory) -> u32 {
    let in_body = |body: &MessageBody| match body {
        MessageBody::Text(_) => 0,
        MessageBody::Segments(segments) => segments
            .iter()
            .filter(|s| matches!(s, ContentSegment::Image { .. }))
            .count(),
    };
    let own: usize = trajectory
        .steps
        .iter()
        .map(|step| {
            in_body(&step.message)
                + step
                    .observation
                    .iter()
                    .flat_map(|o| &o.results)
                    .filter_map(|r| r.content.as_ref())
                    .map(in_body)
                    .sum::<usize>()
        })
        .sum();
    let nested: u32 = trajectory
        .subagent_trajectories
        .iter()
        .flatten()
        .map(dropped_images)
        .sum();
    u32::try_from(own)
        .unwrap_or(u32::MAX)
        .saturating_add(nested)
}

/// The text of `body`; images carry none.
fn text_of(body: &MessageBody) -> String {
    match body {
        MessageBody::Text(text) => text.clone(),
        MessageBody::Segments(segments) => segments
            .iter()
            .filter_map(|s| match s {
                ContentSegment::Text { text } => Some(text.as_str()),
                ContentSegment::Image { .. } => None,
            })
            .collect(),
    }
}

/// What redaction removed, by step and kind.
#[derive(Default)]
struct Found(BTreeMap<(Option<u64>, String), u32>);

impl Found {
    fn add(&mut self, step: Option<u64>, kind: &str, count: u32) {
        *self.0.entry((step, kind.to_string())).or_default() += count;
    }

    fn into_redactions(self) -> Vec<Redaction> {
        self.0
            .into_iter()
            .map(|((step, kind), count)| Redaction { step, kind, count })
            .collect()
    }
}

/// Redacts every string of the trajectory `value`, remembering which step it
/// was in.
fn redact_trajectory(value: &mut Value, found: &mut Found) {
    let Value::Object(root) = value else {
        return;
    };
    for (key, child) in root.iter_mut() {
        match (key.as_str(), child) {
            ("steps", Value::Array(steps)) => {
                for step in steps {
                    let id = step.get("step_id").and_then(Value::as_u64);
                    redact_value(step, id, found);
                }
            }
            (_, child) => redact_value(child, None, found),
        }
    }
}

fn redact_value(value: &mut Value, step: Option<u64>, found: &mut Found) {
    match value {
        Value::String(text) => {
            let Redacted {
                text: clean,
                found: removed,
            } = redact(text);
            if !removed.is_empty() {
                *text = clean;
                for (kind, count) in removed {
                    found.add(step, kind, count);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|v| redact_value(v, step, found)),
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match child {
                    Value::String(text) if secret_value_in(key, text) => {
                        *child = Value::String(crate::redact::marker(KIND_CREDENTIAL));
                        found.add(step, KIND_CREDENTIAL, 1);
                    }
                    child => redact_value(child, step, found),
                }
            }
        }
        _ => {}
    }
}
