// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching an autonomous agent
// from another machine without being able to disturb it, for its clients. If
// your team needs expertise in supervising agent runs then you can procure
// our services by sending an email to info@swedishembedded.com.

//! What a run's status endpoint says of a running attempt: a summary of
//! where it stands, and a bounded snapshot of its session's transcript read
//! through sven. Both are plain data a reader on another host parses; the
//! endpoint serves them read-only, and a correction stays with the host the
//! attempt runs on.

use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use splinter_agent::live::{Entry, Follower, LiveError, LiveEvent, Next, SessionState, Transcript};
use splinter_factory::live::{LiveAttempt, LiveIdentity};

use super::{target_via, LiveStatus, RunningAttempt};

/// How long a snapshot waits for a session that goes on being busy.
const SNAPSHOT_AT_MOST: Duration = Duration::from_secs(2);
/// How long a session must be quiet, once its history arrived, for its
/// snapshot to be taken.
const SNAPSHOT_QUIET: Duration = Duration::from_millis(250);
/// The most events one snapshot takes in.
const SNAPSHOT_EVENTS: usize = 4096;

/// Where a running attempt stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttemptState {
    /// Its session is running a turn.
    Running,
    /// Its session waits for the next message.
    Idle,
    /// Its socket serves the session, which did not say its state.
    Live,
    /// Its session cannot be reached any more; it has no result, so it is
    /// not a success.
    Gone,
    /// It never served a live session.
    Unavailable,
    /// Its trial finished; its stage grades it.
    Finished,
}

/// One running attempt as the endpoint lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptSummary {
    /// Its name (`stage/task#slot.attempt`).
    pub name: String,
    /// Its stage.
    pub stage: String,
    /// Its task.
    pub task: String,
    /// When it started (RFC 3339), as its worker recorded it.
    pub started_at: Option<String>,
    /// Who ran where.
    pub identity: LiveIdentity,
    /// Its session's durable id, when it served one.
    pub session_id: Option<String>,
    /// Where it stands.
    pub state: AttemptState,
    /// Why it is gone or has no live view.
    pub reason: Option<String>,
}

impl AttemptSummary {
    /// `attempt` standing at `status`.
    #[must_use]
    pub fn of(attempt: &LiveAttempt, status: &LiveStatus) -> Self {
        let (state, reason) = match status {
            LiveStatus::Live(Some(SessionState::Running)) => (AttemptState::Running, None),
            LiveStatus::Live(Some(SessionState::Idle)) => (AttemptState::Idle, None),
            LiveStatus::Live(_) => (AttemptState::Live, None),
            LiveStatus::Gone(why) => (AttemptState::Gone, Some(why.clone())),
            LiveStatus::Unavailable(why) => (AttemptState::Unavailable, Some(why.clone())),
            LiveStatus::Finished => (AttemptState::Finished, None),
        };
        Self {
            name: attempt.name(),
            stage: attempt.slot.pass.clone(),
            task: attempt.slot.task.clone(),
            started_at: attempt.started_at.clone(),
            identity: attempt.identity.clone(),
            session_id: attempt.session_id.clone(),
            state,
            reason,
        }
    }
}

impl From<&RunningAttempt> for AttemptSummary {
    fn from(running: &RunningAttempt) -> Self {
        Self::of(&running.attempt, &running.status)
    }
}

/// One attempt's session as far as it was read: the summary, and what its
/// transcript held (the last entries, bounded as a followed session's is).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveSnapshot {
    /// The attempt.
    pub attempt: AttemptSummary,
    /// The session's id, once its socket named it.
    pub session_id: Option<String>,
    /// Its state, once reported.
    pub state: Option<SessionState>,
    /// The entries, oldest first.
    pub entries: Vec<Entry>,
    /// How many older entries were let go of.
    pub earlier: usize,
    /// The answer being written, while it streams.
    pub writing: Option<String>,
    /// Input tokens counted, once a request reported some.
    pub input_tokens: Option<u64>,
    /// Output tokens counted, once a request reported some.
    pub output_tokens: Option<u64>,
    /// Events were lost: what is held is incomplete.
    pub incomplete: bool,
    /// How many corrections were delivered to the running turn.
    pub corrections: usize,
    /// Why reading stopped before the time was up: the session's run is
    /// over, or it could not be followed.
    pub ended: Option<String>,
}

/// Reads `attempt`'s session through the `sven` executable `sven`: its
/// history and what follows until it is quiet, a little time has passed or
/// enough was taken in. A read never sends anything to the session.
///
/// # Errors
/// The attempt never served a session, its session cannot be reached, or
/// `sven` cannot be started.
pub fn snapshot(
    sven: &Path,
    attempt: &LiveAttempt,
    status: &LiveStatus,
) -> Result<LiveSnapshot, LiveError> {
    let mut follower = Follower::start(&target_via(sven, attempt)?, SNAPSHOT_EVENTS)?;
    let mut transcript = Transcript::default();
    let mut ended = None;
    let (deadline, mut taken, mut quiet) = (Instant::now() + SNAPSHOT_AT_MOST, 0, false);
    while taken < SNAPSHOT_EVENTS {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        match follower.next(if quiet {
            SNAPSHOT_QUIET.min(left)
        } else {
            left
        }) {
            Next::Event(event) => {
                taken += 1;
                quiet |= matches!(event, LiveEvent::History(_));
                transcript.apply(&event);
            }
            Next::Waiting => break,
            Next::Ended(why) => {
                ended = Some(why.unwrap_or_else(|| "the session's run is over".to_owned()));
                break;
            }
        }
    }
    Ok(LiveSnapshot {
        attempt: AttemptSummary::of(attempt, status),
        session_id: transcript.session_id,
        state: transcript.state,
        entries: transcript.entries.into_iter().collect(),
        earlier: transcript.earlier,
        writing: Some(transcript.writing).filter(|w| !w.is_empty()),
        input_tokens: transcript.input_tokens,
        output_tokens: transcript.output_tokens,
        incomplete: transcript.incomplete,
        corrections: transcript.corrections,
        ended,
    })
}
