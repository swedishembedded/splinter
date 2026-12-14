// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Attempts running now: found from what their worker recorded, followed
//! live, corrected and attached to through sven.
//!
//! An attempt stage's worker records each attempt's live session before its
//! agent starts ([`LiveAttempt`]), so [`live_attempts`] finds the running
//! ones again after any restart, each with its [`LiveStatus`]: live (the
//! socket serves the recorded session), gone (with the reason), or never
//! live (with the reason). Nothing here reports an attempt as finished or
//! passed: that is its graded trial's to say, once its stage commits it.
//!
//! [`follow`], [`correct`] and [`attach`] reach one live attempt's
//! session through the `sven` executable (`--sven-bin`, else the `sven` on
//! `PATH`): one session, never a second agent. [`snapshot`] reads one
//! session's bounded transcript, and [`wire`] holds what a run's status
//! endpoint serves of a running attempt to a reader on another host.

use std::path::{Path, PathBuf};

mod wire;

use splinter_agent::live::{self, LiveTarget};
use splinter_orchestrator::Config;

pub use splinter_agent::live::{
    Entry, Follower, Gone, LiveError, LiveEvent, Next, SessionState, Transcript, MAX_CORRECTION,
};
pub use splinter_factory::live::{LiveAttempt, LiveIdentity};
pub use wire::{snapshot, AttemptState, AttemptSummary, LiveSnapshot};

/// Where a recorded live attempt stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiveStatus {
    /// Its socket serves the recorded session, in this state (when it said).
    Live(Option<SessionState>),
    /// Its session cannot be reached any more, and why; its attempt has no
    /// result yet, so it is not a success.
    Gone(String),
    /// It never served a live session, and why.
    Unavailable(String),
    /// Harbor finished its trial; its stage grades it.
    Finished,
}

/// A live attempt of one run, with where it stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningAttempt {
    /// The run's directory.
    pub run: PathBuf,
    /// What its worker recorded.
    pub attempt: LiveAttempt,
    /// Where it stands now.
    pub status: LiveStatus,
}

/// The `sven` executable that reaches live sessions: `--sven-bin`, else
/// `sven` on `PATH`.
#[must_use]
pub fn sven_of(config: &Config) -> PathBuf {
    config
        .factory
        .worker_tools
        .sven
        .clone()
        .unwrap_or_else(|| PathBuf::from("sven"))
}

/// What reaches `attempt`'s session through the `sven` executable `sven`.
///
/// # Errors
/// The attempt never served a session (with the reason), or its trial
/// finished.
pub fn target_via(sven: &Path, attempt: &LiveAttempt) -> Result<LiveTarget, LiveError> {
    if attempt.finished {
        return Err(Gone::Ended.into());
    }
    // A worker that found the host cannot follow the session it recorded
    // says why; that is no live view, whatever the socket answers.
    match (&attempt.session_id, &attempt.socket, &attempt.unavailable) {
        (Some(session_id), Some(socket), None) => Ok(LiveTarget {
            sven: sven.to_path_buf(),
            socket: socket.clone(),
            session_id: session_id.clone(),
        }),
        _ => Err(LiveError::Refused(format!(
            "{} has no live session: {}",
            attempt.name(),
            attempt
                .unavailable
                .as_deref()
                .unwrap_or("its worker recorded none")
        ))),
    }
}

/// What reaches `attempt`'s session.
///
/// # Errors
/// The attempt never served one (with the reason), or its trial finished.
pub fn target(config: &Config, attempt: &LiveAttempt) -> Result<LiveTarget, LiveError> {
    target_via(&sven_of(config), attempt)
}

/// Where `attempt` stands now: its socket is asked.
#[must_use]
pub fn status(config: &Config, attempt: &LiveAttempt) -> LiveStatus {
    status_via(&sven_of(config), attempt)
}

/// [`status`] through the `sven` executable `sven`.
#[must_use]
pub fn status_via(sven: &Path, attempt: &LiveAttempt) -> LiveStatus {
    if attempt.finished {
        return LiveStatus::Finished;
    }
    match target_via(sven, attempt) {
        Ok(target) => match live::probe(&target) {
            Ok(state) => LiveStatus::Live(state),
            Err(why) => LiveStatus::Gone(why.to_string()),
        },
        Err(why) => LiveStatus::Unavailable(why.to_string()),
    }
}

/// The unfinished attempts of the runs in `runs` that recorded a live
/// session (served or not), each with where it stands now.
#[must_use]
pub fn live_attempts(config: &Config, runs: &[PathBuf]) -> Vec<RunningAttempt> {
    live_attempts_via(&sven_of(config), runs)
}

/// [`live_attempts`] through the `sven` executable `sven`.
#[must_use]
pub fn live_attempts_via(sven: &Path, runs: &[PathBuf]) -> Vec<RunningAttempt> {
    runs.iter()
        .flat_map(|run| {
            splinter_factory::live::attempts(run)
                .into_iter()
                .filter(|a| !a.finished)
                .map(move |attempt| RunningAttempt {
                    run: run.clone(),
                    status: status_via(sven, &attempt),
                    attempt,
                })
        })
        .collect()
}

/// The unfinished attempt of the run in `run` named `name`
/// (`stage/task#slot.attempt`, as [`LiveAttempt::name`] writes it; the
/// latest attempt of a slot when `.attempt` is left out).
///
/// # Errors
/// No unfinished attempt of the run has that name.
pub fn find(run: &Path, name: &str) -> Result<LiveAttempt, LiveError> {
    let found = splinter_factory::live::attempts(run);
    let names_attempt = name
        .rsplit_once('#')
        .is_some_and(|(_, slot)| slot.contains('.'));
    let matched = found
        .iter()
        .filter(|a| !a.finished)
        .filter(|a| {
            let full = a.name();
            if names_attempt {
                full == name
            } else {
                full.rsplit_once('.').is_some_and(|(slot, _)| slot == name)
            }
        })
        .max_by_key(|a| a.attempt);
    matched.cloned().ok_or_else(|| {
        let names: Vec<String> = found
            .iter()
            .filter(|a| !a.finished)
            .map(LiveAttempt::name)
            .collect();
        LiveError::Refused(format!(
            "no running attempt {name} in {} (running: {})",
            run.display(),
            if names.is_empty() {
                "none".to_owned()
            } else {
                names.join(", ")
            }
        ))
    })
}

/// Follows `attempt`'s session, holding at most `capacity` events not yet
/// taken.
///
/// # Errors
/// It has no live session, or it cannot be reached ([`Gone`]).
pub fn follow(
    config: &Config,
    attempt: &LiveAttempt,
    capacity: usize,
) -> Result<Follower, LiveError> {
    Follower::start(&target(config, attempt)?, capacity)
}

/// Sends `text` to `attempt`'s session as a person's correction: it steers
/// the turn running, and the trajectory records it as an intervention.
///
/// # Errors
/// It has no live session, cannot be reached or its run is over, or the
/// text is not one line of at most [`MAX_CORRECTION`] bytes.
pub fn correct(config: &Config, attempt: &LiveAttempt, text: &str) -> Result<(), LiveError> {
    live::send_correction(&target(config, attempt)?, text)
}

/// Gives this terminal to `attempt`'s session in sven's full-screen
/// interface until the person detaches; how it ended.
///
/// # Errors
/// It has no live session, cannot be reached or its run is over.
pub fn attach(
    config: &Config,
    attempt: &LiveAttempt,
) -> Result<std::process::ExitStatus, LiveError> {
    live::attach(&target(config, attempt)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinter_core::factory::execution::SlotKey;

    /// An attempt whose worker recorded its session and socket and then
    /// found the host cannot connect (the agent runs as another user).
    fn refused_attempt() -> LiveAttempt {
        LiveAttempt {
            slot: SlotKey::new("attempts", "a", 0),
            attempt: 0,
            trial: PathBuf::from("trial"),
            started_at: None,
            identity: LiveIdentity::default(),
            session_id: Some("s-1".to_owned()),
            socket: Some(PathBuf::from("/nonexistent/control.sock")),
            unavailable: Some("the agent's socket refuses the worker's user".to_owned()),
            finished: false,
        }
    }

    #[test]
    fn an_attempt_the_worker_found_unreachable_is_without_a_live_view_never_gone() {
        let attempt = refused_attempt();
        let why = target_via(Path::new("sven"), &attempt)
            .unwrap_err()
            .to_string();
        assert!(why.contains("refuses the worker's user"), "{why}");
        assert!(
            matches!(status_via(Path::new("sven"), &attempt), LiveStatus::Unavailable(why)
                if why.contains("refuses the worker's user"))
        );
    }
}
