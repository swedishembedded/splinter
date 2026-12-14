// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! A running attempt's live session, through sven: followed, corrected and
//! attached to, never run a second time.
//!
//! An attempt that serves its session live (sven's `--control-socket`)
//! records the socket and the session's durable id ([`LiveTarget`]). Every
//! operation here goes through the `sven` executable, so Splinter never
//! copies sven's control protocol:
//!
//! * [`probe`] - whether the socket still serves that session, and if not,
//!   why ([`Gone`]);
//! * [`Follower`] - `sven attach SOCKET --events`, read into a bounded
//!   stream of [`LiveEvent`]s; a follower that falls behind drops events
//!   and says so ([`LiveEvent::Dropped`]), and [`Transcript`] folds the
//!   stream into what a person reads, marked incomplete when it is;
//! * [`send_correction`] - one line sent through `sven attach SOCKET`,
//!   which steers the turn running (or is the next message when none
//!   runs); sven records it in the trajectory as the person's intervention;
//! * [`attach`] - `sven attach SOCKET --tui` on this terminal, the
//!   person's own view of the session until they detach.

mod event;
mod transcript;

pub use event::{parse_line, LiveEvent, SessionState};
pub use transcript::{Entry, Transcript, MAX_ENTRIES, MAX_TEXT};

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::Duration;

/// How long a probe or a correction waits for the session to answer.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(10);
/// The longest line a correction may be.
pub const MAX_CORRECTION: usize = 4096;

/// A running attempt's live session: the `sven` executable that reaches
/// it, its control socket and the session's durable id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveTarget {
    /// The `sven` executable (a name looked up on `PATH`, or a path).
    pub sven: PathBuf,
    /// The session's control socket.
    pub socket: PathBuf,
    /// The id of the session the attempt recorded.
    pub session_id: String,
}

/// Why a live session cannot be reached.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Gone {
    /// The socket is not there: the run ended (it takes its socket with
    /// it) or its sandbox was removed.
    #[error("the session's socket is gone: the run ended or its sandbox was removed")]
    NoSocket,
    /// Nothing answers at the socket: the agent stopped without removing it.
    #[error("nothing answers at the session's socket: the agent stopped ({0})")]
    Dead(String),
    /// The socket refuses this user.
    #[error("the session's socket refuses this user: it serves only the user the agent runs as")]
    Refused,
    /// The socket serves a session other than the one recorded.
    #[error("the socket serves session {served}, not the attempt's session {recorded}")]
    Other {
        /// The session the socket serves.
        served: String,
        /// The session the attempt recorded.
        recorded: String,
    },
    /// The session's run is over: it takes no more input.
    #[error("the session's run is over")]
    Ended,
}

/// Why an operation on a live session failed.
#[derive(Debug, thiserror::Error)]
pub enum LiveError {
    /// The session cannot be reached.
    #[error(transparent)]
    Gone(#[from] Gone),
    /// The correction cannot be sent as it is.
    #[error("{0}")]
    Refused(String),
    /// `sven` could not be started or failed.
    #[error("sven attach: {0}")]
    Sven(String),
}

/// The session the socket names first, and its state.
fn hello(target: &LiveTarget) -> Result<(String, Option<SessionState>), Gone> {
    let stream = match UnixStream::connect(&target.socket) {
        Ok(stream) => stream,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(Gone::NoSocket),
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Err(Gone::Refused),
        Err(e) => return Err(Gone::Dead(e.to_string())),
    };
    let _ = stream.set_read_timeout(Some(ANSWER_TIMEOUT));
    let mut line = String::new();
    // A same-user check that fails closes the connection without a word.
    let read = BufReader::new(stream.take(1 << 20)).read_line(&mut line);
    match (read, parse_line(&line)) {
        (Ok(_), Some(LiveEvent::Session { id, state })) => Ok((id, state)),
        (Ok(0), _) => Err(Gone::Refused),
        (Ok(_), _) => Err(Gone::Dead("what answers is not a session's socket".into())),
        (Err(e), _) => Err(Gone::Dead(e.to_string())),
    }
}

/// The state of the session at `target`, when the socket serves it; why
/// it cannot be reached otherwise.
///
/// # Errors
/// [`Gone`]: the socket is missing, dead, refuses this user, or serves
/// another session.
pub fn probe(target: &LiveTarget) -> Result<Option<SessionState>, Gone> {
    let (served, state) = hello(target)?;
    if served != target.session_id {
        return Err(Gone::Other {
            served,
            recorded: target.session_id.clone(),
        });
    }
    Ok(state)
}

/// A bounded stream of a live session's events: `sven attach --events`
/// read on a thread of its own. Dropping it stops the follower; the
/// session goes on.
pub struct Follower {
    child: Child,
    events: Receiver<LiveEvent>,
    stderr: Arc<std::sync::Mutex<String>>,
}

/// What [`Follower::next`] found.
#[derive(Debug, PartialEq)]
pub enum Next {
    /// An event.
    Event(LiveEvent),
    /// None in the time given; the follower goes on.
    Waiting,
    /// The follower ended: the session's run is over, or it could not be
    /// followed any more (`Some`: why, as sven said it).
    Ended(Option<String>),
}

fn forward(lines: impl std::io::BufRead, tx: &SyncSender<LiveEvent>) {
    let mut dropped = 0u64;
    for line in lines.lines().map_while(Result::ok) {
        let Some(event) = parse_line(&line) else {
            continue;
        };
        if dropped > 0 {
            match tx.try_send(LiveEvent::Dropped(dropped)) {
                Ok(()) => dropped = 0,
                Err(TrySendError::Full(_)) => {
                    dropped += 1;
                    continue;
                }
                Err(TrySendError::Disconnected(_)) => return,
            }
        }
        match tx.try_send(event) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => dropped += 1,
            Err(TrySendError::Disconnected(_)) => return,
        }
    }
    if dropped > 0 {
        let _ = tx.send(LiveEvent::Dropped(dropped));
    }
}

impl Follower {
    /// Follows the session at `target`, holding at most `capacity` events
    /// the reader has not taken; the session is probed first.
    ///
    /// # Errors
    /// The session cannot be reached ([`Gone`]), or `sven` cannot be
    /// started.
    pub fn start(target: &LiveTarget, capacity: usize) -> Result<Self, LiveError> {
        probe(target)?;
        let mut child = Command::new(&target.sven)
            .arg("attach")
            .arg(&target.socket)
            .arg("--events")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| LiveError::Sven(format!("{}: {e}", target.sven.display())))?;
        let (tx, events) = mpsc::sync_channel(capacity.max(1));
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| LiveError::Sven("its output was not piped".into()))?;
        std::thread::Builder::new()
            .name("splinter-live-follower".into())
            .spawn(move || forward(BufReader::new(stdout), &tx))
            .map_err(|e| LiveError::Sven(e.to_string()))?;
        let stderr = Arc::new(std::sync::Mutex::new(String::new()));
        let mut err = child
            .stderr
            .take()
            .ok_or_else(|| LiveError::Sven("its errors were not piped".into()))?;
        let kept = Arc::clone(&stderr);
        std::thread::Builder::new()
            .name("splinter-live-stderr".into())
            .spawn(move || {
                let mut text = String::new();
                let _ = (&mut err).take(64 * 1024).read_to_string(&mut text);
                *kept
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = text;
            })
            .map_err(|e| LiveError::Sven(e.to_string()))?;
        Ok(Self {
            child,
            events,
            stderr,
        })
    }

    /// The next event, waiting at most `wait`.
    pub fn next(&mut self, wait: Duration) -> Next {
        match self.events.recv_timeout(wait) {
            Ok(event) => Next::Event(event),
            Err(RecvTimeoutError::Timeout) => Next::Waiting,
            Err(RecvTimeoutError::Disconnected) => {
                let status = self.child.wait().ok();
                let said = self
                    .stderr
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .trim()
                    .to_owned();
                match status {
                    Some(status) if status.success() => Next::Ended(None),
                    _ => Next::Ended(Some(if said.is_empty() {
                        "the follower stopped".into()
                    } else {
                        said
                    })),
                }
            }
        }
    }

    /// Every event already waiting, without blocking.
    pub fn drain(&mut self) -> Vec<LiveEvent> {
        self.events.try_iter().collect()
    }
}

impl Drop for Follower {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Sends `text` to the session at `target` as the person's message: it
/// steers the turn running, or is the next message when none runs. Sven
/// records it in the trajectory as the person's intervention.
///
/// # Errors
/// The text is empty, longer than [`MAX_CORRECTION`] or more than one line;
/// the session cannot be reached or its run is over; `sven attach` failed.
pub fn send_correction(target: &LiveTarget, text: &str) -> Result<(), LiveError> {
    let text = text.trim();
    if text.is_empty() {
        return Err(LiveError::Refused("a correction says something".into()));
    }
    if text.contains(['\n', '\r']) {
        return Err(LiveError::Refused("a correction is one line".into()));
    }
    if text.len() > MAX_CORRECTION {
        return Err(LiveError::Refused(format!(
            "a correction is at most {MAX_CORRECTION} bytes"
        )));
    }
    if probe(target)?.is_some_and(SessionState::ended) {
        return Err(Gone::Ended.into());
    }
    let mut child = Command::new(&target.sven)
        .arg("attach")
        .arg(&target.socket)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| LiveError::Sven(format!("{}: {e}", target.sven.display())))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| LiveError::Sven("its input was not piped".into()))?;
    let written = writeln!(stdin, "{text}");
    // The end of its input detaches: the line is sent, the session goes on.
    drop(stdin);
    let output = child
        .wait_with_output()
        .map_err(|e| LiveError::Sven(e.to_string()))?;
    written.map_err(|e| LiveError::Sven(e.to_string()))?;
    if !output.status.success() {
        return Err(LiveError::Sven(
            String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        ));
    }
    Ok(())
}

/// Gives this process's terminal to the session at `target` in sven's
/// full-screen interface until the person detaches (`sven attach SOCKET
/// --tui`), and returns how it ended; the session goes on. The same
/// session: never a second agent.
///
/// # Errors
/// The session cannot be reached or its run is over; `sven` could not be
/// started.
pub fn attach(target: &LiveTarget) -> Result<std::process::ExitStatus, LiveError> {
    if probe(target)?.is_some_and(SessionState::ended) {
        return Err(Gone::Ended.into());
    }
    Command::new(&target.sven)
        .arg("attach")
        .arg(&target.socket)
        .arg("--tui")
        .status()
        .map_err(|e| LiveError::Sven(format!("{}: {e}", target.sven.display())))
}

/// Whether the `sven` executable at `sven` can reach a live session (it
/// has `sven attach`).
#[must_use]
pub fn supported(sven: &std::path::Path) -> bool {
    Command::new(sven)
        .args(["attach", "--help"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}
