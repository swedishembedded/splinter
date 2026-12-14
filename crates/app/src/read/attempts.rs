// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for watching and correcting an
// autonomous agent while it works, for its clients. If your team needs
// expertise in supervising agent runs then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The attempts running now and the ones followed live, read into the
//! model: each string sanitised, a followed session held to the bounded
//! transcript the SDK folds it into, at most [`FOLLOWED_LIVE`] followed at
//! once (the one looked at least recently is let go first).

use std::collections::BTreeMap;
use std::time::Duration;

use splinter_sdk::attempts::{
    Entry, Follower, LiveStatus, Next, RunningAttempt, SessionState, Transcript,
};
use splinter_sdk::vocabulary::clock::parse_utc;

use crate::model::{AttemptRow, LiveKey, LiveLine, LiveState, LiveView, LiveWho, RunId};
use crate::sanitize::clean_line;
use crate::value::Reading;

/// How many sessions are followed at once.
pub const FOLLOWED_LIVE: usize = 4;
/// The most events taken from a follower per read: a busy session is read
/// over several reads, never holding the reader up.
const EVENTS_PER_READ: usize = 4096;
/// The events a follower holds that no read took yet.
pub(super) const FOLLOWER_CAPACITY: usize = 4096;

/// One followed session: the follower, what it folded so far, and why it
/// stopped once it did.
pub(super) struct Followed {
    follower: Follower,
    transcript: Transcript,
    ended: Option<String>,
}

impl Followed {
    pub(super) fn new(follower: Follower) -> Self {
        Self {
            follower,
            transcript: Transcript::default(),
            ended: None,
        }
    }

    /// Takes in what the session did since the last read, and the view.
    pub(super) fn read(&mut self) -> LiveView {
        for _ in 0..EVENTS_PER_READ {
            if self.ended.is_some() {
                break;
            }
            match self.follower.next(Duration::ZERO) {
                Next::Event(event) => self.transcript.apply(&event),
                Next::Waiting => break,
                Next::Ended(why) => {
                    self.ended = Some(why.map_or_else(
                        || "the session's run is over".to_owned(),
                        |why| clean_line(&why),
                    ));
                }
            }
        }
        view(&self.transcript, self.ended.clone())
    }
}

/// The followed sessions, with when each was last looked at.
pub(super) type Following = BTreeMap<LiveKey, (u64, Followed)>;

/// Lets go of the sessions looked at least recently until `following`
/// holds room for one more.
pub(super) fn make_room(following: &mut Following) {
    while following.len() >= FOLLOWED_LIVE {
        let oldest = following
            .iter()
            .min_by_key(|(_, (look, _))| *look)
            .map(|(key, _)| key.clone());
        match oldest {
            Some(key) => following.remove(&key),
            None => break,
        };
    }
}

fn line(index: usize, entry: &Entry) -> LiveLine {
    let (who, text) = match entry {
        Entry::Message { role, text } => (
            match role.as_str() {
                "assistant" => LiveWho::Assistant,
                "human" => LiveWho::Correction,
                _ => LiveWho::User,
            },
            text.clone(),
        ),
        Entry::Tool {
            name,
            arguments,
            result,
            failed,
            ..
        } => (
            if *failed {
                LiveWho::ToolFailed
            } else {
                LiveWho::Tool
            },
            match result {
                Some(result) => format!("{name} {arguments} -> {result}"),
                None => format!("{name} {arguments} (running)"),
            },
        ),
        Entry::Error(text) => (LiveWho::Error, text.clone()),
    };
    LiveLine {
        index,
        who,
        text: clean_line(&text),
    }
}

/// What `transcript` holds, as the model holds it.
#[must_use]
pub fn view(transcript: &Transcript, ended: Option<String>) -> LiveView {
    LiveView {
        session_id: transcript.session_id.as_deref().map(clean_line),
        state: transcript.state.map(|s| s.as_str().to_owned()),
        lines: transcript
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| line(i, e))
            .collect(),
        earlier: transcript.earlier,
        writing: (!transcript.writing.is_empty()).then(|| clean_line(&transcript.writing)),
        input_tokens: transcript.input_tokens,
        output_tokens: transcript.output_tokens,
        incomplete: transcript.incomplete,
        corrections: transcript.corrections,
        ended,
    }
}

/// `attempt` of the run `run` as a row, `now` seconds since the epoch.
#[must_use]
pub fn row(run: &RunId, attempt: &RunningAttempt, now: f64) -> AttemptRow {
    let a = &attempt.attempt;
    let (state, reason) = match &attempt.status {
        LiveStatus::Live(Some(SessionState::Running)) => (LiveState::Running, None),
        LiveStatus::Live(Some(SessionState::Idle)) => (LiveState::Idle, None),
        LiveStatus::Live(_) => (LiveState::Live, None),
        LiveStatus::Gone(why) => (LiveState::Gone, Some(clean_line(why))),
        LiveStatus::Unavailable(why) => (LiveState::Unavailable, Some(clean_line(why))),
        LiveStatus::Finished => (
            LiveState::Gone,
            Some("its trial finished; its stage grades it".to_owned()),
        ),
    };
    let environment = a.identity.sandbox.as_deref().map(|sandbox| {
        a.identity.image.as_deref().map_or_else(
            || clean_line(sandbox),
            |image| format!("{} {}", clean_line(sandbox), clean_line(image)),
        )
    });
    AttemptRow {
        run: run.clone(),
        name: clean_line(&a.name()),
        stage: clean_line(&a.slot.pass),
        task: clean_line(&a.slot.task),
        state,
        reason,
        agent: a.identity.agent.as_deref().map(clean_line),
        model: a.identity.model.as_deref().map(clean_line),
        environment,
        elapsed: a
            .started_at
            .as_deref()
            .and_then(parse_utc)
            .map_or(Reading::Unmeasured, |start| {
                Reading::Measured((now - start).max(0.0))
            }),
        session_id: a.session_id.as_deref().map(clean_line),
    }
}

/// The attempts running now across the runs `dirs` lists.
pub(super) fn running(dirs: &super::RunDirectories) -> Result<Vec<AttemptRow>, String> {
    let services = dirs.services.as_ref().ok_or_else(|| {
        "no machine configuration is at hand to find the running attempts".to_owned()
    })?;
    let listed = dirs.listed()?;
    let paths: Vec<std::path::PathBuf> = listed.iter().map(|(_, dir)| dir.clone()).collect();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    Ok(services
        .running(&paths)
        .iter()
        .filter_map(|running| {
            let (run, _) = listed.iter().find(|(_, dir)| *dir == running.run)?;
            Some(row(run, running, now))
        })
        .collect())
}

/// The session of the running attempt `key`, followed from its first read.
pub(super) fn follow(dirs: &super::RunDirectories, key: &LiveKey) -> Result<LiveView, String> {
    let services = dirs
        .services
        .as_ref()
        .ok_or_else(|| "no machine configuration is at hand to follow an attempt".to_owned())?;
    let dir = dirs.dir(&key.run)?;
    let look = dirs
        .looks
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut following = dirs
        .following
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !following.contains_key(key) {
        let follower = services.follow(&dir, &key.attempt)?;
        make_room(&mut following);
        following.insert(key.clone(), (look, Followed::new(follower)));
    }
    let (seen, followed) = following
        .get_mut(key)
        .ok_or_else(|| "the session was let go of".to_owned())?;
    *seen = look;
    Ok(followed.read())
}
