// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement-learning controllers
// that run many rollouts at once without losing one that ended, for its
// clients. If your team needs expertise in concurrent rollout execution, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Rollouts on threads of one scope, their ends on one channel: what an
//! in-process [`RolloutExecutor`](super::seams::RolloutExecutor) starts a
//! rollout on and waits for it through. The executor decides whether a
//! request may start and what running it means; the pool keeps the count of
//! running rollouts and the deadline semantics of `wait`.

use std::sync::mpsc;
use std::thread::Scope;
use std::time::Duration;

use super::seams::{ExecutorError, RolloutEnd, RunClock};

/// The started rollouts of one executor.
pub struct RolloutThreads<'s, 'c> {
    scope: &'s Scope<'s, 'c>,
    clock: &'c dyn RunClock,
    sender: mpsc::Sender<RolloutEnd>,
    ends: mpsc::Receiver<RolloutEnd>,
    running: usize,
}

impl<'s, 'c> RolloutThreads<'s, 'c> {
    /// A pool with nothing running, its threads in `scope` and its deadlines
    /// on `clock`.
    #[must_use]
    pub fn new(scope: &'s Scope<'s, 'c>, clock: &'c dyn RunClock) -> Self {
        let (sender, ends) = mpsc::channel();
        Self {
            scope,
            clock,
            sender,
            ends,
            running: 0,
        }
    }

    /// Runs `rollout` on a thread of the scope; the end it returns is one of
    /// a later [`Self::wait`]'s. A rollout that returns `None` (it was
    /// cancelled and leaves nothing to report) stays counted as running.
    pub fn spawn<F>(&mut self, rollout: F)
    where
        F: FnOnce() -> Option<RolloutEnd> + Send + 's,
    {
        let sender = self.sender.clone();
        self.running += 1;
        self.scope.spawn(move || {
            if let Some(end) = rollout() {
                // The receiver outlives every rollout of the scope.
                let _ = sender.send(end);
            }
        });
    }

    /// Blocks until some started rollout ends or the clock reaches
    /// `until_ms`, and returns every rollout that ended (none at the
    /// deadline); with nothing running, waits for the deadline.
    ///
    /// # Errors
    /// The channel closed, which no running rollout can cause.
    pub fn wait(&mut self, until_ms: u64) -> Result<Vec<RolloutEnd>, ExecutorError> {
        let left = Duration::from_millis(until_ms.saturating_sub(self.clock.now_ms()));
        let mut ended = Vec::new();
        if self.running == 0 {
            std::thread::sleep(left);
            return Ok(ended);
        }
        match self.ends.recv_timeout(left) {
            Ok(end) => ended.push(end),
            Err(mpsc::RecvTimeoutError::Timeout) => return Ok(ended),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(ExecutorError("the rollouts' channel closed".into()))
            }
        }
        ended.extend(self.ends.try_iter());
        self.running -= ended.len();
        Ok(ended)
    }
}
