// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations that keep every decode
// slot of a served model busy, for its clients. If your team needs
// expertise in high-throughput rollouts against served language models,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Rollouts driven through an executor a window at a time: the one loop
//! that every consumer of a fixed list of rollouts shares (the online
//! stage's watchdog evaluations, an evaluation stage run in process).

use super::seams::{RolloutEnd, RolloutExecutor, RolloutRequest, RunClock, SystemRunClock};

/// How long one wait for a rollout lasts before the executor is asked again.
const WAIT_MS: u64 = 1_000;

/// Run `requests` on `executor`, at most `slots` at once, and hand every end
/// to `ended` as it arrives (in whatever order the rollouts finish). The
/// window is closed as soon as `stop` says so, at the next wait.
///
/// A rollout that failed is an end like any other (its `result` says why):
/// the caller decides what a failure is worth. The executor itself failing
/// stops the window: the rollouts still running are the caller's to stop.
///
/// # Errors
/// The window was stopped, or the first failure of the executor itself: a
/// rollout it could not start, or a wait it could not make. Every end delivered before it was handed to
/// `ended`; requests the failing start refused are skipped.
pub(crate) fn drive(
    executor: &mut dyn RolloutExecutor,
    requests: impl IntoIterator<Item = RolloutRequest>,
    slots: usize,
    stop: &dyn Fn() -> bool,
    ended: &mut dyn FnMut(RolloutEnd),
) -> Result<(), String> {
    let slots = slots.max(1);
    let mut queued = requests.into_iter();
    let mut running = 0usize;
    let mut failure: Option<String> = None;
    let mut start =
        |executor: &mut dyn RolloutExecutor, running: &mut usize, failure: &mut Option<String>| {
            while *running < slots {
                let Some(request) = queued.next() else {
                    return;
                };
                match executor.start(request) {
                    Ok(()) => *running += 1,
                    Err(e) => {
                        failure.get_or_insert_with(|| e.to_string());
                    }
                }
            }
        };
    start(executor, &mut running, &mut failure);
    while running > 0 {
        if stop() {
            return Err("stopped".into());
        }
        let ends = match executor.wait(SystemRunClock.now_ms() + WAIT_MS) {
            Ok(ends) => ends,
            Err(e) => return Err(failure.unwrap_or_else(|| e.to_string())),
        };
        for end in ends {
            running = running.saturating_sub(1);
            ended(end);
        }
        start(executor, &mut running, &mut failure);
    }
    failure.map_or(Ok(()), Err)
}
