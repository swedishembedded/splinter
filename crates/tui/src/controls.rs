// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces that act on long-running work
// without ever freezing while it answers, for its clients. If your team needs
// expertise in responsive operator tooling, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The requests the reducer makes of the project, performed in order on a
//! thread of their own, each outcome handed back to the event loop.
//!
//! A check of the new-run form is asked for on every keystroke; when
//! several wait, only the last is performed, as each answers an edit the
//! next one replaced. No other request is ever dropped or reordered, but a
//! long one (a validation's attempts) is performed on a thread of its own,
//! its outcome arriving whenever it ends.

use std::sync::Arc;

use crossbeam_channel::{bounded, Receiver, Sender};
use splinter_app::control::{Outcome, ProjectControl, Request};

/// How many requests wait at most; more waits for room.
const QUEUE: usize = 64;

/// The thread that performs requests.
pub struct Controls {
    requests: Sender<Request>,
}

impl Controls {
    /// Requests performed by `control`, and where their outcomes arrive.
    #[must_use]
    pub fn new(control: Arc<dyn ProjectControl>) -> (Self, Receiver<Outcome>) {
        let (requests, waiting) = bounded::<Request>(QUEUE);
        let (outcomes, arrive) = bounded::<Outcome>(QUEUE);
        // A thread that cannot start drops the receiver, and every request
        // is then answered by the event loop as refused.
        let _ = std::thread::Builder::new()
            .name("splinter-tui-control".into())
            .spawn(move || {
                while let Ok(first) = waiting.recv() {
                    let mut batch = vec![first];
                    batch.extend(waiting.try_iter());
                    for request in latest_checks(batch) {
                        if request.is_long() {
                            beside(&control, request, &outcomes);
                        } else if outcomes.send(control.perform(&request)).is_err() {
                            return;
                        }
                    }
                }
            });
        (Self { requests }, arrive)
    }

    /// Asks for `request` to be performed.
    ///
    /// # Errors
    /// The thread is gone; the request is given back.
    pub fn submit(&self, request: Request) -> Result<(), Request> {
        self.requests.send(request).map_err(|e| e.0)
    }
}

/// Performs a long request on a thread of its own, so the requests after
/// it are not kept waiting; one that cannot start is answered as failed.
fn beside(control: &Arc<dyn ProjectControl>, request: Request, outcomes: &Sender<Outcome>) {
    let (control, sent) = (Arc::clone(control), outcomes.clone());
    let what = request.what();
    let started = std::thread::Builder::new()
        .name("splinter-tui-long-control".into())
        .spawn(move || {
            let _ = sent.send(control.perform(&request));
        });
    if let Err(e) = started {
        let _ = outcomes.send(Outcome::Failed {
            what,
            error: format!("no thread to perform it on: {e}"),
        });
    }
}

/// `batch` with every check but the last left out, in order.
fn latest_checks(batch: Vec<Request>) -> Vec<Request> {
    let last = batch
        .iter()
        .rposition(|r| matches!(r, Request::Check { .. }));
    batch
        .into_iter()
        .enumerate()
        .filter(|(i, r)| !matches!(r, Request::Check { .. }) || Some(*i) == last)
        .map(|(_, r)| r)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinter_app::model::RunId;

    fn check(generation: u64) -> Request {
        Request::Check {
            recipe: "recipes/a.yaml".into(),
            bindings: String::new(),
            generation,
        }
    }

    #[test]
    fn only_the_last_waiting_check_is_performed_and_nothing_else_is_dropped() {
        let resume = Request::Resume {
            run: RunId("runs/a".into()),
        };
        assert_eq!(
            latest_checks(vec![
                check(1),
                resume.clone(),
                check(2),
                Request::Retry,
                check(3)
            ]),
            [resume, Request::Retry, check(3)]
        );
        assert_eq!(latest_checks(vec![check(1)]), [check(1)]);
    }
}
