// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model clients that stop within moments of an
// operator's interrupt instead of waiting for a slow server, for its clients.
// If your team needs expertise in cancellable model-serving clients, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Stopping a model call from outside: an [`Abort`] is set once, and a call
//! guarded by it ([`Abort::guard`]) is dropped at its next await, which closes
//! the request it had open, instead of running to the end of the model's
//! answer.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::Notify;

/// A model call was stopped by an [`Abort`] before it finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the call was aborted")]
pub struct Aborted;

#[derive(Debug, Default)]
struct State {
    set: AtomicBool,
    changed: Notify,
}

/// A request to stop, shared by every clone: setting any of them sets all.
#[derive(Clone, Debug, Default)]
pub struct Abort(Arc<State>);

impl Abort {
    /// An abort that is not set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Asks every call guarded by this abort to stop.
    pub fn trigger(&self) {
        self.0.set.store(true, Ordering::SeqCst);
        self.0.changed.notify_waiters();
    }

    /// Whether it was asked.
    #[must_use]
    pub fn is_set(&self) -> bool {
        self.0.set.load(Ordering::SeqCst)
    }

    /// Resolves once it is asked.
    pub async fn triggered(&self) {
        loop {
            // Registered before the flag is read, so a trigger between the
            // read and the wait is not missed.
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.is_set() {
                return;
            }
            changed.await;
        }
    }

    /// `call`'s output, or [`Aborted`] once the abort is set, the call
    /// dropped where it waits.
    ///
    /// # Errors
    /// The abort was set before `call` finished.
    pub async fn guard<F: Future>(&self, call: F) -> Result<F::Output, Aborted> {
        tokio::select! {
            biased;
            () = self.triggered() => Err(Aborted),
            output = call => Ok(output),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_guarded_call_that_never_finishes_ends_when_the_abort_is_set() {
        let abort = Abort::new();
        let setter = abort.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            setter.trigger();
        });
        let outcome = abort.guard(std::future::pending::<()>()).await;
        assert_eq!(outcome, Err(Aborted));
        assert_eq!(abort.guard(async { 7 }).await, Err(Aborted));
    }

    #[tokio::test]
    async fn a_call_that_finishes_first_gives_its_output() {
        assert_eq!(Abort::new().guard(async { 7 }).await, Ok(7));
    }
}
