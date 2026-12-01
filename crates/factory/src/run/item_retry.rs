// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers that resume after
// any crash without losing or repeating committed work, for its clients. If
// your team needs expertise in durable machine-learning orchestration, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Asking a fan-out's item again when it failed in a way that may pass.

use std::path::Path;
use std::time::Duration;

use crate::execute::Outcome;

/// How a fan-out's item that failed transiently is asked again: up to
/// `attempts` asks in all, the pause before the second `first_pause` and
/// each later one twice the one before. Deterministic: no jitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemRetry {
    /// Asks in all, the first included (at least 1).
    pub attempts: u32,
    /// The pause before the first repeat.
    pub first_pause: Duration,
}

impl Default for ItemRetry {
    /// Five asks, 30 s, 60 s, 120 s and 240 s apart: 7.5 minutes of pauses,
    /// enough for a model server to restart and load its weights.
    fn default() -> Self {
        Self {
            attempts: 5,
            first_pause: Duration::from_secs(30),
        }
    }
}

/// Whether an item's failure may pass when it is asked again: the
/// connection-level failures a model call retries, a timeout, a refused
/// connection or a server error.
fn transient(error: &str) -> bool {
    let text = error.to_lowercase();
    splinter_agent::retry::is_transient_text(&text)
        || [
            "timed out",
            "timeout",
            "no response headers",
            "connection refused",
            "connection aborted",
            "http 500",
            "500 internal server error",
        ]
        .iter()
        .any(|marker| text.contains(marker))
}

/// `execute` until it does not fail transiently, at most `retry.attempts`
/// times; a cancelled run is not asked again. A panic is a failure that
/// asking again does not pass.
pub(super) fn execute_retried(
    retry: ItemRetry,
    cancelled: &(dyn Fn() -> bool + Send + Sync),
    out: &Path,
    execute: impl Fn() -> Result<Outcome, String>,
) -> Result<Outcome, String> {
    let mut pause = retry.first_pause;
    let mut asked = 1;
    loop {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // Each ask begins from an empty output directory.
            let _ = std::fs::remove_dir_all(out);
            std::fs::create_dir_all(out)
                .map_err(|e| e.to_string())
                .and_then(|()| execute())
        }))
        .unwrap_or_else(|panic| {
            Err(format!(
                "the operation panicked: {}",
                panic_message(&*panic)
            ))
        });
        match result {
            Err(why) if transient(&why) && asked < retry.attempts.max(1) => {
                let until = std::time::Instant::now() + pause;
                while std::time::Instant::now() < until {
                    if cancelled() {
                        return Err(why);
                    }
                    std::thread::sleep(PAUSE_SLICE.min(pause));
                }
                pause = pause.saturating_mul(2);
                asked += 1;
            }
            Err(why) if asked > 1 => return Err(format!("{why} (asked {asked} times)")),
            other => return other,
        }
    }
}

/// How often a pause between asks looks whether the run was cancelled.
const PAUSE_SLICE: Duration = Duration::from_millis(500);

/// What a panic said, when it said it with a string.
pub(super) fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "without a message".into())
}
