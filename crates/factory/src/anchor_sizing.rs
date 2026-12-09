// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training pipelines that rehearse what a
// model already does without drawing any rehearsed example more often than a
// new one, for its clients. If your team needs expertise in continual
// learning without forgetting, you can procure our services by sending an
// email to info@swedishembedded.com.

//! How many anchor tasks a replay draws: records, not tasks.
//!
//! Only the base's formally verified answers become replay records, so a draw
//! of as many tasks as records wanted yields about `pass rate` times as many.
//! The draw is `ceil(target / p)` where `p` is the base's pass rate per
//! attempt on the retention anchors of the kinds the draw makes (the mean over
//! the kinds, which a draw takes turn about), bounded by [`MAX_REPLAY_TASKS`].
//! A base that passes none of them gives no rate to size by, and a draw of
//! the bounded maximum would be the same few answers many times over: `target`
//! tasks are drawn and the report says the replay is likely empty and training
//! unprotected.

use std::collections::BTreeMap;
use std::path::PathBuf;

use splinter_store::decision::reward;

use crate::knowledge_ops::read_index;
use crate::task_ops::read_attempts;

/// The most tasks a replay draw asks for, however few of the base's answers
/// pass: the draw that makes up for a low pass rate is bounded, and a base that
/// passes none of the drawn kinds is asked this many and may leave the replay
/// empty.
pub const MAX_REPLAY_TASKS: usize = 2048;

/// What the base made of the anchors of each kind: attempts decided, passed.
type Tally = BTreeMap<String, (u64, u64)>;

/// The pass rate per attempt of the base on each kind of the answers at
/// `views`; a kind with no decided attempt is absent.
fn tally(views: &[PathBuf]) -> Result<Tally, String> {
    let mut tally = Tally::new();
    for view in views {
        for item in read_index(view)?.items {
            for attempt in read_attempts(&view.join(&item.path))? {
                let Some(reward) = reward(&attempt.notes) else {
                    continue;
                };
                let (decided, passed) = tally
                    .entry(attempt.experience.task.kind.clone())
                    .or_default();
                *decided += 1;
                *passed += u64::from(reward > 0.0);
            }
        }
    }
    Ok(tally)
}

/// The size of a replay draw and how it was reached.
#[derive(Debug, PartialEq)]
pub(crate) struct Sizing {
    /// The tasks to draw.
    pub tasks: usize,
    /// The report of the draw, for the stage's `report.md`.
    pub report: String,
}

/// The draw that expects `target` records of the base's passes over `kinds`,
/// from the answers at `baseline`.
///
/// # Errors
/// An answer cannot be read, or the baseline holds no decided answer of a kind.
pub(crate) fn size(target: usize, kinds: &[&str], baseline: &[PathBuf]) -> Result<Sizing, String> {
    let tally = tally(baseline)?;
    let mut rates = Vec::new();
    for kind in kinds {
        let (decided, passed) = tally.get(*kind).copied().ok_or_else(|| {
            format!(
                "the base answered no anchor task of kind {kind}, so the replay cannot be sized by its pass rate; \
                 the retention anchors hold none (raise anchors)"
            )
        })?;
        rates.push((*kind, passed as f64 / decided as f64, passed, decided));
    }
    let rate = rates.iter().map(|(_, rate, ..)| rate).sum::<f64>() / rates.len() as f64;
    let wanted = if rate > 0.0 {
        // A quotient that is whole in exact arithmetic is not rounded up past it on a last-bit error.
        let exact = target as f64 / rate;
        ((exact - exact.max(1.0) * 1e-9).ceil() as usize).max(1)
    } else {
        target.max(1)
    };
    let tasks = wanted.min(MAX_REPLAY_TASKS);
    let mut report =
        format!("# Replay draw\n\nTarget {target} records, drawn as {tasks} anchor tasks.\n\n");
    for (kind, _, passed, decided) in &rates {
        report.push_str(&format!(
            "- {kind}: the base passed {passed} of {decided} decided attempts on the retention anchors\n"
        ));
    }
    if rate <= 0.0 {
        report.push_str(&format!(
            "\nThe base passed none of them, so no rate sizes the draw: it is the target, {tasks} tasks, and the \
             replay is likely empty, which leaves training unprotected against losing what the base could do.\n"
        ));
    } else if wanted > MAX_REPLAY_TASKS {
        report.push_str(&format!(
            "\nThe draw that expects {target} records is {wanted} tasks, past the bounded maximum ({MAX_REPLAY_TASKS}): \
             the replay may hold fewer records than the share names.\n"
        ));
    }
    Ok(Sizing { tasks, report })
}
