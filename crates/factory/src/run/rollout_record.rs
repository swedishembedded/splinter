// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running agent experiments that survive crashes and restarts for its
// clients. If your team needs expertise in resumable evaluation and training pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Recording what a batch of attempts returned: each claimed attempt's report becomes a trial and finishes or
//! returns its slot; an attempt without a report is lost, and whether that spends a retry depends on why
//! ([`Lost`]).

use std::path::Path;

use splinter_core::clock::unix_now;
use splinter_core::factory::attempt::AttemptReport;
use splinter_store::factory::runstate::{AttemptRecord, AttemptState};

use super::rollout::{attempt_number, AttemptEntry, Running, ATTEMPTS_FILE};
use super::{read_lines, replace_lines, stage_error, Factory, RunError};

/// Why an attempt of a batch has no report.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Lost {
    /// The worker ran the batch to its end and reported nothing for it: the
    /// attempt counts against its slot's retries.
    Unreported,
    /// The run was stopped before the batch reported (found by a restarted
    /// controller): the slot is run again and no retry is spent.
    Interrupted,
}

/// Records what the batch `batch` returned for `attempts`: each trial is
/// written to the arm's attempt log first, then the run state records the
/// attempt's outcome. A trial is so never missing behind a slot the run
/// state finished, whatever stops the controller between the two; a resume
/// reconciles the attempts still unfinished and writes their trials again,
/// replacing the earlier lines.
pub(super) fn record(
    factory: &Factory<'_>,
    run: &Running<'_, '_>,
    batch: u64,
    attempts: &[AttemptRecord],
    reports: &[AttemptReport],
    lost: Lost,
) -> Result<(), RunError> {
    let allowed = run.arm.pass.retries as usize;
    // Each attempt with the attempts made at its slot, and its graded trial
    // (finishing the slot, or returning it for a retry); none when lost.
    let mut outcomes: Vec<(&AttemptRecord, usize, Option<AttemptEntry>)> = Vec::new();
    for attempt in attempts {
        let number = attempt_number(factory, attempt)?;
        let used = factory.state.attempts(&attempt.slot)?.len();
        let report = reports
            .iter()
            .find(|r| r.slot == attempt.slot && r.attempt == number);
        let entry = match report {
            None => None,
            Some(report) => {
                let trial = run.trial(report, batch)?;
                let retry = trial.grade.status.is_retryable() && used <= allowed;
                Some(AttemptEntry {
                    batch,
                    finished_slot: !retry,
                    trial,
                })
            }
        };
        outcomes.push((attempt, used, entry));
    }
    let entries = outcomes.iter().filter_map(|(_, _, entry)| entry.clone());
    write_entries(&run.work, entries.collect())?;
    for (attempt, used, entry) in outcomes {
        match entry {
            None => {
                factory.state.record_attempt(
                    &factory.fence,
                    attempt.id,
                    AttemptState::Lost,
                    None,
                    unix_now(),
                )?;
                if lost == Lost::Unreported && used > allowed {
                    return Err(stage_error(
                        &run.arm.key,
                        format!(
                            "slot {} lost {used} attempts without a report",
                            attempt.slot
                        ),
                    ));
                }
            }
            Some(entry) if entry.finished_slot => {
                factory.state.succeed_attempt(
                    &factory.fence,
                    attempt.id,
                    &entry.trial.digest(),
                    unix_now(),
                )?;
            }
            Some(_) => {
                factory.state.record_attempt(
                    &factory.fence,
                    attempt.id,
                    AttemptState::Failed,
                    None,
                    unix_now(),
                )?;
            }
        }
    }
    Ok(())
}

/// Adds `entries` to the arm's attempt log in `work`, replacing the lines of
/// the same slot and attempt an earlier record wrote, as one atomic write.
fn write_entries(work: &Path, entries: Vec<AttemptEntry>) -> Result<(), RunError> {
    if entries.is_empty() {
        return Ok(());
    }
    let path = work.join(ATTEMPTS_FILE);
    let mut all: Vec<AttemptEntry> = if path.exists() {
        read_lines(&path)?
    } else {
        Vec::new()
    };
    let same = |a: &AttemptEntry, b: &AttemptEntry| {
        a.trial.slot == b.trial.slot && a.trial.attempt == b.trial.attempt
    };
    all.retain(|old| !entries.iter().any(|new| same(old, new)));
    all.extend(entries);
    replace_lines(&path, &all)
}
