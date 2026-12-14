// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that keep a training
// pipeline's runs, trials and traces one keystroke away, for its clients. If
// your team needs expertise in interfaces for machine-learning operations,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where a trial lies, as the SDK names it: the workbench keys a trial by
//! its run, stage, pass, task, slot and attempt, the SDK by the slot
//! (`pass/task/index`) its run recorded it in. The reader and the control
//! both name a trial so.

use std::path::Path;

use splinter_sdk::trajectories;

use crate::model::TrialKey;

/// The slot (`pass/task/index`) the run in `dir` records `trial` in.
///
/// # Errors
/// The stage cannot be read, or holds no such trial.
pub fn slot_of(dir: &Path, trial: &TrialKey) -> Result<String, String> {
    trajectories::slot_of(
        dir,
        &trial.stage,
        &trial.pass,
        &trial.task,
        trial.slot,
        trial.attempt,
    )
    .map(|slot| slot.to_string())
    .map_err(|e| e.to_string())
}
