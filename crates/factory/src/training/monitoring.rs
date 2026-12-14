// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning pipelines whose interrupted
// runs resume and whose finished candidates are served automatically, for
// its clients. If your team needs expertise in model training
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What a supervised run watches of its validation records, and when it
//! may stop early on them.

use super::LoraParams;

/// The fewest validation records a run stops early on. A loss over fewer moves
/// by more between evaluations than the improvement a patience waits for, so
/// the run would stop on noise; below it the validation records are watched
/// and the curve kept, and the run trains its whole budget.
pub const MIN_VALIDATION_FOR_PATIENCE: usize = 20;

/// What a supervised run watches of its validation records, as brain's job
/// is asked for it.
pub(super) struct Monitoring {
    /// Steps between evaluations; 0 with no validation records, which
    /// brain evaluates nothing without.
    pub(super) eval_every: u32,
    /// Evaluations without improvement before the run stops; 0 where there
    /// is nothing to evaluate (brain refuses a patience then) or too little
    /// to stop on ([`MIN_VALIDATION_FOR_PATIENCE`]).
    pub(super) patience: u32,
    /// Why monitoring was asked for and not done in full.
    pub(super) skipped: Option<String>,
}

impl Monitoring {
    pub(super) fn of(params: &LoraParams, validation_records: usize) -> Self {
        if validation_records == 0 {
            return Self {
                eval_every: 0,
                patience: 0,
                skipped: (params.eval_every > 0 || params.patience > 0).then(|| {
                    "no validation records: nothing was evaluated during training and the \
                     last step is exported"
                        .to_owned()
                }),
            };
        }
        if params.patience > 0 && validation_records < MIN_VALIDATION_FOR_PATIENCE {
            return Self {
                eval_every: params.eval_every,
                patience: 0,
                skipped: Some(format!(
                    "early stopping is off: {validation_records} validation records are fewer \
                     than the {MIN_VALIDATION_FOR_PATIENCE} a patience stops on; the run \
                     trains its whole budget and exports its best evaluation"
                )),
            };
        }
        Self {
            eval_every: params.eval_every,
            patience: params.patience,
            skipped: None,
        }
    }
}
