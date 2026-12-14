// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to the trial it came from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The Datasets view's movements: paging a dataset's or a snapshot's
//! records, showing a dataset of the run in focus, and going from a
//! snapshot's record to the trial it was made from in its own run.

use std::time::Instant;

use super::commands::{navigate, show_trial_of};
use super::NOTICE_FOR;
use crate::ids::{Pane, RowId, View};
use crate::model::{Model, RecordSplit, RunId};
use crate::nav::Location;
use crate::project;
use crate::state::{State, Subject};

/// Moves the records pane a page on or back.
pub(super) fn page_records(state: &mut State, model: &Model, forward: bool, now: Instant) {
    let Some((key, offset, total)) = project::datasets::paging(state, model) else {
        state.notify("no dataset is selected", false, now + NOTICE_FOR);
        return;
    };
    let size = crate::read::RECORD_PAGE;
    let offset = if forward {
        match total {
            Some(total) if offset + size < total => offset + size,
            _ => {
                state.notify("the last page of records", false, now + NOTICE_FOR);
                return;
            }
        }
    } else {
        offset.saturating_sub(size)
    };
    state.record_offsets.insert(key, offset);
}

/// Shows the datasets of the run in focus with the dataset stage `dataset`
/// selected and its records in focus.
pub(super) fn show_dataset(state: &mut State, dataset: String) {
    let Some(run) = state.location.run.clone() else {
        return;
    };
    state
        .panes
        .entry((Pane::Datasets, Subject::Run(run.clone())))
        .or_default()
        .selected = Some(RowId::Dataset(dataset));
    state.record_split = RecordSplit::Train;
    let to = Location {
        view: View::Datasets,
        run: Some(run),
        stage: None,
        trial: None,
        training: None,
    };
    navigate(state, to);
    state.focus = Pane::Records;
}

/// Shows the trial a snapshot's record was made from, in its own run: a
/// snapshot's records name their trial's pass as `RUN/STAGE`.
pub(super) fn show_snapshot_trial(
    state: &mut State,
    model: &Model,
    pass: &str,
    task: &str,
    slot: Option<&str>,
    now: Instant,
) {
    let known = |run: &RunId| {
        model
            .runs
            .value()
            .is_some_and(|runs| runs.iter().any(|r| &r.id == run))
    };
    match pass.rsplit_once('/') {
        Some((run, stage)) if known(&RunId(run.to_owned())) => show_trial_of(
            state,
            RunId(run.to_owned()),
            stage.to_owned(),
            task,
            slot.and_then(|s| s.rsplit('/').next()),
        ),
        Some((run, _)) => state.notify(
            format!("{run} is not a run of this project"),
            true,
            now + NOTICE_FOR,
        ),
        None => state.notify(
            "the snapshot recorded no run for this record",
            false,
            now + NOTICE_FOR,
        ),
    }
}
