// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose training runs as a
// job on a shared model service, for its clients. If your team needs
// expertise in choosing the best evaluation of a fine-tune instead of its
// last step, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a fine-tune that watches monitoring records through a training
//! service exports the evaluation with the lowest loss, not the last step,
//! and stops when its patience runs out.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use splinter_core::training::Selection;
use splinter_model::scripted_endpoint::ScriptedEndpoint;
use splinter_model::scripted_jobs::JobScript;
use splinter_model::served_train::fine_tune_served;

#[path = "support/served.rs"]
mod served;
use served::{endpoints, fine_tune_request, records, rig};

/// A run that watches its monitoring records exports the adapter of the
/// evaluation with the lowest loss, not the last step's, and stops once
/// `patience` evaluations in a row did not improve on it.
#[test]
fn a_monitored_fine_tune_exports_the_best_evaluation_and_stops_when_patience_runs_out() {
    let rig = rig();
    let (train, held_out, monitor, attempt) = (
        rig.dir.path().join("train.jsonl"),
        rig.dir.path().join("held.jsonl"),
        rig.dir.path().join("monitor.jsonl"),
        rig.dir.path().join("attempt-1"),
    );
    for file in [&train, &held_out, &monitor] {
        records(file, false);
    }
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        steps: 16,
        // Evaluations at steps 2, 4, 6, 8: the second is the best, and two more do not beat it.
        validation_losses: vec![0.9, 0.5, 0.7, 0.8, 0.1],
        ..JobScript::over(rig.store.clone())
    });
    let brain = endpoints(&service, &rig);
    let mut request = fine_tune_request(&rig, &attempt, &train, &held_out);
    request.monitor = Some(&monitor);
    request.eval_every = 2;
    request.patience = 2;
    request.steps = 16;

    let trained = fine_tune_served(&brain, &request).unwrap();

    let curve = &trained.curve;
    assert_eq!(
        curve
            .points
            .iter()
            .map(|p| (p.step, p.monitor_loss))
            .collect::<Vec<_>>(),
        [(2, 0.9), (4, 0.5), (6, 0.7), (8, 0.8)]
    );
    assert_eq!(
        (
            curve.selected_step,
            curve.selection,
            curve.stopped_early,
            curve.steps_completed
        ),
        (4, Selection::BestMonitorLoss, true, 8)
    );
    let adapter = std::fs::read_to_string(&trained.adapter).unwrap();
    assert!(
        adapter.contains("step 4") && !adapter.contains("step 8"),
        "the adapter exported is the best evaluation's: {adapter}"
    );
}
