// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A page of the project's recorded trajectories, read through the SDK's
//! listing (`splinter trajectories list`) over the runs the project lists,
//! each row named as the project names its run and every string sanitised,
//! with the project's counterfactual batch runs: what a detached batch
//! committed is stored first, so its results are listed as it makes them.

use splinter_sdk::counterfactuals;
use splinter_sdk::trajectories::TrajectoryRow as Listed;

use crate::model::{RunId, TrajectoriesAt, TrajectoryPage, TrajectoryRow, TrialKey};
use crate::project::trajectories::PAGE;
use crate::sanitize::clean_line;

/// The page `at` of the project of `dirs`.
pub(super) fn page(
    dirs: &super::RunDirectories,
    at: &TrajectoriesAt,
) -> Result<TrajectoryPage, String> {
    let services = dirs
        .services
        .as_ref()
        .ok_or_else(|| "no machine configuration is at hand to list the trajectories".to_owned())?;
    let listed = dirs.listed()?;
    let runs: Vec<_> = listed.iter().map(|(_, dir)| dir.clone()).collect();
    let page = services.trajectories(&runs, &at.filter, at.offset, PAGE)?;
    let rows = page
        .items
        .iter()
        .filter_map(|row| {
            let id = listed.iter().find(|(_, dir)| *dir == row.run)?.0.clone();
            Some(row_of(id, row))
        })
        .collect();
    counterfactuals::import_batches(&dirs.root).map_err(|e| clean_line(&e.to_string()))?;
    let batches = counterfactuals::batch_progress(&dirs.root, &dirs.host)
        .iter()
        .map(|b| super::curation::progress_row(&dirs.root, b, b.kind.as_str()))
        .collect();
    Ok(TrajectoryPage {
        rows,
        offset: page.offset,
        total: page.total,
        batches,
    })
}

fn row_of(run: RunId, row: &Listed) -> TrajectoryRow {
    let trial = &row.trial;
    let clean = |items: &[String]| items.iter().map(|s| clean_line(s)).collect();
    TrajectoryRow {
        key: TrialKey {
            run,
            stage: clean_line(&row.stage),
            pass: clean_line(&trial.slot.pass),
            task: clean_line(&trial.task),
            slot: trial.slot.slot,
            attempt: trial.attempt,
        },
        slot: clean_line(&row.slot()),
        family: row.family.as_deref().map(clean_line),
        capabilities: clean(&row.capabilities),
        agent: clean_line(&trial.agent.name),
        model: trial.model.as_deref().map(clean_line),
        status: clean_line(
            &serde_json::to_value(trial.grade.status)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default(),
        ),
        verification: row.verification.to_owned(),
        review: row.review.as_deref().map(clean_line),
        datasets: clean(&row.datasets),
        interventions: row.interventions,
        refinement: row.refinement.name().to_owned(),
        has_trace: trial.trace.is_some(),
    }
}
