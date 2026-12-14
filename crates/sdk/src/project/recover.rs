// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers that are restarted
// after any crash without a second copy ever running, for its clients. If
// your team needs expertise in durable machine-learning orchestration, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Recovering a project: the jobs reconciled with what their launchers
//! report, every resumable run's controller restarted once, and every run
//! that needs a person listed with why.

use std::path::PathBuf;

use serde::Serialize;
use splinter_store::jobs::JobRecord;

use super::controller::{start, ControllerCommand};
use super::{status, Project, RunSummary, Verdict};
use crate::jobs::Jobs;
use crate::{Config, Error};

/// A controller [`recover`] restarted, or would restart on a dry run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Restart {
    /// The run directory.
    pub run: PathBuf,
    /// How: `relaunch` (the next attempt of the job that ran its controller,
    /// with that job's own command) or `submit` (a new controller job, for a
    /// run no job ran).
    pub how: &'static str,
    /// Whether a controller was started; `false` on a dry run, or when
    /// another controller started one first.
    pub launched: bool,
    /// The controller job's record after the call; absent on a dry run of a
    /// run no job ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job: Option<JobRecord>,
}

/// What [`recover`] did, or would do.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Recovery {
    /// Whether it acted; `false` for a dry run, which changes nothing.
    pub applied: bool,
    /// The job records the reconciliation changed.
    pub reconciled: Vec<JobRecord>,
    /// The controllers restarted (or that would be).
    pub restarted: Vec<Restart>,
    /// Every run and what it needs, as found before any restart.
    pub runs: Vec<RunSummary>,
}

/// Recovers `project`: with `apply`, the state root's jobs are reconciled
/// with their launchers first, then every `resumable` run's controller is
/// started (the job that ran it launched again as its next attempt with its
/// own command, or, for a run no job ran, a new job of `controller`'s), at
/// most once however often this is called; without `apply`, the same is
/// reported and nothing changes. A run that is `changed`, `cancelled` or
/// needs `attention` is listed with why and never restarted, and an
/// external job whose fate is unknown is never submitted again.
///
/// # Errors
/// The jobs cannot be read or reconciled, or a controller cannot be
/// started.
pub fn recover(
    config: &Config,
    jobs: &Jobs<'_>,
    project: &Project,
    controller: &ControllerCommand,
    apply: bool,
) -> Result<Recovery, Error> {
    let reconciled = if apply { jobs.reconcile()? } else { Vec::new() };
    let runs = status(config, jobs, project)?.runs;
    let mut restarted = Vec::new();
    for run in runs.iter().filter(|run| run.verdict == Verdict::Resumable) {
        let (how, submitted) = match (&run.job, apply) {
            (Some(job), true) => ("relaunch", Some(jobs.relaunch(&job.record.spec)?)),
            (Some(_), false) => ("relaunch", None),
            (None, true) => ("submit", Some(start(jobs, &controller.spec(&run.run))?)),
            (None, false) => ("submit", None),
        };
        restarted.push(Restart {
            run: run.run.clone(),
            how,
            launched: submitted.as_ref().is_some_and(|s| s.launched),
            job: submitted
                .map(|s| s.job)
                .or_else(|| run.job.as_ref().map(|job| job.record.clone())),
        });
    }
    Ok(Recovery {
        applied: apply,
        reconciled,
        restarted,
        runs,
    })
}
