// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments whose every result
// names the machines, jobs and devices that produced it, for its clients. If
// your team needs expertise in attributable machine-learning runs on shared
// clusters, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where a run ran, as its records say: the jobs of the state root that ran
//! its controller (launcher, nodes and ranks asked for, every attempt with
//! its state and the ranks its launch started), and what the run itself
//! recorded ([`query::compute::recorded`]: its training stages' devices,
//! the brain servers its stages reached, its baseline record).
//!
//! Nothing is sampled: no process is asked whether it lives and no device is
//! queried; a job's state is the one its controller last recorded. A kind
//! with no record says so ([`Recorded::Absent`]).

use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_core::job::{JobState, WorkerPlan};
use splinter_factory::query::compute::{Compute, Recorded};
use splinter_sandbox::job::Launch;
use splinter_store::jobs::JobRecord;

use crate::jobs::Jobs;
use crate::project::controlled_run;
use crate::{query, Error};

/// One attempt of a job, as its controller last recorded it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct JobAttempt {
    /// Its number, from one.
    pub attempt: u32,
    /// Where it stood when last recorded.
    pub state: JobState,
    /// The process exit code, when the launcher saw it.
    pub exit_code: Option<i32>,
    /// What happened, when the controller could say.
    pub detail: Option<String>,
    /// When it was last recorded.
    pub updated_at: String,
    /// The directory its launch wrote, once launched.
    pub launch: Option<String>,
    /// How many ranks its launch started, by the launch's record.
    pub ranks: Option<u32>,
}

/// A job that ran the run's controller.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunJob {
    /// The job's specification, by digest.
    pub spec: Digest,
    /// The launcher that carried it out (`local`, a scheduler's kind).
    pub launcher: String,
    /// Where it stands by its current record.
    pub state: JobState,
    /// The nodes, ranks per node and accelerators per rank it asked for,
    /// when its specification is stored.
    pub workers: Option<WorkerPlan>,
    /// Its attempts, in order.
    pub attempts: Vec<JobAttempt>,
}

/// Where a run ran.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunCompute {
    /// The jobs that ran its controller.
    pub jobs: Recorded<Vec<RunJob>>,
    /// What the run recorded itself.
    #[serde(flatten)]
    pub recorded: Compute,
}

/// Each attempt's last record among `history`, in attempt order.
fn attempts(history: Vec<JobRecord>) -> Vec<JobAttempt> {
    let mut out: Vec<JobAttempt> = Vec::new();
    for record in history {
        let ranks = record
            .launch
            .as_deref()
            .and_then(|dir| Launch::open(Path::new(dir)).ok().flatten())
            .map(|launch| launch.world_size);
        let attempt = JobAttempt {
            attempt: record.attempt,
            state: record.state,
            exit_code: record.exit_code,
            detail: record.detail,
            updated_at: record.updated_at,
            launch: record.launch,
            ranks,
        };
        match out.iter_mut().find(|a| a.attempt == attempt.attempt) {
            Some(known) => *known = attempt,
            None => out.push(attempt),
        }
    }
    out.sort_by_key(|a| a.attempt);
    out
}

/// Where the run `run` ran: the jobs of `jobs` (the state root's) that ran
/// its controller, and what it recorded itself, its state read by a reader
/// on the host `host`.
///
/// # Errors
/// The run cannot be read ([`query::compute::recorded`]), or the job records
/// cannot be.
pub fn of(jobs: &Jobs<'_>, run: &Path, host: &str) -> Result<RunCompute, Error> {
    let recorded =
        query::compute::recorded(run, host).map_err(|e| Error::Refused(e.to_string()))?;
    with_recorded(jobs, run, recorded)
}

/// As [`of`] for a reader on the host `host` that reads a run through its
/// status endpoint when its controller runs on another host and serves one
/// (`/v1/run/compute`, what the run recorded); the jobs are still the ones
/// of `jobs`, the reader's state root. A run whose endpoint does not answer
/// is read from its files.
///
/// # Errors
/// As [`of`].
pub fn of_reader(jobs: &Jobs<'_>, run: &Path, host: &str) -> Result<RunCompute, Error> {
    #[derive(Deserialize)]
    struct Served {
        #[serde(flatten)]
        recorded: Compute,
    }
    let elsewhere = matches!(
        splinter_factory::run::source_for(run, host),
        Ok(splinter_factory::run::ReadFrom::Files)
    );
    let served = elsewhere
        .then(|| crate::endpoint::Client::of_run(run).ok().flatten())
        .flatten()
        .and_then(|client| client.get::<Served>("/v1/run/compute", &[]).ok());
    match served {
        Some(served) => with_recorded(jobs, run, served.recorded),
        None => of(jobs, run, host),
    }
}

/// The jobs of `jobs` that ran the controller of the run in `run`, beside
/// what it `recorded`.
fn with_recorded(jobs: &Jobs<'_>, run: &Path, recorded: Compute) -> Result<RunCompute, Error> {
    let canonical = std::fs::canonicalize(run)
        .map_err(|e| Error::Refused(format!("{}: {e}", run.display())))?;
    let mut found = Vec::new();
    for record in jobs.list()? {
        let spec = jobs.spec(&record.spec)?;
        if spec.as_ref().and_then(controlled_run).as_deref() != Some(canonical.as_path()) {
            continue;
        }
        found.push(RunJob {
            attempts: attempts(jobs.history(&record.spec)?),
            spec: record.spec,
            launcher: record.launcher,
            state: record.state,
            workers: spec.map(|s| s.workers),
        });
    }
    let jobs = if found.is_empty() {
        Recorded::Absent(
            "no job of the state root ran its controller: it was carried out in the process that \
             started it, or under another state root"
                .to_owned(),
        )
    } else {
        Recorded::Recorded(found)
    };
    Ok(RunCompute { jobs, recorded })
}
