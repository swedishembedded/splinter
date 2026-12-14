// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers that run detached and
// are restarted after any crash without a second copy ever running, for its
// clients. If your team needs expertise in durable machine-learning
// orchestration, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A run's controller started as a job: the job runs
//! `PROGRAM FLAGS... resume RUN`, outlives the process that submitted it,
//! and is found again by the run it names.
//!
//! The job's identity is its specification's digest, so detaching the same
//! run with the same flags twice names one job; the run's fenced lease keeps
//! a second controller from advancing it whatever the jobs say.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::job::{JobSpec, JobState};
use splinter_factory::resolve::Resolved;
use splinter_sandbox::job::Launch;
use splinter_store::jobs::JobRecord;

use crate::endpoint::Bind;
use crate::jobs::{JobSubmission, Jobs};
use crate::{Config, Error};

/// The verb a controller job runs, before the run directory.
const RESUME: &str = "resume";

/// How a run's controller is started as a job: the `splinter` executable and
/// the global flags it runs with (every path in them absolute, as the job's
/// working directory is its attempt directory).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControllerCommand {
    /// The executable.
    pub program: PathBuf,
    /// The global flags, each as one argument (`--state=/srv/state`).
    pub flags: Vec<String>,
}

impl ControllerCommand {
    /// The job that runs the controller of the run in `run` (an absolute,
    /// canonical path): `PROGRAM FLAGS... resume RUN`, one worker, no
    /// accelerator, no retry of its own (a dead controller is restarted on
    /// purpose, [`super::recover`]).
    #[must_use]
    pub fn spec(&self, run: &Path) -> JobSpec {
        let mut command = vec![self.program.to_string_lossy().into_owned()];
        command.extend(self.flags.iter().cloned());
        command.push(RESUME.to_owned());
        command.push(run.to_string_lossy().into_owned());
        JobSpec::single(command)
    }
}

/// The global flags that name the state and attempt roots, which
/// [`ControllerCommand::rooted`] sets.
const ROOT_FLAGS: [&str; 2] = ["--state=", "--job-attempt-root="];

impl ControllerCommand {
    /// This command with the state root and the job attempt root of
    /// `config` in place of any it carried, each named absolutely (the
    /// job's working directory is its attempt directory), so the controller
    /// records its jobs where `config` reads them.
    #[must_use]
    pub fn rooted(&self, config: &Config) -> ControllerCommand {
        let mut flags: Vec<String> = self
            .flags
            .iter()
            .filter(|flag| !ROOT_FLAGS.iter().any(|root| flag.starts_with(root)))
            .cloned()
            .collect();
        let state = config.working_dir.join(config.state_root.path());
        let attempts = config
            .working_dir
            .join(config.jobs.attempt_root(&config.state_root));
        flags.push(format!("{}{}", ROOT_FLAGS[0], state.display()));
        flags.push(format!("{}{}", ROOT_FLAGS[1], attempts.display()));
        ControllerCommand {
            program: self.program.clone(),
            flags,
        }
    }
}

/// The run directory a job's specification runs the controller of, when it
/// is a controller job (`... resume RUN` with `RUN` absolute).
#[must_use]
pub fn controlled_run(spec: &JobSpec) -> Option<PathBuf> {
    match spec.command.as_slice() {
        [_, .., verb, run] if verb == RESUME && Path::new(run).is_absolute() => {
            Some(PathBuf::from(run))
        }
        _ => None,
    }
}

/// A run's controller job as a reader sees it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ControllerJob {
    /// The job's current record.
    pub record: JobRecord,
    /// Whether its controller may be running: the record says it may run
    /// and, for a job on this machine, one of its workers is alive.
    pub live: bool,
}

impl ControllerJob {
    /// The job `record`, judged live as [`ControllerJob::live`] says.
    #[must_use]
    pub fn of(record: JobRecord) -> ControllerJob {
        let live = may_run(record.state) && (record.launcher != "local" || workers_alive(&record));
        ControllerJob { record, live }
    }
}

/// Whether a job in `state` may have workers running.
pub(super) fn may_run(state: JobState) -> bool {
    matches!(
        state,
        JobState::Pending | JobState::Admitted | JobState::Running | JobState::Checkpointing
    )
}

/// Whether a worker of the launch `record` names is alive, asked of the
/// operating system (a job's record says what its controller last saw). A
/// job recorded without a launch has none: the submitter crashed before it
/// launched one, and a reconciliation finds it lost.
fn workers_alive(record: &JobRecord) -> bool {
    record
        .launch
        .as_ref()
        .and_then(|dir| Launch::open(Path::new(dir)).ok().flatten())
        .is_some_and(|launch| !launch.ranks_alive().is_empty())
}

/// Every controller job the state root holds, with the run it controls.
///
/// # Errors
/// The job records cannot be read.
pub fn controller_jobs(jobs: &Jobs<'_>) -> Result<Vec<(PathBuf, ControllerJob)>, Error> {
    let mut found = Vec::new();
    for record in jobs.list()? {
        if let Some(run) = jobs.spec(&record.spec)?.as_ref().and_then(controlled_run) {
            found.push((run, ControllerJob::of(record)));
        }
    }
    Ok(found)
}

/// What [`detach`] did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Detached {
    /// The run directory (absolute).
    pub run: PathBuf,
    /// Whether this call started a controller; `false` when one was already
    /// live, which is left to run.
    pub launched: bool,
    /// The controller job's record after the call.
    pub job: JobRecord,
}

/// Starts the controller of `resolved`'s run in `dir` as a detached job and
/// returns once it is launched. The run directory is prepared as a run that
/// is carried out in this process is ([`crate::factory::prepare`]), so a
/// changed recipe, a missing trainer or a live controller is refused here.
/// A controller job of the run that is live already is returned and nothing
/// starts; the job of the same specification whose controller ended is
/// launched again as its next attempt. `endpoint`, when given, is recorded
/// in the run for its controllers to serve ([`crate::endpoint::request`]).
///
/// # Errors
/// The run is refused, or the job cannot be submitted.
pub fn detach(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    resolved: &Resolved,
    dir: &Path,
    endpoint: Option<Bind>,
) -> Result<Detached, Error> {
    if let Some(live) = live_controller(jobs, dir)? {
        return Ok(Detached {
            run: canonical(dir)?,
            launched: false,
            job: live.record,
        });
    }
    crate::factory::prepare(config, resolved, dir)?;
    if let Some(bind) = endpoint {
        crate::endpoint::request(dir, bind)?;
    }
    let run = canonical(dir)?;
    let submitted = start(jobs, &controller.spec(&run))?;
    Ok(Detached {
        run,
        launched: submitted.launched,
        job: submitted.job,
    })
}

/// The job `spec` submitted, or launched again when it was submitted before
/// and its controller ended. A record that still says the job runs while its
/// workers on this machine are gone is reconciled first, so the relaunch
/// starts from what became of it.
pub(super) fn start(jobs: &Jobs<'_>, spec: &JobSpec) -> Result<JobSubmission, Error> {
    let submitted = jobs.submit(spec)?;
    if submitted.launched || ControllerJob::of(submitted.job.clone()).live {
        return Ok(submitted);
    }
    if may_run(submitted.job.state) {
        jobs.reconcile()?;
    }
    jobs.relaunch(&submitted.job.spec)
}

/// The live controller job of the run in `dir`, when one is.
fn live_controller(jobs: &Jobs<'_>, dir: &Path) -> Result<Option<ControllerJob>, Error> {
    let Ok(run) = std::fs::canonicalize(dir) else {
        return Ok(None);
    };
    Ok(controller_jobs(jobs)?
        .into_iter()
        .find(|(of, job)| *of == run && job.live)
        .map(|(_, job)| job))
}

fn canonical(dir: &Path) -> Result<PathBuf, Error> {
    std::fs::canonicalize(dir).map_err(|e| Error::Refused(format!("{}: {e}", dir.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_controller_job_names_the_run_it_resumes_and_nothing_else_does() {
        let controller = ControllerCommand {
            program: PathBuf::from("splinter"),
            flags: vec!["--state=/srv/state".into()],
        };
        let spec = controller.spec(Path::new("/srv/runs/a"));
        assert_eq!(
            spec.command,
            ["splinter", "--state=/srv/state", "resume", "/srv/runs/a"]
        );
        assert_eq!(controlled_run(&spec), Some(PathBuf::from("/srv/runs/a")));
        assert_eq!(
            spec.digest(),
            controller.spec(Path::new("/srv/runs/a")).digest()
        );
        for other in [
            vec!["/bin/true"],
            vec!["splinter", "resume", "runs/a"],
            vec!["splinter", "resume"],
        ] {
            let spec = JobSpec::single(other.iter().map(|s| (*s).to_owned()).collect());
            assert_eq!(controlled_run(&spec), None, "{other:?}");
        }
    }
}
