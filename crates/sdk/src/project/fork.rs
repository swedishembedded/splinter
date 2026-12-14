// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers that branch a run
// into a changed or reseeded one without computing anything twice, for its
// clients. If your team needs expertise in reproducible machine-learning
// experiments, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A fork carried out as a detached job: the new run reuses every product
//! of its sources that the changed recipe leaves unchanged, then its
//! controller is started as a job ([`super::detach`]). A replicate is the
//! fork whose recipe is the source run's own with every seed drawn again,
//! so the stages a seed reaches are computed anew and nothing else is.

use std::path::Path;

use serde::Serialize;
use splinter_factory::bindings::reseed;
use splinter_factory::resolve::Resolved;
use splinter_factory::run::{self, Forked};

use super::controller::{detach, ControllerCommand, Detached};
use crate::jobs::Jobs;
use crate::{Config, Error};

/// What [`fork`] and [`replicate`] did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ForkedRun {
    /// What the new run reused of its sources.
    pub reused: Forked,
    /// Each seed a replicate drew (`params.seed`, `stages.local.seed`) with
    /// its value; empty for a fork.
    pub drawn: Vec<(String, u64)>,
    /// The new run's controller job.
    pub detached: Detached,
}

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// Forks the runs `sources` into `out` for `resolved` (the changed recipe,
/// bound), then starts its controller as a detached job.
///
/// # Errors
/// A source is not a run, the new run is refused (as [`detach`] refuses),
/// or the job cannot be submitted.
pub fn fork(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    resolved: &Resolved,
    sources: &[&Path],
    out: &Path,
) -> Result<ForkedRun, Error> {
    let reused = run::fork_from(sources, out).map_err(refused)?;
    let detached = detach(config, jobs, controller, resolved, out, None)?;
    Ok(ForkedRun {
        reused,
        drawn: Vec::new(),
        detached,
    })
}

/// The run in `source`'s recipe as bound, every seed drawn again, resolved
/// in the repository it was started in: what a replicate of it runs, with
/// each seed drawn (`params.seed`, `stages.local.seed`) and its value.
///
/// # Errors
/// The source's record cannot be read, its recipe states no seed, or it no
/// longer resolves.
pub fn replicated(config: &Config, source: &Path) -> Result<(Resolved, Vec<(String, u64)>), Error> {
    let started = run::started_with(source).map_err(refused)?;
    let (text, drawn) =
        reseed(&started.recipe, || splinter_model::seed::draw().value()).map_err(refused)?;
    let resolved = crate::factory::resolve_text(config, &started.repository, &text, &started.bound)
        .map_err(refused)?;
    Ok((resolved, drawn))
}

/// Replicates the run in `source` into `out` ([`replicated`]) and starts
/// its controller as a detached job: a new seed is new work, never
/// deduplicated against the source.
///
/// # Errors
/// As [`replicated`], or the fork is refused.
pub fn replicate(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    source: &Path,
    out: &Path,
) -> Result<ForkedRun, Error> {
    let (resolved, drawn) = replicated(config, source)?;
    let forked = fork(config, jobs, controller, &resolved, &[source], out)?;
    Ok(ForkedRun { drawn, ..forked })
}
