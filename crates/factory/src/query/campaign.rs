// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns whose every generation,
// arm and probe can be read back as data, for its clients. If your team needs
// expertise in observing and steering agent training loops, you can procure
// our services by sending an email to info@swedishembedded.com.

//! What the campaign verbs leave behind, read back as typed values:
//!
//! - [`loop_generations`]: a `splinter loop run` directory, one run per
//!   generation (`gN`), each with its release (what it promoted, the
//!   champion it leaves, and what it decided about each candidate on its own
//!   held-out tasks and on retention), its observed evaluations and its own
//!   held-out measurement among them;
//! - [`study_arms`]: a `splinter study run` directory, one run per cell, in
//!   the study's order, each with the axis values that make it and its
//!   evaluations; a cell not run yet is listed without a run;
//! - [`probe_result`]: a `splinter probe` run, compared again with the run
//!   it forked (its control) on the one knob whose value differs between
//!   their recipes, as the probe itself reported it.
//!
//! Each reads only; every number is the observation's, from the seed given.

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::{evaluations, Evaluation, QueryError};
use crate::observe::probe::{compare, ProbeReport};
use crate::observe::{observe, Options, Release};
use crate::run::{ForkOrigin, FORK_FILE};
use crate::study::Study;

/// What a release decided about one candidate on one purpose, as its
/// `release.json` records it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CandidateReading {
    /// The candidate's training stage.
    pub candidate: String,
    /// The purpose of the evaluation read (`target` is the generation's own
    /// held-out measurement, `retention` an earlier generation's).
    pub purpose: Option<String>,
    /// The evaluation's decision (`improved`, `not_improved`, ...).
    pub decision: Option<String>,
    /// The candidate's pass rate minus the baseline's.
    pub difference: Option<f64>,
    /// Whether the release found it eligible for promotion.
    pub eligible: Option<bool>,
}

/// One generation of a loop.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LoopGeneration {
    /// Its number, from its directory's name (`g3` is 3).
    pub number: u32,
    /// Its run directory.
    pub run: PathBuf,
    /// Whether its run finished every stage.
    pub finished: bool,
    /// Its release (the last of its run's recipe), once observed: what it
    /// promoted, the champion it leaves and why.
    pub release: Option<Release>,
    /// What its release decided about each candidate on each purpose, its
    /// own held-out measurement (`target`) included.
    pub readings: Vec<CandidateReading>,
    /// The evaluations of its candidates the observation reads, each with
    /// its purpose and intervals, one inside a workflow stage under its
    /// expanded key (`g2.measured`).
    pub evaluations: Vec<Evaluation>,
    /// Its own held-out measurement as observed: the evaluation its release
    /// reads with the purpose `target`. Absent when none is located (the
    /// run's workflows no longer compile in its repository); its release's
    /// reading in [`Self::readings`] then stands for it.
    pub measurement: Option<Evaluation>,
}

/// The purpose of a generation's own held-out measurement.
const TARGET: &str = "target";

/// The readings of the release committed at `view`, none before it is.
fn readings(view: &Path) -> Vec<CandidateReading> {
    let release: serde_json::Value = std::fs::read(view.join("release.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    release["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| CandidateReading {
            candidate: c["candidate"].as_str().unwrap_or_default().to_owned(),
            purpose: c["purpose"].as_str().map(str::to_owned),
            decision: c["decision"].as_str().map(str::to_owned),
            difference: c["difference"].as_f64(),
            eligible: c["eligible"].as_bool(),
        })
        .collect()
}

fn observed(e: crate::observe::ObserveError) -> QueryError {
    match e {
        crate::observe::ObserveError::Read { path, reason } => QueryError::Read { path, reason },
    }
}

fn finished(run: &Path) -> bool {
    super::runs(&[run.to_path_buf()], "")
        .ok()
        .and_then(|runs| runs.into_iter().next())
        .is_some_and(|r| r.finished)
}

/// The generations of the loop directory `dir` (`splinter loop run --out
/// DIR`): every `gN` run in it, by number, its intervals bootstrapped from
/// `seed`.
///
/// # Errors
/// `dir` cannot be read, or a generation's recipe cannot be.
pub fn loop_generations(dir: &Path, seed: u64) -> Result<Vec<LoopGeneration>, QueryError> {
    let entries = std::fs::read_dir(dir).map_err(|e| QueryError::read(dir, e))?;
    let mut runs: Vec<(u32, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let number = e.file_name().to_str()?.strip_prefix('g')?.parse().ok()?;
            let path = e.path();
            crate::run::is_run(&path).then_some((number, path))
        })
        .collect();
    runs.sort();
    let options = Options {
        seed,
        utilisation: None,
    };
    runs.into_iter()
        .map(|(number, run)| {
            let observation = observe(&run, &options).map_err(observed)?;
            let last = observation.generations.into_iter().last();
            let readings = last
                .as_ref()
                .and_then(|g| crate::view::confined(&run, &g.release.stage).ok())
                .map(|view| readings(&view))
                .unwrap_or_default();
            let evaluations = last
                .as_ref()
                .map(|g| g.evaluations.clone())
                .unwrap_or_default();
            Ok(LoopGeneration {
                number,
                finished: finished(&run),
                readings,
                measurement: evaluations
                    .iter()
                    .find(|e| e.purpose.as_deref() == Some(TARGET))
                    .cloned(),
                evaluations,
                release: last.map(|g| g.release),
                run,
            })
        })
        .collect()
}

/// One arm (cell) of a study.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StudyArm {
    /// The cell's name.
    pub cell: String,
    /// The value of each axis that makes it, `(axis, value)` in the order
    /// written.
    pub values: Vec<(String, String)>,
    /// Its run directory, once run.
    pub run: Option<PathBuf>,
    /// Whether its run finished every stage.
    pub finished: bool,
    /// Its evaluations, as `query evaluations` reads them.
    pub evaluations: Vec<Evaluation>,
}

/// The arms of `study` run into the directory `dir` (`splinter study run
/// --out DIR`), in the study's order, each cell's run being `DIR/CELL`.
///
/// # Errors
/// A cell's run cannot be observed.
pub fn study_arms(dir: &Path, study: &Study, seed: u64) -> Result<Vec<StudyArm>, QueryError> {
    study
        .cell_values()
        .into_iter()
        .map(|(cell, values)| {
            let run = dir.join(&cell);
            if !crate::run::is_run(&run) {
                return Ok(StudyArm {
                    cell,
                    values,
                    run: None,
                    finished: false,
                    evaluations: Vec::new(),
                });
            }
            Ok(StudyArm {
                cell,
                values,
                finished: finished(&run),
                evaluations: evaluations(&run, seed)?,
                run: Some(run),
            })
        })
        .collect()
}

/// The probe run `probe` (`splinter probe RUN --out DIR`) compared again
/// with the run it forked, on the one knob of that run's recipe whose value
/// the probe's recipe changes, every interval bootstrapped from `seed`.
///
/// # Errors
/// The run is not a fork of one run, no knob or more than one differs
/// between their recipes, or either cannot be observed.
pub fn probe_result(probe: &Path, seed: u64) -> Result<ProbeReport, QueryError> {
    super::require(probe)?;
    let refuse = |why: String| QueryError::Refused(format!("{}: {why}", probe.display()));
    let origin: ForkOrigin = std::fs::read(probe.join(FORK_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .ok_or_else(|| refuse("not a fork, so not a probe".into()))?;
    let mut sources: Vec<&PathBuf> = origin.products.iter().map(|p| &p.source).collect();
    sources.sort();
    sources.dedup();
    let [control] = sources[..] else {
        return Err(refuse(format!(
            "a probe forks one run, this forked {}",
            sources.len()
        )));
    };
    let text = |run: &Path| {
        let path = run.join(crate::run::RECIPE_FILE);
        std::fs::read_to_string(&path).map_err(|e| QueryError::read(&path, e))
    };
    let (control_text, probe_text) = (text(control)?, text(probe)?);
    let recipe = crate::graph::parse(&control_text).map_err(|e| refuse(e.0.join("; ")))?;
    let mut turned = recipe.knobs.iter().filter_map(|(name, spec)| {
        let probed = crate::knobs::value_of(&probe_text, spec)?;
        (crate::knobs::value_of(&control_text, spec).as_ref() != Some(&probed))
            .then(|| (name.clone(), spec.clone(), probed))
    });
    let (knob, spec, value) = match (turned.next(), turned.next()) {
        (Some(one), None) => one,
        (None, _) => return Err(refuse("no knob of its control's recipe differs".into())),
        (Some(_), Some(_)) => return Err(refuse("more than one knob differs".into())),
    };
    let options = Options {
        seed,
        utilisation: None,
    };
    let before = observe(control, &options).map_err(observed)?;
    let after = observe(probe, &options).map_err(observed)?;
    compare(&knob, &spec, &value, control, &before, &after, seed)
        .map_err(|e| QueryError::Refused(e.to_string()))
}
