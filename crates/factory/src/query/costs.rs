// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for knowing what improving a
// model cost, candidate by candidate, for its clients. If your team needs
// expertise in attributing training and inference cost to model releases,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What each candidate of a run cost to make and to measure, read from what
//! the run recorded:
//!
//! - **training**: the devices brain accounted for the candidate's training
//!   stage ([`super::compute`]: devices, wall time, device-seconds);
//! - **inference**: the candidate arm's trials of every evaluation of it,
//!   summed (attempts, tokens, provider cost, seconds). A protected
//!   evaluation's trials are the examiner's and are not read; it is named
//!   among the candidate's `protected` evaluations instead.
//!
//! A total is stated only when every trial it sums stated its part: one
//! trial with no recorded cost leaves the cost absent, never a partial sum
//! or `0`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::arms::candidate_trials;
use super::compute::{recorded, Recorded, StageDevices};
use super::QueryError;

/// A sum over trials, absent once one trial did not state its part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Total<T>(Option<T>);

impl<T: std::ops::Add<Output = T> + Copy + Default> Total<T> {
    fn started() -> Self {
        Self(Some(T::default()))
    }

    fn add(&mut self, part: Option<T>) {
        self.0 = self.0.zip(part).map(|(sum, part)| sum + part);
    }

    /// The total, when every part was stated.
    #[must_use]
    pub fn get(&self) -> Option<T> {
        self.0
    }
}

/// What measuring a candidate cost: its arm of every evaluation of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceCost {
    /// The evaluations whose candidate trials are summed, by stage key.
    pub evaluations: Vec<String>,
    /// Protected evaluations of it, whose trials are the examiner's.
    pub protected: Vec<String>,
    /// Trials summed.
    pub trials: u64,
    /// Prompt tokens.
    pub prompt_tokens: Total<u64>,
    /// Completion tokens.
    pub completion_tokens: Total<u64>,
    /// Prompt tokens served from cache.
    pub cached_tokens: Total<u64>,
    /// Cost the provider reported, in US dollars.
    pub cost_usd: Total<f64>,
    /// Wall-clock seconds of the trials.
    pub seconds: Total<f64>,
}

impl InferenceCost {
    fn new() -> Self {
        Self {
            evaluations: Vec::new(),
            protected: Vec::new(),
            trials: 0,
            prompt_tokens: Total::started(),
            completion_tokens: Total::started(),
            cached_tokens: Total::started(),
            cost_usd: Total::started(),
            seconds: Total::started(),
        }
    }
}

/// What one candidate cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateCost {
    /// The candidate: its training stage's key.
    pub candidate: String,
    /// Its training stage's devices, or why none are recorded.
    pub training: Recorded<StageDevices>,
    /// What measuring it cost.
    pub inference: InferenceCost,
}

/// What `costs` reports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunCosts {
    /// The run directory.
    pub run: PathBuf,
    /// Every candidate an evaluation measured, by key.
    pub candidates: Vec<CandidateCost>,
}

/// What each candidate of `run` cost to train and to measure; `host` as
/// [`recorded`] takes it.
///
/// # Errors
/// The run is not a run or its state cannot be read; an evaluation's arm
/// cannot be read.
pub fn costs(run: &Path, host: &str) -> Result<RunCosts, QueryError> {
    let compute = recorded(run, host)?;
    let devices: Vec<StageDevices> = match compute.stages {
        Recorded::Recorded(stages) => stages,
        Recorded::Absent(_) => Vec::new(),
    };
    let mut by_candidate: BTreeMap<String, InferenceCost> = BTreeMap::new();
    for evaluation in committed(run, host)? {
        let Some(read) = candidate_trials(run, &evaluation)? else {
            continue;
        };
        let cost = by_candidate
            .entry(read.candidate.clone())
            .or_insert_with(InferenceCost::new);
        let Some(trials) = read.trials else {
            cost.protected.push(evaluation);
            continue;
        };
        cost.evaluations.push(evaluation);
        for row in trials {
            let row = row?;
            let usage = &row.trial.usage;
            cost.trials += 1;
            cost.prompt_tokens.add(usage.prompt_tokens);
            cost.completion_tokens.add(usage.completion_tokens);
            cost.cached_tokens.add(usage.cached_tokens);
            cost.cost_usd.add(usage.cost_usd);
            cost.seconds.add(row.seconds);
        }
    }
    let candidates = by_candidate
        .into_iter()
        .map(|(candidate, inference)| CandidateCost {
            training: devices
                .iter()
                .find(|d| d.key == candidate)
                .cloned()
                .map_or_else(
                    || {
                        Recorded::Absent(format!(
                            "{candidate} recorded no account of the devices brain held for it"
                        ))
                    },
                    Recorded::Recorded,
                ),
            candidate,
            inference,
        })
        .collect();
    Ok(RunCosts {
        run: run.to_path_buf(),
        candidates,
    })
}

/// The keys of the run's committed stages, in key order.
fn committed(run: &Path, host: &str) -> Result<Vec<String>, QueryError> {
    let (_, snapshot) = crate::run::snapshot_of(run, host, splinter_core::clock::unix_now())
        .map_err(|e| QueryError::read(run, e))?;
    let mut keys: Vec<String> = snapshot
        .map(|s| s.stages)
        .unwrap_or_default()
        .into_iter()
        .filter(|stage| stage.record.state.as_str() == "completed")
        .map(|stage| stage.record.name)
        .collect();
    keys.sort();
    Ok(keys)
}
