// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements project-wide views over every trajectory an
// agent recorded, with how each was verified, reviewed, refined and used, for
// its clients. If your team needs expertise in curating agent trajectories
// for fine-tuning, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Every recorded trajectory of a project, across its runs: one row per
//! trial of each committed attempt stage, with its task, family and the
//! capabilities it belongs to, the agent and model, how it ended and was
//! verified, the last review decision about it, the datasets that admitted
//! it, the interventions it records, and where its refinement stands
//! ([`super::refinement_status`]). [`list`] filters and pages them; a
//! sealed stage is never listed.
//!
//! A filter is `KEY=VALUE` terms separated by spaces, all of which must
//! hold: `task` (the id or a prefix of it, ending in `/`), `family`,
//! `capability`, `agent`, `model`, `status`, `verification` (`passed`,
//! `failed`, `unverified`), `review` (`approved`, `rejected`, ...,
//! `unreviewed`), `dataset` (a dataset stage that admitted it, or `none`),
//! `intervention` (`yes`, `no`), `refinement` ([`RefinementState`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::factory::product::TrialResult;

use crate::ops::names;
use crate::query::{self, Page, Paged, QueryError, TrialFilter};

/// Where a trajectory's refinement stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RefinementState {
    /// Nothing annotates it: the recorded execution.
    Original,
    /// Annotated, not committed.
    Draft,
    /// Committed as a derived trajectory, not replayed.
    Committed,
    /// Its dispositions changed after the commit.
    Stale,
    /// The derived trajectory was replayed, and no replay verified it.
    Replayed,
    /// A replay verified the derived trajectory.
    Verified,
}

impl RefinementState {
    /// Its name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Draft => "draft",
            Self::Committed => "committed",
            Self::Stale => "stale",
            Self::Replayed => "replayed",
            Self::Verified => "verified",
        }
    }

    fn of(status: Option<&super::RefinementStatus>) -> Self {
        match status {
            None => Self::Original,
            Some(s) if s.committed.is_none() => Self::Draft,
            Some(s) if !s.committed_current => Self::Stale,
            Some(s) if s.verified_replays > 0 => Self::Verified,
            Some(s) if s.replays > 0 => Self::Replayed,
            Some(_) => Self::Committed,
        }
    }
}

/// One recorded trajectory of the project.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrajectoryRow {
    /// Its run.
    pub run: PathBuf,
    /// Its attempt stage.
    pub stage: String,
    /// The trial, as the attempt stage recorded it.
    pub trial: TrialResult,
    /// The task's family, when its collection states one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// The capabilities whose collections hold the task.
    pub capabilities: Vec<String>,
    /// `passed`, `failed` or `unverified`.
    pub verification: &'static str,
    /// The last review decision about it; none when nobody reviewed it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review: Option<String>,
    /// The dataset stages of its run that admitted it.
    pub datasets: Vec<String>,
    /// The person's interventions its live session records; absent when
    /// it had no live session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interventions: Option<u32>,
    /// Where its refinement stands.
    pub refinement: RefinementState,
}

impl TrajectoryRow {
    /// Its slot (`pass/task/index`), as a trial is named.
    #[must_use]
    pub fn slot(&self) -> String {
        self.trial.slot.to_string()
    }

    fn value(&self, key: &str) -> Vec<String> {
        match key {
            "task" => vec![self.trial.task.clone()],
            "family" => self.family.iter().cloned().collect(),
            "capability" => self.capabilities.clone(),
            "agent" => vec![self.trial.agent.name.clone()],
            "model" => self.trial.model.iter().cloned().collect(),
            "status" => serde_json::to_value(self.trial.grade.status)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .into_iter()
                .collect(),
            "verification" => vec![self.verification.to_owned()],
            "review" => vec![self.review.clone().unwrap_or_else(|| "unreviewed".into())],
            "dataset" if self.datasets.is_empty() => vec!["none".into()],
            "dataset" => self.datasets.clone(),
            "intervention" => vec![if self.interventions.unwrap_or(0) > 0 {
                "yes".into()
            } else {
                "no".into()
            }],
            "refinement" => vec![self.refinement.name().to_owned()],
            _ => Vec::new(),
        }
    }
}

/// The keys a filter may name.
pub const FILTER_KEYS: [&str; 11] = [
    "task",
    "family",
    "capability",
    "agent",
    "model",
    "status",
    "verification",
    "review",
    "dataset",
    "intervention",
    "refinement",
];

/// Which trajectories to list: every term must hold.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrajectoryFilter {
    terms: Vec<(String, String)>,
}

impl std::str::FromStr for TrajectoryFilter {
    type Err = QueryError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let mut terms = Vec::new();
        for term in text.split_whitespace() {
            let (key, value) = term
                .split_once('=')
                .ok_or_else(|| QueryError::Refused(format!("{term:?} is not KEY=VALUE")))?;
            if !FILTER_KEYS.contains(&key) {
                return Err(QueryError::Refused(format!(
                    "{key:?} is not a trajectory field; the fields are {}",
                    FILTER_KEYS.join(", ")
                )));
            }
            terms.push((key.to_owned(), value.to_owned()));
        }
        Ok(Self { terms })
    }
}

impl TrajectoryFilter {
    /// Whether `row` meets every term.
    #[must_use]
    pub fn matches(&self, row: &TrajectoryRow) -> bool {
        self.terms.iter().all(|(key, wanted)| {
            row.value(key).iter().any(|value| {
                value == wanted
                    || (key == "task" && wanted.ends_with('/') && value.starts_with(wanted))
            })
        })
    }

    /// Whether it needs the refinement of each trajectory, which costs a
    /// read of its trace.
    fn reads_refinement(&self) -> bool {
        self.terms.iter().any(|(key, _)| key == "refinement")
    }
}

/// Everything about a project a row is joined with, read once per listing.
struct Project {
    capabilities: Vec<(String, BTreeSet<String>)>,
    reviews: Vec<crate::review::Recorded>,
    refinement: BTreeMap<Digest, super::RefinementStatus>,
}

impl Project {
    fn read(project: &Path) -> Result<Self, QueryError> {
        let capabilities = crate::capability::list(project)
            .into_iter()
            .flatten()
            .map(|c| {
                let files = c
                    .file
                    .tasks
                    .iter()
                    .map(String::as_str)
                    .chain(c.file.kinds().into_iter().map(|(_, f)| f));
                let ids = files
                    .filter_map(|f| crate::collection::task_sources(project, f).ok())
                    .flatten()
                    .map(|s| s.id)
                    .collect();
                (c.name, ids)
            })
            .collect();
        let refinement =
            super::refinement_status(project).map_err(|e| QueryError::Refused(e.to_string()))?;
        Ok(Self {
            capabilities,
            reviews: crate::review::read(&project.join(crate::review::PROJECT_REVIEWS)),
            refinement,
        })
    }

    /// The last approval or rejection of the trial `target` of the run
    /// named `run`.
    fn review(&self, run: Option<&str>, target: &str) -> Option<String> {
        self.reviews
            .iter()
            .rfind(|r| {
                r.review.target == target
                    && (r.review.run.is_none() || r.review.run.as_deref() == run)
            })
            .map(|r| r.review.decision.as_str().to_owned())
    }
}

/// The trajectories of `runs` (run directories of the project `project`,
/// read as a reader on `host` reads them) that `filter` keeps, by `page`, in
/// run, stage and slot order.
///
/// # Errors
/// The project's annotation file does not read; a run's stages or trials
/// do not read.
pub fn list(
    project: &Path,
    runs: &[PathBuf],
    host: &str,
    filter: &TrajectoryFilter,
    page: Page,
) -> Result<Paged<TrajectoryRow>, QueryError> {
    let joined = Project::read(project)?;
    let refine = filter.reads_refinement() || !joined.refinement.is_empty();
    let mut kept = Vec::new();
    for run in runs {
        for row in run_rows(run, host, &joined, refine)? {
            if filter.matches(&row) {
                kept.push(row);
            }
        }
    }
    let total = kept.len() as u64;
    let start = usize::try_from(page.offset)
        .unwrap_or(usize::MAX)
        .min(kept.len());
    let end = start
        .saturating_add(usize::try_from(page.limit).unwrap_or(usize::MAX))
        .min(kept.len());
    let next = (end < kept.len()).then_some(end as u64);
    Ok(Paged {
        items: kept.drain(start..end).collect(),
        offset: page.offset,
        limit: page.limit,
        total,
        next,
    })
}

/// Every trajectory of the committed, unsealed attempt stages of `run`.
fn run_rows(
    run: &Path,
    host: &str,
    joined: &Project,
    refine: bool,
) -> Result<Vec<TrajectoryRow>, QueryError> {
    let stages = query::stages(run, host, None)?;
    let completed = |op: &'static str| {
        stages
            .iter()
            .filter(move |s| s.operation == op && s.state == "completed" && !s.sealed)
    };
    let families: BTreeMap<String, String> = completed(names::PIN)
        .filter_map(|s| crate::view::confined(run, &s.key).ok())
        .filter_map(|view| crate::view::tasks_of(&view).ok())
        .flat_map(|pinned| pinned.tasks)
        .filter_map(|t| Some((t.id, t.family?)))
        .collect();
    let admitted = admitted(run, completed(names::PROJECT).map(|s| s.key.as_str()));
    let name = run.file_name().map(|n| n.to_string_lossy().into_owned());
    let mut out = Vec::new();
    for stage in completed(names::ATTEMPTS).chain(completed(names::IMPORT)) {
        let mut offset = 0;
        loop {
            let page = Page::new(offset, query::MAX_PAGE_SIZE)?;
            let read = query::trials(run, &stage.key, page, &TrialFilter::default())?;
            for row in read.items {
                let trial = row.trial;
                let slot = trial.slot.to_string();
                let target = crate::review::trial_target(
                    &stage.key,
                    &trial.task,
                    trial.slot.slot,
                    trial.attempt,
                );
                let refinement = if refine {
                    let status = trial
                        .trace
                        .as_ref()
                        .and_then(|t| {
                            crate::view::confined(run, &stage.key)
                                .ok()
                                .map(|v| v.join(&t.path))
                        })
                        .and_then(|path| std::fs::read(path).ok())
                        .and_then(|bytes| joined.refinement.get(&Digest::of(&bytes)));
                    RefinementState::of(status)
                } else {
                    RefinementState::Original
                };
                out.push(TrajectoryRow {
                    run: run.to_path_buf(),
                    stage: stage.key.clone(),
                    family: families.get(&trial.task).cloned(),
                    capabilities: joined
                        .capabilities
                        .iter()
                        .filter(|(_, ids)| ids.contains(&trial.task))
                        .map(|(name, _)| name.clone())
                        .collect(),
                    verification: match trial.grade.passed {
                        Some(true) => "passed",
                        Some(false) => "failed",
                        None => "unverified",
                    },
                    review: joined.review(name.as_deref(), &target),
                    datasets: admitted
                        .iter()
                        .filter(|(_, rows)| rows.contains(&(stage.key.clone(), slot.clone())))
                        .map(|(dataset, _)| dataset.clone())
                        .collect(),
                    interventions: trial.live.as_ref().and_then(|l| l.interventions),
                    refinement,
                    trial,
                });
            }
            match read.next {
                Some(next) if next > offset => offset = next,
                _ => break,
            }
        }
    }
    Ok(out)
}

/// The trials each dataset stage of `datasets` admitted, by attempt stage
/// and slot.
fn admitted<'a>(
    run: &Path,
    datasets: impl Iterator<Item = &'a str>,
) -> Vec<(String, BTreeSet<(String, String)>)> {
    datasets
        .filter_map(|key| {
            let view = crate::view::confined(run, key).ok()?;
            let product = crate::view::dataset_of(&view).ok()?;
            let text = std::fs::read_to_string(view.join(&product.accepted.path)).ok()?;
            let rows = text
                .lines()
                .filter_map(|l| serde_json::from_str::<crate::run::dataset::Accepted>(l).ok())
                .map(|a| (a.pass, a.slot))
                .collect();
            Some((key.to_owned(), rows))
        })
        .collect()
}
