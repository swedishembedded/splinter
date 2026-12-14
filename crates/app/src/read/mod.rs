// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements read models over durable experiment
// records that never trust what they read, for its clients. If your team
// needs expertise in auditable machine-learning tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The readers: what fills the model, behind [`ProjectSource`].
//!
//! [`RunDirectories`] reads run directories through the SDK (a run's status,
//! its manifest and fork record, an attempt stage's trials, a trial's
//! trajectory, the event trail). Every path it opens is resolved inside a
//! run the project lists, every string it returns is sanitised, and every
//! file it reads whole is bounded. A paged query interface replaces it by
//! implementing the same trait.

mod arms;
mod datasets;
mod events;
mod project;
mod remote;
mod reviews;
mod stages;
mod training;
mod trajectory;

use arms::arm_of;
use reviews::ProjectReviews;
use stages::{named, recipe_name, stage_list};

pub use datasets::{MAX_EXCLUDED, MAX_SEARCHED, RECORD_PAGE};
pub use project::{
    job_row, stored_release, verdict, ProjectServices, SdkServices, RELEASE_LINEAGE_DEPTH,
    STORED_NAMES_NO_RUN,
};
pub use remote::EndpointRun;
pub use training::{LOSS, MAX_SERIES};

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use splinter_sdk::endpoint::Client;
use splinter_sdk::factory::run;
use splinter_sdk::factory::view;
use splinter_sdk::project::{discover, Project};
use splinter_sdk::query;
use splinter_sdk::store::factory::runstate::EVENTS_FILE;
use splinter_sdk::vocabulary::clock::parse_utc;
use splinter_sdk::vocabulary::factory::product::TrialResult;

use crate::model::{
    DatasetSummary, EventRow, JobRow, Observation, Overview, ReadSource, RecordPage, RecordsAt,
    RunId, RunProgress, RunStatus, RunSummary, RunningStage, Stage, StageCounts, StageProgress,
    StageState, Step, TrainingCurves, TrialKey, TrialRecords, TrialRow,
};
use crate::sanitize::clean_line;
use crate::value::Reading;

/// The largest trajectory read.
pub const MAX_TRAJECTORY_BYTES: u64 = 64 * 1024 * 1024;
/// How many training stages are followed at once; the one looked at least
/// recently is let go first.
const FOLLOWED: usize = 8;

/// Part of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct ConversationPage {
    /// The steps asked for (fewer at the end).
    pub steps: Vec<Step>,
    /// How many steps the trajectory holds.
    pub total: usize,
}

/// Where the workbench's data comes from.
pub trait ProjectSource: Send + Sync {
    /// The project's runs.
    ///
    /// # Errors
    /// The project cannot be listed.
    fn runs(&self) -> Result<Vec<RunSummary>, String>;
    /// One run's stages, in plan order.
    ///
    /// # Errors
    /// The run is not the project's, or its records cannot be read.
    fn stages(&self, run: &RunId) -> Result<Vec<Stage>, String>;
    /// One attempt stage's trials.
    ///
    /// # Errors
    /// The run or stage is not there, or its trials cannot be read.
    fn trials(&self, run: &RunId, stage: &str) -> Result<Vec<TrialRow>, String>;
    /// Steps `from..from + limit` of a trial's conversation.
    ///
    /// # Errors
    /// The trial or its trajectory cannot be read.
    fn conversation(
        &self,
        key: &TrialKey,
        from: usize,
        limit: usize,
    ) -> Result<ConversationPage, String>;
    /// The last `limit` events of a run's trail.
    ///
    /// # Errors
    /// The run is not the project's, or its trail cannot be read.
    fn events(&self, run: &RunId, limit: usize) -> Result<Vec<EventRow>, String>;
    /// One training stage's curves, as far as its progress has been written.
    ///
    /// # Errors
    /// The run is not the project's, or the stage's progress cannot be read.
    fn training(&self, run: &RunId, stage: &str) -> Result<TrainingCurves, String>;
    /// The project: each run, what it needs and how far its running stages
    /// got, and every run's findings.
    ///
    /// # Errors
    /// The project cannot be listed.
    fn overview(&self) -> Result<Overview, String>;
    /// One run's observation by the factory: its evaluations, candidates,
    /// releases and findings.
    ///
    /// # Errors
    /// The run is not the project's, or its records cannot be observed.
    fn observation(&self, run: &RunId) -> Result<Observation, String>;
    /// The state root's jobs.
    ///
    /// # Errors
    /// The job records cannot be read, or this project has no state root.
    fn jobs(&self) -> Result<Vec<JobRow>, String>;
    /// One run's committed datasets: what each admitted and excluded, and
    /// why.
    ///
    /// # Errors
    /// The run is not the project's, or its records cannot be read.
    fn datasets(&self, run: &RunId) -> Result<Vec<DatasetSummary>, String>;
    /// A page of a dataset's records, each with its provenance.
    ///
    /// # Errors
    /// The run is not the project's, or the dataset cannot be read.
    fn records(&self, at: &RecordsAt) -> Result<RecordPage, String>;
    /// The records a trial became, in every dataset of its run.
    ///
    /// # Errors
    /// The run is not the project's, or its records cannot be read.
    fn trial_records(&self, trial: &TrialKey) -> Result<TrialRecords, String>;
}

/// The run directories of a project.
pub struct RunDirectories {
    root: PathBuf,
    /// The one run shown, when the project is one run.
    only: Option<PathBuf>,
    /// The trajectory read last, parsed: a conversation is asked for part by
    /// part.
    parsed: Mutex<Option<(TrialKey, Arc<Vec<Step>>)>>,
    /// The training stages followed, with when each was last looked at.
    followed: Mutex<BTreeMap<(RunId, String), (u64, training::Follower)>>,
    /// Looks at training stages so far: orders them by recency.
    looks: std::sync::atomic::AtomicU64,
    /// The project's status and jobs, when the machine's configuration is
    /// at hand.
    services: Option<Arc<dyn ProjectServices>>,
    /// The seed of the observations' bootstrap intervals.
    seed: u64,
    /// Each run's last observation, with the state of its event trail it
    /// was made at: a run whose trail did not change is not observed again.
    observed: Mutex<BTreeMap<RunId, (EventMark, Observation)>>,
    /// This host's name, as its controllers give it: a run whose controller
    /// runs on another host and serves a status endpoint is read through
    /// it; empty, no run's database is ever read.
    host: String,
    /// The runs read through their endpoints, by identity, with the reader
    /// each was made with: a restarted controller serves with a new token
    /// (and maybe at the same address), so it is read anew.
    remote: Mutex<BTreeMap<RunId, (Client, Arc<EndpointRun>)>>,
}

/// The length and modification time of a run's event trail.
type EventMark = Option<(u64, std::time::SystemTime)>;

impl RunDirectories {
    /// The runs of the project in `root`: those under the run roots its
    /// project file names, or under `root` itself when it has none.
    #[must_use]
    pub fn discover(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            only: None,
            parsed: Mutex::new(None),
            followed: Mutex::new(BTreeMap::new()),
            looks: std::sync::atomic::AtomicU64::new(0),
            services: None,
            seed: splinter_sdk::model::seed::draw().value(),
            observed: Mutex::new(BTreeMap::new()),
            host: String::new(),
            remote: Mutex::new(BTreeMap::new()),
        }
    }

    /// These runs read from the host `host`: a run whose controller runs on
    /// it is read from its database, one whose controller runs elsewhere
    /// through its status endpoint when it serves one, from its files
    /// otherwise.
    #[must_use]
    pub fn on_host(mut self, host: &str) -> Self {
        host.clone_into(&mut self.host);
        self
    }

    /// The endpoint the run `id` in `dir` is read through: its controller
    /// runs on another host and it records an endpoint that serves it.
    fn endpoint(&self, id: &RunId, dir: &Path) -> Option<Arc<EndpointRun>> {
        if !matches!(run::source_for(dir, &self.host), Ok(run::ReadFrom::Files)) {
            return None;
        }
        let client = Client::of_run(dir).ok()??;
        let mut held = self
            .remote
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match held.get(id) {
            Some((known, run)) if *known == client => Some(Arc::clone(run)),
            _ => {
                let fresh = Arc::new(EndpointRun::new(id.clone(), client.clone()));
                held.insert(id.clone(), (client, Arc::clone(&fresh)));
                Some(fresh)
            }
        }
    }

    /// The endpoint the project's run `run` is read through, when it is.
    fn endpoint_of(&self, run: &RunId) -> Option<Arc<EndpointRun>> {
        let dir = self.dir(run).ok()?;
        self.endpoint(run, &dir)
    }

    /// The one run in `run`.
    ///
    /// # Errors
    /// `run` is not a run directory.
    pub fn single(run: &Path) -> Result<Self, String> {
        run::require_run(run).map_err(|e| e.to_string())?;
        Ok(Self {
            root: run.to_path_buf(),
            only: Some(run.to_path_buf()),
            parsed: Mutex::new(None),
            followed: Mutex::new(BTreeMap::new()),
            looks: std::sync::atomic::AtomicU64::new(0),
            services: None,
            seed: splinter_sdk::model::seed::draw().value(),
            observed: Mutex::new(BTreeMap::new()),
            host: String::new(),
            remote: Mutex::new(BTreeMap::new()),
        })
    }

    /// These readers, answering the project's status and jobs with
    /// `services`.
    #[must_use]
    pub fn with_services(mut self, services: Arc<dyn ProjectServices>) -> Self {
        self.services = Some(services);
        self
    }

    /// These readers, drawing the observations' bootstrap intervals with
    /// `seed` instead of the one drawn when they were made.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The seed the observations' intervals are drawn with.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Every run, by identity (its directory as the project names it),
    /// sorted.
    ///
    /// # Errors
    /// The project file cannot be read.
    fn listed(&self) -> Result<Vec<(RunId, PathBuf)>, String> {
        if let Some(only) = &self.only {
            return Ok(vec![(RunId(only.display().to_string()), only.clone())]);
        }
        let project = Project::load(&self.root).map_err(|e| clean_line(&e.to_string()))?;
        let mut found: Vec<(RunId, PathBuf)> = discover(&project)
            .into_iter()
            .map(|dir| {
                let name = named(&dir, &self.root);
                let id = if name.is_empty() {
                    ".".to_owned()
                } else {
                    name
                };
                (RunId(id), dir)
            })
            .collect();
        found.sort();
        Ok(found)
    }

    /// The directory of `run`, which must be one the project lists.
    fn dir(&self, run: &RunId) -> Result<PathBuf, String> {
        self.listed()?
            .into_iter()
            .find_map(|(id, dir)| (&id == run).then_some(dir))
            .ok_or_else(|| format!("{} is not a run of this project", clean_line(&run.0)))
    }

    /// The view of `stage` in `run`, which must be a plain relative path
    /// and not sealed: a protected evaluation's items are never read.
    fn stage_dir(&self, run: &RunId, stage: &str) -> Result<PathBuf, String> {
        let dir = self.dir(run)?;
        let relative =
            confined(stage).ok_or_else(|| format!("{}: not a stage key", clean_line(stage)))?;
        if query::is_sealed(&dir, stage) {
            return Err(format!("{}: {}", clean_line(stage), crate::model::SEALED));
        }
        Ok(dir.join(relative))
    }

    fn summary(&self, id: RunId, dir: &Path) -> RunSummary {
        let recipe = recipe_name(dir).map_or(Reading::Unmeasured, Reading::Measured);
        match stage_list(dir, &self.root, &self.host) {
            Ok((stages, manifest, source)) => {
                let mut counts = StageCounts {
                    total: stages.len(),
                    ..StageCounts::default()
                };
                for s in &stages {
                    match s.state {
                        StageState::Completed => counts.completed += 1,
                        StageState::Running => counts.running += 1,
                        StageState::Failed => counts.failed += 1,
                        StageState::Waiting | StageState::Other(_) => counts.waiting += 1,
                    }
                }
                let progress = if counts.failed > 0 {
                    RunProgress::Failed
                } else if manifest.as_ref().is_some_and(|m| !m.halted.is_empty()) {
                    RunProgress::Halted
                } else if manifest.is_some() && counts.completed == counts.total {
                    RunProgress::Finished
                } else {
                    RunProgress::Unfinished
                };
                RunSummary {
                    id,
                    recipe,
                    progress,
                    stages: counts,
                    source: Reading::Measured(match source {
                        run::ReadFrom::Database => ReadSource::Database,
                        run::ReadFrom::Files => ReadSource::Files,
                    }),
                }
            }
            Err(e) => RunSummary {
                id,
                recipe,
                progress: RunProgress::Unknown(e.clone()),
                stages: StageCounts::default(),
                source: Reading::Unknown(e),
            },
        }
    }

    fn trial_of(&self, key: &TrialKey) -> Result<(PathBuf, TrialResult), String> {
        let view = self.stage_dir(&key.run, &key.stage)?;
        let trials = view::trials_of(&view).map_err(|e| e.to_string())?;
        let trial = trials
            .into_iter()
            .find(|t| t.task == key.task && t.slot.slot == key.slot && t.attempt == key.attempt)
            .ok_or_else(|| {
                format!(
                    "no trial {} in {}",
                    clean_line(&key.label()),
                    clean_line(&key.stage)
                )
            })?;
        Ok((view, trial))
    }

    fn steps(&self, key: &TrialKey) -> Result<Arc<Vec<Step>>, String> {
        if let Ok(guard) = self.parsed.lock() {
            if let Some((held, steps)) = guard.as_ref() {
                if held == key {
                    return Ok(Arc::clone(steps));
                }
            }
        }
        let (view, trial) = self.trial_of(key)?;
        let trace = trial
            .trace
            .ok_or_else(|| "the trial recorded no trajectory".to_owned())?;
        let path = inside(&view, &self.dir(&key.run)?, &trace.path)?;
        let size = std::fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if size > MAX_TRAJECTORY_BYTES {
            return Err(format!(
                "the trajectory is {size} bytes, more than the {MAX_TRAJECTORY_BYTES} read"
            ));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("the trajectory is not JSON: {e}"))?;
        let steps = Arc::new(trajectory::steps(&value)?);
        if let Ok(mut guard) = self.parsed.lock() {
            *guard = Some((key.clone(), Arc::clone(&steps)));
        }
        Ok(steps)
    }
}

impl ProjectSource for RunDirectories {
    fn runs(&self) -> Result<Vec<RunSummary>, String> {
        Ok(self
            .listed()?
            .into_iter()
            .map(|(id, dir)| {
                match self.endpoint(&id, &dir).map(|remote| remote.summary()) {
                    Some(Ok(summary)) => summary,
                    // Nothing answers there: the run's files are read.
                    Some(Err(_)) | None => self.summary(id, &dir),
                }
            })
            .collect())
    }

    fn stages(&self, run: &RunId) -> Result<Vec<Stage>, String> {
        if let Some(Ok(stages)) = self.endpoint_of(run).map(|r| r.stages(run)) {
            return Ok(stages);
        }
        stage_list(&self.dir(run)?, &self.root, &self.host).map(|(stages, ..)| stages)
    }

    fn trials(&self, run: &RunId, stage: &str) -> Result<Vec<TrialRow>, String> {
        let mut trials = match self.endpoint_of(run).map(|r| r.trials(run, stage)) {
            Some(Ok(trials)) => trials,
            _ => match arm_of(stage) {
                Some((evaluation, side)) => {
                    arms::trials(&self.dir(run)?, run, stage, evaluation, side)?
                }
                None => {
                    let view = self.stage_dir(run, stage)?;
                    view::trials_of(&view)
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .map(|t| trial_row(run, stage, t))
                        .collect()
                }
            },
        };
        ProjectReviews::of_project(&self.root).on_trials(run, &mut trials);
        Ok(trials)
    }

    fn conversation(
        &self,
        key: &TrialKey,
        from: usize,
        limit: usize,
    ) -> Result<ConversationPage, String> {
        if let Some(Ok(page)) = self
            .endpoint_of(&key.run)
            .map(|r| r.conversation(key, from, limit))
        {
            return Ok(page);
        }
        if let Some((evaluation, side)) = arm_of(&key.stage) {
            return arms::conversation(&self.dir(&key.run)?, key, evaluation, side, from, limit);
        }
        let steps = self.steps(key)?;
        Ok(ConversationPage {
            steps: steps.iter().skip(from).take(limit).cloned().collect(),
            total: steps.len(),
        })
    }

    fn events(&self, run: &RunId, limit: usize) -> Result<Vec<EventRow>, String> {
        if let Some(Ok(events)) = self.endpoint_of(run).map(|r| r.events(run, limit)) {
            return Ok(events);
        }
        events::from_files(&self.dir(run)?, limit)
    }

    fn training(&self, run: &RunId, stage: &str) -> Result<TrainingCurves, String> {
        if let Some(Ok(curves)) = self.endpoint_of(run).map(|r| r.training(run, stage)) {
            return Ok(curves);
        }
        // Refused when sealed, as every read of a stage's items is.
        self.stage_dir(run, stage)?;
        let dir = self.dir(run)?;
        let key = (run.clone(), stage.to_owned());
        let now = self
            .looks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Taken out while it reads, so other stages are not held up.
        let held = self
            .followed
            .lock()
            .map_err(|_| "a reader failed while it followed a training stage".to_owned())?
            .remove(&key);
        let mut follower = held.map(|(_, f)| f).unwrap_or_default();
        let curves = follower.look(&dir, stage);
        if let Ok(mut followed) = self.followed.lock() {
            followed.insert(key, (now, follower));
            while followed.len() > FOLLOWED {
                let oldest = followed
                    .iter()
                    .min_by_key(|(_, (at, _))| *at)
                    .map(|(k, _)| k.clone());
                match oldest {
                    Some(k) => followed.remove(&k),
                    None => break,
                };
            }
        }
        curves
    }

    fn overview(&self) -> Result<Overview, String> {
        let listed = self.listed()?;
        let (status, verdicts_unread) = match &self.services {
            Some(services) => match services.status() {
                Ok(status) => (Some(status), None),
                Err(e) => (None, Some(clean_line(&e))),
            },
            None => (
                None,
                Some("no machine configuration is at hand to read the project's status".into()),
            ),
        };
        let mut overview = Overview {
            verdicts_unread,
            ..Overview::default()
        };
        for (id, dir) in listed {
            let found = status.as_ref().and_then(|s| {
                let canonical = dir.canonicalize().ok()?;
                s.runs.iter().find(|r| r.run == canonical)
            });
            let stages = stage_list(&dir, &self.root, &self.host).map(|(stages, ..)| stages);
            let (committed, total, running) = match &stages {
                Ok(stages) => (
                    stages
                        .iter()
                        .filter(|s| s.state == StageState::Completed)
                        .count(),
                    stages.len(),
                    stages
                        .iter()
                        .filter(|s| s.state == StageState::Running)
                        .map(|s| RunningStage {
                            key: s.key.clone(),
                            progress: self.progress_of(&id, s),
                        })
                        .collect(),
                ),
                Err(_) => (0, 0, Vec::new()),
            };
            overview.runs.push(RunStatus {
                id: id.clone(),
                verdict: found.map(|r| verdict(r.verdict)),
                reason: found.map(|r| clean_line(&r.reason)),
                action: found.and_then(|r| r.action.as_deref().map(clean_line)),
                committed,
                total,
                running,
            });
            match self.observation(&id) {
                Ok(observed) => overview.findings.extend(observed.findings),
                Err(e) => overview.unobserved.push((id, e)),
            }
        }
        // By severity; within one, by run and then as the run found them.
        overview
            .findings
            .sort_by(|a, b| (a.severity, &a.run).cmp(&(b.severity, &b.run)));
        Ok(overview)
    }

    fn observation(&self, run: &RunId) -> Result<Observation, String> {
        let dir = self.dir(run)?;
        let mark: EventMark = std::fs::metadata(dir.join(EVENTS_FILE))
            .ok()
            .and_then(|m| Some((m.len(), m.modified().ok()?)));
        if let Ok(held) = self.observed.lock() {
            if let Some((at, observed)) = held.get(run) {
                if mark.is_some() && *at == mark {
                    return Ok(self.with_stored_releases(observed.clone()));
                }
            }
        }
        let (stages, ..) = stage_list(&dir, &self.root, &self.host)?;
        let observed = project::observation(run, &dir, &stages, self.seed, &self.host)?;
        if let Ok(mut held) = self.observed.lock() {
            held.insert(run.clone(), (mark, observed.clone()));
        }
        Ok(self.with_stored_releases(observed))
    }

    fn datasets(&self, run: &RunId) -> Result<Vec<DatasetSummary>, String> {
        let dir = self.dir(run)?;
        let (stages, ..) = stage_list(&dir, &self.root, &self.host)?;
        Ok(datasets::datasets(&dir, &stages))
    }

    fn records(&self, at: &RecordsAt) -> Result<RecordPage, String> {
        let mut page = match self.endpoint_of(&at.run).map(|r| r.records(at)) {
            Some(Ok(page)) => page,
            _ => {
                let dir = self.dir(&at.run)?;
                datasets::records(&dir, &at.dataset, at.split, at.offset, &|pass, trace| {
                    self.attempt_of(&at.run, pass, trace)
                })?
            }
        };
        ProjectReviews::of_project(&self.root).on_records(
            &at.run,
            &at.dataset,
            at.split,
            &mut page.records,
        );
        Ok(page)
    }

    fn trial_records(&self, trial: &TrialKey) -> Result<TrialRecords, String> {
        if let Some(remote) = self.endpoint_of(&trial.run) {
            if let Ok(stages) = remote.stages(&trial.run) {
                let keys: Vec<String> = stages
                    .iter()
                    .filter(|s| s.state == StageState::Completed && s.is_dataset())
                    .map(|s| s.key.clone())
                    .collect();
                let read = |dataset: &str, split, page| remote.record_page(dataset, split, page);
                return Ok(datasets::trial_records(&keys, &read, trial));
            }
        }
        let dir = self.dir(&trial.run)?;
        let (stages, ..) = stage_list(&dir, &self.root, &self.host)?;
        let keys = datasets::dataset_keys(&dir, &stages);
        let read = datasets::records_in(&dir);
        let found = datasets::trial_records(&keys, &read, trial);
        Ok(found)
    }

    fn jobs(&self) -> Result<Vec<JobRow>, String> {
        let services = self.services.as_ref().ok_or_else(|| {
            "no machine configuration is at hand to read the job records".to_owned()
        })?;
        Ok(services
            .jobs()?
            .iter()
            .map(|(record, spec)| job_row(record, spec.as_ref()))
            .collect())
    }
}

impl RunDirectories {
    /// The attempt of the trial of the attempt stage `pass` of `run` whose
    /// trace is `trace`, when one is.
    fn attempt_of(&self, run: &RunId, pass: &str, trace: &str) -> Option<u32> {
        let view = self.stage_dir(run, pass).ok()?;
        view::trials_of(&view)
            .ok()?
            .into_iter()
            .find(|t| t.trace.as_ref().is_some_and(|f| f.path == trace))
            .map(|t| t.attempt)
    }

    /// `observed` with the state root's releases listed after the run's
    /// candidates and releases; a store that cannot be read says so in a row.
    fn with_stored_releases(&self, mut observed: Observation) -> Observation {
        let Some(services) = &self.services else {
            return observed;
        };
        match services.releases() {
            Ok(stored) => observed.models.extend(stored),
            Err(why) => observed.models.push(crate::model::ModelRow {
                kind: crate::model::ModelKind::Stored,
                stage: "release store".into(),
                generation: 0,
                summary: format!("cannot be read: {why}"),
                lineage: Vec::new(),
                trained: None,
            }),
        }
        observed
    }

    /// How far the running stage `stage` of `run` got: a training stage's
    /// last step, a rollout stage's slots.
    fn progress_of(&self, run: &RunId, stage: &Stage) -> StageProgress {
        if stage.trains() {
            return match self.training(run, &stage.key) {
                Ok(curves) => {
                    curves
                        .last_step
                        .map_or(StageProgress::Unknown, |at| StageProgress::Steps {
                            at,
                            of: curves.steps,
                        })
                }
                Err(_) => StageProgress::Unknown,
            };
        }
        if stage.slots.is_empty() {
            StageProgress::Unknown
        } else {
            StageProgress::Slots(stage.slots.clone())
        }
    }
}

/// `relative` as a path of plain components, or `None` when it could reach
/// outside where it is joined.
fn confined(relative: &str) -> Option<&Path> {
    let path = Path::new(relative);
    let plain =
        !relative.is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)));
    plain.then_some(path)
}

/// `relative` joined to `base`, resolved, and still inside `run`.
fn inside(base: &Path, run: &Path, relative: &str) -> Result<PathBuf, String> {
    let path = confined(relative)
        .map(|r| base.join(r))
        .ok_or_else(|| format!("{}: a path that leaves its run", clean_line(relative)))?;
    let resolved = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let run = run
        .canonicalize()
        .map_err(|e| format!("{}: {e}", run.display()))?;
    if resolved.starts_with(&run) {
        Ok(resolved)
    } else {
        Err(format!(
            "{}: a path that leaves its run",
            clean_line(relative)
        ))
    }
}

fn trial_row(run: &RunId, stage: &str, t: TrialResult) -> TrialRow {
    let seconds = match (
        t.started_at.as_deref().and_then(parse_utc),
        t.finished_at.as_deref().and_then(parse_utc),
    ) {
        (Some(start), Some(end)) if end >= start => Reading::Measured(end - start),
        (Some(_), Some(_)) => Reading::Unknown("it finished before it started".into()),
        _ => Reading::Unmeasured,
    };
    let tokens = match (t.usage.prompt_tokens, t.usage.completion_tokens) {
        (None, None) => Reading::Unmeasured,
        (p, c) => Reading::Measured(p.unwrap_or(0) + c.unwrap_or(0)),
    };
    let status = serde_json::to_value(t.grade.status)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{:?}", t.grade.status));
    TrialRow {
        key: TrialKey {
            run: run.clone(),
            stage: stage.to_owned(),
            task: clean_line(&t.task),
            slot: t.slot.slot,
            attempt: t.attempt,
        },
        status: clean_line(&status),
        passed: t.grade.passed,
        score: Reading::from_option(t.grade.score),
        seconds,
        tokens,
        model: t.model.map(|m| clean_line(&m)),
        agent: clean_line(&match &t.agent.version {
            Some(v) => format!("{} {v}", t.agent.name),
            None => t.agent.name.clone(),
        }),
        started: t.started_at.map(|s| clean_line(&s)),
        vetoes: t.grade.vetoes.iter().map(|v| clean_line(v)).collect(),
        files: [
            Some(t.native_dir.as_str()).filter(|d| !d.is_empty()),
            t.trace.as_ref().map(|trace| trace.path.as_str()),
        ]
        .into_iter()
        .flatten()
        .map(|file| clean_line(&format!("{stage}/{}", file.trim_end_matches('/'))))
        .collect(),
        has_trace: t.trace.is_some(),
        reviews: Vec::new(),
    }
}
