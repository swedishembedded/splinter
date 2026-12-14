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

mod training;
mod trajectory;

pub use training::{LOSS, MAX_SERIES};

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use splinter_sdk::factory::run::{
    self, ForkOrigin, RunManifest, FORK_FILE, RECIPE_FILE, RUN_MANIFEST,
};
use splinter_sdk::factory::view::{self, TRIALS_FILE};
use splinter_sdk::project::{self, Project};
use splinter_sdk::store::factory::runstate::EVENTS_FILE;
use splinter_sdk::vocabulary::clock::parse_utc;
use splinter_sdk::vocabulary::factory::product::TrialResult;

use crate::model::{
    EventRow, Origin, RunId, RunProgress, RunSummary, Stage, StageCounts, StageState, Step,
    TrainingCurves, TrialKey, TrialRow,
};
use crate::sanitize::clean_line;
use crate::value::Reading;

/// The largest trajectory read.
pub const MAX_TRAJECTORY_BYTES: u64 = 64 * 1024 * 1024;
/// How many training stages are followed at once; the one looked at least
/// recently is let go first.
const FOLLOWED: usize = 8;
/// How much of the end of an event trail is read.
const EVENT_TAIL_BYTES: u64 = 1024 * 1024;
/// The longest event detail kept.
const DETAIL_CHARS: usize = 240;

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
}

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
        }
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
        })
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
        let mut found: Vec<(RunId, PathBuf)> = project::discover(&project)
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

    /// The view of `stage` in `run`, which must be a plain relative path.
    fn stage_dir(&self, run: &RunId, stage: &str) -> Result<PathBuf, String> {
        let dir = self.dir(run)?;
        let relative =
            confined(stage).ok_or_else(|| format!("{}: not a stage key", clean_line(stage)))?;
        Ok(dir.join(relative))
    }

    fn summary(&self, id: RunId, dir: &Path) -> RunSummary {
        let recipe = recipe_name(dir).map_or(Reading::Unmeasured, Reading::Measured);
        match stage_list(dir, &self.root) {
            Ok((stages, manifest)) => {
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
                }
            }
            Err(e) => RunSummary {
                id,
                recipe,
                progress: RunProgress::Unknown(e),
                stages: StageCounts::default(),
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
            .map(|(id, dir)| self.summary(id, &dir))
            .collect())
    }

    fn stages(&self, run: &RunId) -> Result<Vec<Stage>, String> {
        stage_list(&self.dir(run)?, &self.root).map(|(stages, _)| stages)
    }

    fn trials(&self, run: &RunId, stage: &str) -> Result<Vec<TrialRow>, String> {
        let view = self.stage_dir(run, stage)?;
        let trials = view::trials_of(&view).map_err(|e| e.to_string())?;
        Ok(trials
            .into_iter()
            .map(|t| trial_row(run, stage, t))
            .collect())
    }

    fn conversation(
        &self,
        key: &TrialKey,
        from: usize,
        limit: usize,
    ) -> Result<ConversationPage, String> {
        let steps = self.steps(key)?;
        Ok(ConversationPage {
            steps: steps.iter().skip(from).take(limit).cloned().collect(),
            total: steps.len(),
        })
    }

    fn events(&self, run: &RunId, limit: usize) -> Result<Vec<EventRow>, String> {
        let path = self.dir(run)?.join(EVENTS_FILE);
        let text = match tail(&path, EVENT_TAIL_BYTES) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let mut rows: Vec<EventRow> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(event_row)
            .collect();
        let skip = rows.len().saturating_sub(limit);
        Ok(rows.split_off(skip))
    }

    fn training(&self, run: &RunId, stage: &str) -> Result<TrainingCurves, String> {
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

/// A run directory as the project names it: relative to the project root
/// when it is below it, as recorded otherwise.
fn named(run: &Path, root: &Path) -> String {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let run = run.canonicalize().unwrap_or_else(|_| run.to_path_buf());
    run.strip_prefix(&root)
        .map_or_else(|_| run.display().to_string(), |r| r.display().to_string())
}

/// The recipe's name, from the run's manifest or its recipe.
fn recipe_name(dir: &Path) -> Option<String> {
    if let Some(manifest) = manifest(dir) {
        return Some(clean_line(&manifest.recipe));
    }
    let text = std::fs::read_to_string(dir.join(RECIPE_FILE)).ok()?;
    let value: serde_yaml::Value = serde_yaml::from_str(&text).ok()?;
    value.get("name")?.as_str().map(clean_line)
}

fn manifest(dir: &Path) -> Option<RunManifest> {
    let bytes = std::fs::read(dir.join(RUN_MANIFEST)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The recipe's stages in order: id and operation.
fn planned(dir: &Path) -> Vec<(String, String)> {
    let Ok(text) = std::fs::read_to_string(dir.join(RECIPE_FILE)) else {
        return Vec::new();
    };
    let Ok(value) = serde_yaml::from_str::<serde_yaml::Value>(&text) else {
        return Vec::new();
    };
    value
        .get("stages")
        .and_then(serde_yaml::Value::as_sequence)
        .map(|stages| {
            stages
                .iter()
                .filter_map(|s| {
                    let id = s.get("id")?.as_str()?;
                    let uses = s
                        .get("uses")
                        .and_then(serde_yaml::Value::as_str)
                        .unwrap_or("");
                    Some((id.to_owned(), uses.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Every stage the run knows, recorded or planned, with its origin (a run a
/// product was forked from named as the project names it); and the
/// manifest when the run has one.
fn stage_list(dir: &Path, root: &Path) -> Result<(Vec<Stage>, Option<RunManifest>), String> {
    // No host is named, so the run is read from its plain files, which is
    // right on any host.
    let status = run::status(dir, "").map_err(|e| e.to_string())?;
    let manifest = manifest(dir);
    let forked: Option<ForkOrigin> = std::fs::read(dir.join(FORK_FILE))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let plan = planned(dir);
    let operations: BTreeMap<&str, &str> = plan
        .iter()
        .map(|(id, uses)| (id.as_str(), uses.as_str()))
        .collect();
    let mut stages: Vec<Stage> = status
        .into_iter()
        .map(|s| {
            let entry = manifest
                .as_ref()
                .and_then(|m| m.stages.iter().find(|e| e.key == s.key));
            let halted = manifest
                .as_ref()
                .and_then(|m| m.halted.iter().find(|h| h.stage == s.key));
            let fork_source = forked.as_ref().and_then(|f| {
                f.products
                    .iter()
                    .find(|p| {
                        entry.is_some_and(|e| e.stage == p.stage)
                            || (entry.is_none() && p.name == s.key)
                    })
                    .map(|p| named(&p.source, root))
            });
            let origin = match (&s.product, halted, fork_source, entry) {
                (_, Some(h), _, _) => Origin::Halted(clean_line(&h.reason)),
                (None, ..) => Origin::None,
                (Some(_), None, Some(source), _) => Origin::Forked(clean_line(&source)),
                (Some(_), None, None, Some(e)) if e.computed => Origin::Computed,
                (Some(_), None, None, Some(_)) => Origin::Reused,
                (Some(_), None, None, None) => Origin::Unknown,
            };
            let state = match s.state.as_str() {
                "completed" => StageState::Completed,
                "running" => StageState::Running,
                "failed" => StageState::Failed,
                "pending" => StageState::Waiting,
                other => StageState::Other(clean_line(other)),
            };
            let operation = entry
                .map(|e| e.operation.clone())
                .or_else(|| operations.get(s.key.as_str()).map(|o| (*o).to_owned()))
                .filter(|o| !o.is_empty())
                .map(|o| clean_line(&o));
            let has_trials =
                confined(&s.key).is_some_and(|k| dir.join(k).join(TRIALS_FILE).is_file());
            Stage {
                key: clean_line(&s.key),
                operation,
                state,
                origin,
                product: s.product.map(|d| d.hex().chars().take(12).collect()),
                error: s.error.map(|e| clean_line(&e)),
                slots: s
                    .slots
                    .into_iter()
                    .map(|(k, n)| (clean_line(&k), n))
                    .collect(),
                has_trials,
            }
        })
        .collect();
    // A stage's own parts (`eval/_arms/baseline`) are not in the manifest:
    // their product came from where their stage's did.
    let roots: BTreeMap<String, Origin> = stages
        .iter()
        .filter(|s| !s.key.contains('/'))
        .map(|s| (s.key.clone(), s.origin.clone()))
        .collect();
    for stage in &mut stages {
        if let (Origin::Unknown, Some((root, _))) = (&stage.origin, stage.key.split_once('/')) {
            if let Some(origin) = roots.get(root) {
                stage.origin = origin.clone();
            }
        }
    }
    for (id, uses) in &plan {
        if !stages.iter().any(|s| &s.key == id) {
            stages.push(Stage {
                key: clean_line(id),
                operation: (!uses.is_empty()).then(|| clean_line(uses)),
                state: StageState::Waiting,
                origin: Origin::None,
                product: None,
                error: None,
                slots: Vec::new(),
                has_trials: false,
            });
        }
    }
    // Plan order, each stage's parts after it.
    let rank = |key: &str| {
        let root = key.split_once('/').map_or(key, |(r, _)| r);
        plan.iter()
            .position(|(id, _)| id == root)
            .unwrap_or(plan.len())
    };
    stages.sort_by(|a, b| (rank(&a.key), &a.key).cmp(&(rank(&b.key), &b.key)));
    Ok((stages, manifest))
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
        has_trace: t.trace.is_some(),
    }
}

/// The last `bytes` of a file, from its first whole line.
fn tail(path: &Path, bytes: u64) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let start = len.saturating_sub(bytes);
    file.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::new();
    file.take(bytes).read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    Ok(match (start > 0, text.find('\n')) {
        (true, Some(at)) => text[at + 1..].to_owned(),
        _ => text,
    })
}

fn event_row(line: &str) -> EventRow {
    match serde_json::from_str::<Value>(line) {
        Ok(v) => {
            let detail = v.get("detail").map(Value::to_string).unwrap_or_default();
            let mut detail = clean_line(&detail);
            if detail.chars().count() > DETAIL_CHARS {
                detail = detail.chars().take(DETAIL_CHARS).collect();
            }
            EventRow {
                at: v
                    .get("at")
                    .and_then(Value::as_u64)
                    .map_or(Reading::Unmeasured, Reading::Measured),
                kind: clean_line(v.get("kind").and_then(Value::as_str).unwrap_or("")),
                subject: clean_line(v.get("subject").and_then(Value::as_str).unwrap_or("")),
                detail,
            }
        }
        Err(e) => EventRow {
            at: Reading::Unknown("an unreadable line".into()),
            kind: "unreadable".into(),
            subject: String::new(),
            detail: clean_line(&e.to_string()),
        },
    }
}
