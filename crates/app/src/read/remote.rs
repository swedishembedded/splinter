// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers can follow from any machine without being able to disturb
// them, for its clients. If your team needs expertise in remote monitoring
// of machine-learning jobs, you can procure our services by sending an
// email to info@swedishembedded.com.

//! A run read through the status endpoint its controller serves: what the
//! workbench reads a run with when the run records an endpoint and its
//! controller (and so its database) is on another host. Every answer is
//! the query verbs' JSON, turned into the model and sanitised as the run
//! directory readers' is.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use splinter_sdk::attempts::{AttemptSummary, LiveSnapshot};
use splinter_sdk::endpoint::Client;
use splinter_sdk::factory::run;
use splinter_sdk::query::{
    Event, Events, Page, Paged, ProgressPage, Record, RunSummary as QueryRun, StageOrigin,
    StageRow, TraceStep, TrialDetail, TrialRow as QueryTrial, MAX_PAGE_SIZE,
};

use super::datasets::RECORD_PAGE;
use super::training::Follower;
use super::{trial_row, ConversationPage};
use crate::model::{
    EventRow, Origin, ReadSource, RecordPage, RecordSplit, RecordsAt, Role, RunId, RunProgress,
    RunSummary, Stage, StageCounts, StageState, Step, ToolCall, TrainingCurves, TrialKey, TrialRow,
};
use crate::sanitize::{clean, clean_line};
use crate::value::Reading;

/// The most pages of a listing read for one view.
pub(super) const MAX_PAGES: u64 = 20;

/// How many of a run's events are kept between reads.
const KEPT_EVENTS: usize = 10_000;

/// How many trials' slots are remembered; past it, they are forgotten and
/// looked up again.
const KEPT_SLOTS: usize = 1024;

/// One run, read through its endpoint.
pub struct EndpointRun {
    id: RunId,
    client: Client,
    /// The events read so far (the last [`KEPT_EVENTS`]) and the line to
    /// read from next: the log is followed, not read again.
    events: Mutex<(Vec<EventRow>, u64)>,
    /// The slot each trial looked up so far is named by: a conversation is
    /// read part by part, and its trial is looked up once.
    slots: Mutex<BTreeMap<TrialKey, String>>,
}

impl EndpointRun {
    /// The run named `id` in the project, read through `client`.
    #[must_use]
    pub fn new(id: RunId, client: Client) -> Self {
        Self {
            id,
            client,
            events: Mutex::new((Vec::new(), 0)),
            slots: Mutex::new(BTreeMap::new()),
        }
    }

    /// Where its endpoint answers.
    #[must_use]
    pub fn reach(&self) -> &str {
        self.client.reach()
    }

    fn mine(&self, run: &RunId) -> Result<(), String> {
        if run == &self.id {
            Ok(())
        } else {
            Err(format!("{} is not this endpoint's run", clean_line(&run.0)))
        }
    }

    /// The slot of the trial `key` names, as the endpoint names a slot
    /// (`pass/task/index`): the trial is looked up among its task's, once.
    fn slot_of(&self, key: &TrialKey) -> Result<String, String> {
        let known = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .cloned();
        if let Some(slot) = known {
            return Ok(slot);
        }
        let slot = self.look_up_slot(key)?;
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slots.len() >= KEPT_SLOTS {
            slots.clear();
        }
        slots.insert(key.clone(), slot.clone());
        Ok(slot)
    }

    fn look_up_slot(&self, key: &TrialKey) -> Result<String, String> {
        let paged: Paged<QueryTrial> = self.client.get(
            "/v1/run/trials",
            &[
                ("stage", key.stage.clone()),
                ("filter", format!("task={}", key.task)),
                ("page_size", MAX_PAGE_SIZE.to_string()),
            ],
        )?;
        paged
            .items
            .into_iter()
            .map(|t| t.trial)
            .find(|t| {
                t.slot.pass == key.pass && t.slot.slot == key.slot && t.attempt == key.attempt
            })
            .map(|t| format!("{}/{}/{}", t.slot.pass, t.slot.task, t.slot.slot))
            .ok_or_else(|| {
                format!(
                    "no trial {} in {}",
                    clean_line(&key.label()),
                    clean_line(&key.stage)
                )
            })
    }

    /// The run's summary.
    ///
    /// # Errors
    /// The endpoint does not answer.
    pub fn summary(&self) -> Result<RunSummary, String> {
        let run = self.client.get::<QueryRun>("/v1/run", &[])?;
        let counts = StageCounts {
            total: to_usize(run.stages.total),
            completed: to_usize(run.stages.completed),
            running: to_usize(run.stages.running),
            failed: to_usize(run.stages.failed),
            waiting: to_usize(run.stages.pending),
        };
        let progress = if counts.failed > 0 {
            RunProgress::Failed
        } else if run.finished {
            RunProgress::Finished
        } else {
            RunProgress::Unfinished
        };
        Ok(RunSummary {
            id: self.id.clone(),
            recipe: run
                .recipe
                .map_or(Reading::Unmeasured, |r| Reading::Measured(clean_line(&r))),
            progress,
            stages: counts,
            source: Reading::Measured(ReadSource::Endpoint(clean_line(self.reach()))),
        })
    }
}

impl super::RunDirectories {
    /// The endpoint the run `id` in `dir` is read through: its controller
    /// runs on another host and it records an endpoint that serves it.
    pub(super) fn endpoint(&self, id: &RunId, dir: &Path) -> Option<Arc<EndpointRun>> {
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
    pub(super) fn endpoint_of(&self, run: &RunId) -> Option<Arc<EndpointRun>> {
        let dir = self.dir(run).ok()?;
        self.endpoint(run, &dir)
    }
}

/// The reads a run directory reader hands to the endpoint, as
/// `ProjectSource` names them, for this one run.
impl EndpointRun {
    /// Its stages.
    ///
    /// # Errors
    /// `run` is not this endpoint's, or the endpoint does not answer.
    pub fn stages(&self, run: &RunId) -> Result<Vec<Stage>, String> {
        self.mine(run)?;
        let rows: Vec<StageRow> = self.client.get("/v1/run/stages", &[])?;
        Ok(rows.into_iter().map(stage).collect())
    }

    /// An attempt stage's trials.
    ///
    /// # Errors
    /// As [`Self::stages`].
    pub fn trials(&self, run: &RunId, stage: &str) -> Result<Vec<TrialRow>, String> {
        self.mine(run)?;
        let mut rows = Vec::new();
        for page in 1..=MAX_PAGES {
            let paged: Paged<QueryTrial> = self.client.get(
                "/v1/run/trials",
                &[
                    ("stage", stage.to_owned()),
                    ("page", page.to_string()),
                    ("page_size", MAX_PAGE_SIZE.to_string()),
                ],
            )?;
            let more = paged.next.is_some();
            rows.extend(
                paged
                    .items
                    .into_iter()
                    .map(|t| trial_row(run, stage, t.trial)),
            );
            if !more {
                break;
            }
        }
        Ok(rows)
    }

    /// Steps `from..from + limit` of a trial's conversation.
    ///
    /// # Errors
    /// As [`Self::stages`].
    pub fn conversation(
        &self,
        key: &TrialKey,
        from: usize,
        limit: usize,
    ) -> Result<ConversationPage, String> {
        self.mine(&key.run)?;
        let size = u64::try_from(limit.clamp(1, 1000)).unwrap_or(MAX_PAGE_SIZE);
        let first = u64::try_from(from).unwrap_or(u64::MAX);
        // A page of `size` steps that holds step `from`, and the next one
        // when `from` falls inside it.
        let mut steps = Vec::new();
        let mut total = 0;
        let mut page = first / size + 1;
        let slot = self.slot_of(key)?;
        while steps.len() < limit {
            let detail: TrialDetail = self.client.get(
                "/v1/run/trial",
                &[
                    ("stage", key.stage.clone()),
                    ("slot", slot.clone()),
                    ("attempt", key.attempt.to_string()),
                    ("page", page.to_string()),
                    ("page_size", size.to_string()),
                ],
            )?;
            let trace = detail.trace.ok_or_else(|| {
                detail.trace_unreadable.map_or_else(
                    || "the trial recorded no trajectory".to_owned(),
                    |why| clean_line(&why),
                )
            })?;
            total = to_usize(trace.steps.total);
            let offset = trace.steps.offset;
            let more = trace.steps.next.is_some();
            for (i, s) in trace.steps.items.into_iter().enumerate() {
                let index = to_usize(offset) + i;
                if index >= from && steps.len() < limit {
                    steps.push(step(index, s));
                }
            }
            if !more {
                break;
            }
            page += 1;
        }
        Ok(ConversationPage { steps, total })
    }

    /// Its last `limit` events, following its log.
    ///
    /// # Errors
    /// As [`Self::stages`].
    pub fn events(&self, run: &RunId, limit: usize) -> Result<Vec<EventRow>, String> {
        self.mine(run)?;
        let mut held = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for _ in 0..MAX_PAGES {
            let read: Events = self.client.get(
                "/v1/run/events",
                &[
                    ("since", held.1.to_string()),
                    ("limit", MAX_PAGE_SIZE.to_string()),
                ],
            )?;
            held.1 = read.next;
            held.0.extend(read.items.into_iter().map(event));
            let over = held.0.len().saturating_sub(KEPT_EVENTS);
            held.0.drain(..over);
            if !read.more {
                break;
            }
        }
        let skip = held.0.len().saturating_sub(limit);
        Ok(held.0[skip..].to_vec())
    }

    /// A training stage's curves.
    ///
    /// # Errors
    /// As [`Self::stages`].
    pub fn training(&self, run: &RunId, stage: &str) -> Result<TrainingCurves, String> {
        self.mine(run)?;
        let mut follower = Follower::default();
        let mut last = None;
        for page in 1..=MAX_PAGES {
            let read: ProgressPage = self.client.get(
                "/v1/run/progress",
                &[
                    ("stage", stage.to_owned()),
                    ("page", page.to_string()),
                    ("page_size", MAX_PAGE_SIZE.to_string()),
                ],
            )?;
            for point in &read.points.items {
                follower.take(point);
            }
            let more = read.points.next.is_some();
            last = Some(read);
            if !more {
                break;
            }
        }
        let read = last.ok_or_else(|| "no progress was read".to_owned())?;
        let mut curves = follower.curves(
            read.source,
            read.file.as_deref().map(clean_line),
            read.frames,
            read.unreadable,
        );
        super::training::mark(&mut curves, read.checkpoints);
        Ok(curves)
    }
}

impl EndpointRun {
    /// The attempts running now in its run, as its controller's host sees
    /// them.
    ///
    /// # Errors
    /// The endpoint does not answer.
    pub(super) fn attempts(&self) -> Result<Vec<AttemptSummary>, String> {
        let answer = self.client.get_value("/v1/run/attempts", &[])?;
        serde_json::from_value(answer["attempts"].clone())
            .map_err(|e| format!("{}/v1/run/attempts: {e}", self.reach()))
    }

    /// The session of the running attempt `name`, read now.
    ///
    /// # Errors
    /// The endpoint does not answer, or says why the session cannot be read.
    pub(super) fn snapshot(&self, name: &str) -> Result<LiveSnapshot, String> {
        self.client
            .get("/v1/run/attempt", &[("name", name.to_owned())])
    }
}

impl EndpointRun {
    /// A page of a dataset's records as the query verbs return it.
    ///
    /// # Errors
    /// The endpoint does not answer, or refuses (a sealed stage).
    pub(super) fn record_page(
        &self,
        dataset: &str,
        split: RecordSplit,
        page: Page,
    ) -> Result<Paged<Record>, String> {
        self.client.get(
            "/v1/run/records",
            &[
                ("stage", dataset.to_owned()),
                (
                    "split",
                    match split {
                        RecordSplit::Train => "train",
                        RecordSplit::Validation => "validation",
                    }
                    .to_owned(),
                ),
                ("page", (page.offset / page.limit + 1).to_string()),
                ("page_size", page.limit.to_string()),
            ],
        )
    }

    /// A page of a dataset's records, each with its provenance.
    ///
    /// # Errors
    /// `at` names another run, or the endpoint does not answer.
    pub fn records(&self, at: &RecordsAt) -> Result<RecordPage, String> {
        self.mine(&at.run)?;
        let page = Page::new(at.offset, RECORD_PAGE).map_err(|e| e.to_string())?;
        // Each pass's trials are read once, to find the attempt whose trace
        // a record names.
        let passes: std::cell::RefCell<BTreeMap<String, Vec<TrialRow>>> = Default::default();
        let attempt_of = |pass: &str, trace: &str| {
            let mut passes = passes.borrow_mut();
            if !passes.contains_key(pass) {
                let trials = self.trials(&at.run, pass).unwrap_or_default();
                passes.insert(pass.to_owned(), trials);
            }
            let file = clean_line(&format!("{pass}/{trace}"));
            passes[pass]
                .iter()
                .find(|t| t.files.contains(&file))
                .map(|t| t.key.attempt)
        };
        Ok(super::datasets::record_page(
            self.record_page(&at.dataset, at.split, page)?,
            &attempt_of,
        ))
    }
}

fn to_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

fn stage(row: StageRow) -> Stage {
    let origin = match row.origin {
        StageOrigin::Ran => Origin::Computed,
        StageOrigin::Reused => Origin::Reused,
        StageOrigin::ImportedByFork { source } => {
            Origin::Forked(clean_line(&source.display().to_string()))
        }
        StageOrigin::Halted { reason } => Origin::Halted(clean_line(&reason)),
        StageOrigin::Waiting | StageOrigin::Running | StageOrigin::Failed => Origin::None,
    };
    let state = match row.state.as_str() {
        "completed" => StageState::Completed,
        "running" => StageState::Running,
        "failed" => StageState::Failed,
        "pending" | "planned" => StageState::Waiting,
        other => StageState::Other(clean_line(other)),
    };
    // A stage that ran slots, or attempts even when a fork brought its
    // product over without running them here.
    let has_trials = !row.slots.is_empty() || row.operation.starts_with("attempt.");
    Stage {
        key: clean_line(&row.key),
        operation: Some(row.operation)
            .filter(|o| !o.is_empty())
            .map(|o| clean_line(&o)),
        state,
        origin,
        product: row.product.map(|p| {
            let hex = p.split_once(':').map_or(p.as_str(), |(_, hex)| hex);
            hex.chars().take(12).collect()
        }),
        error: row.error.map(|e| clean_line(&e)),
        has_trials,
        interactive: row.interactive,
        sealed: row.sealed,
        slots: row
            .slots
            .into_iter()
            .map(|(state, n)| (clean_line(&state), to_usize(n)))
            .collect(),
    }
}

pub(super) fn step(index: usize, s: TraceStep) -> Step {
    let role = match s.role.as_str() {
        "user" => Role::User,
        "agent" => Role::Agent,
        "system" => Role::System,
        other => Role::Other(clean_line(other)),
    };
    let raw = serde_json::to_value(&s).unwrap_or_default();
    let mut text = s.content.clone();
    for observation in &s.observations {
        text.push('\n');
        text.push_str(observation);
    }
    Step {
        index,
        id: s.step_id.to_string(),
        role,
        model: s.model.as_deref().map(clean_line),
        text: clean(&text),
        reasoning: s
            .reasoning
            .as_deref()
            .filter(|r| !r.trim().is_empty())
            .map(clean),
        calls: s
            .tool_calls
            .iter()
            .map(|c| ToolCall {
                id: clean_line(&c.id),
                name: clean_line(&c.name),
                arguments: clean(&serde_json::to_string_pretty(&c.arguments).unwrap_or_default()),
                result: c.result.as_deref().map(clean),
            })
            .collect(),
        intervention: s.intervention.as_ref().map(|mark| {
            let at = mark
                .sent_at
                .first()
                .map(|at| format!(", sent {}", clean_line(at)));
            format!(
                "{} through {}{}",
                clean_line(&mark.delivery),
                clean_line(&mark.source),
                at.unwrap_or_default()
            )
        }),
        after_intervention: s.after_intervention.map(|id| id.to_string()),
        raw_json: clean(&serde_json::to_string_pretty(&raw).unwrap_or_default()),
        raw_yaml: clean(&serde_yaml::to_string(&raw).unwrap_or_default()),
    }
}

fn event(e: Event) -> EventRow {
    let mut detail = clean_line(&e.detail.to_string());
    if detail.chars().count() > super::events::DETAIL_CHARS {
        detail = detail.chars().take(super::events::DETAIL_CHARS).collect();
    }
    EventRow {
        at: e.at.map_or(Reading::Unmeasured, Reading::Measured),
        kind: clean_line(e.kind.as_deref().unwrap_or("unreadable")),
        subject: clean_line(e.subject.as_deref().unwrap_or("")),
        detail,
    }
}
