// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches over durable
// experiment records, for its clients. If your team needs expertise in
// making training runs inspectable, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The read model: what the readers deliver and the interface shows, as
//! plain data. Every string in it has been sanitised by the reader that
//! built it; the reducer only reads it, and [`Model::apply`] is the one way
//! it changes.

mod attempts;
mod authoring;
mod curation;
mod datasets;
mod project;
mod refinement;
mod reviews;
mod trajectories;

use std::collections::{BTreeMap, BTreeSet};

use splinter_sdk::factory::ops::names;

use crate::history::Tiered;
use crate::value::{Reading, Slot};

pub use attempts::{AttemptRow, LiveKey, LiveLine, LiveState, LiveView, LiveWho};
pub use authoring::{
    CapabilityEvidence, CapabilityRow, CollectionRow, EvidenceKind, Inventory, ProposalRow,
    ProposalStanding, TaskAttempt, TaskRow, ValidationMark, MAX_TASK_ATTEMPTS,
};
pub use curation::{
    BatchRow, CalibrationRow, Curation, GradeLine, MeasuredShare, PolicyKind, PolicyRow,
    ProposalView, ProposedMessage, QueueRow,
};
pub use datasets::{
    DatasetSummary, ExcludedTrial, RecordLink, RecordPage, RecordRow, RecordSplit, RecordsAt,
    SnapshotCheck, SnapshotCuration, SnapshotRecordsAt, SnapshotSource, SnapshotSummary,
    TrialRecords,
};
pub use project::{
    Arm, CandidateDetail, EvaluationRow, Evidence, Finding, JobRow, Judgement, ModelKind, ModelRow,
    Observation, Overview, Parent, ReleaseDecision, Requirement, RunStatus, RunningStage, Severity,
    Share, StageProgress, TrainedLink, TrainingConfiguration, Verdict,
};
pub use refinement::{
    disposition_word, marking_word, CounterfactualLine, Disposition, HistoryLine, Marking,
    MessageId, ProjectedMessage, ProjectedRecord, ProposalLine, Refinement, RenderedRun,
    ReplayLine, Tokens,
};
pub use reviews::{standing, standing_word, Decision, ReviewMark, Reviewed};
pub use splinter_sdk::curation::BatchState;
pub use trajectories::{TrajectoriesAt, TrajectoryPage, TrajectoryRow};

/// A run, named by its directory as the project lists it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunId(pub String);

/// Where a run stands, from its records alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunProgress {
    /// Every stage of its plan committed; its manifest is written.
    Finished,
    /// Ended where a stage halted it (a floor), without failing.
    Halted,
    /// A stage failed; a resume retries it.
    Failed,
    /// Stages remain; whether a controller is working on them is not known
    /// from the records.
    Unfinished,
    /// The records cannot be read, and why.
    Unknown(String),
}

/// How many of a run's stages are in each state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageCounts {
    /// Stages the run knows of.
    pub total: usize,
    /// Committed.
    pub completed: usize,
    /// Being run.
    pub running: usize,
    /// Failed.
    pub failed: usize,
    /// Not started.
    pub waiting: usize,
}

/// One run of the project.
#[derive(Clone, Debug, PartialEq)]
pub struct RunSummary {
    /// Its identity.
    pub id: RunId,
    /// The recipe's name.
    pub recipe: Reading<String>,
    /// Where it stands.
    pub progress: RunProgress,
    /// Its stages by state.
    pub stages: StageCounts,
    /// Where its state was read from.
    pub source: Reading<ReadSource>,
}

/// Where a run's state was read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadSource {
    /// Its database, on its controller's host.
    Database,
    /// Its plain files, on another host or before any controller ran it.
    Files,
    /// The status endpoint its controller serves, at this address.
    Endpoint(String),
}

impl ReadSource {
    /// Its name: `database`, `files` or `endpoint`.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Database => "database",
            Self::Files => "files",
            Self::Endpoint(_) => "endpoint",
        }
    }

    /// It in words, with the endpoint's address.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Endpoint(reach) => format!("endpoint {reach}"),
            other => other.name().to_owned(),
        }
    }
}

/// Where a stage is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageState {
    /// In the plan, not started.
    Waiting,
    /// Being run.
    Running,
    /// Committed.
    Completed,
    /// Failed; a resume retries it.
    Failed,
    /// A state this build does not know.
    Other(String),
}

/// Where a stage's product came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Computed by the invocation that last finished the run.
    Computed,
    /// Already committed when that invocation ran: reused.
    Reused,
    /// Brought in by a fork, from the run named.
    Forked(String),
    /// Ended the run where it stood, for the reason given.
    Halted(String),
    /// No product yet.
    None,
    /// The run's manifest does not say (it never finished an invocation).
    Unknown,
}

/// Why a protected evaluation's items are refused, wherever they are asked
/// for.
pub const SEALED: &str = "sealed exam material: only its signed aggregate is read, never an item";

/// One stage of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    /// Its key.
    pub key: String,
    /// The operation it runs, when known.
    pub operation: Option<String>,
    /// Where it is.
    pub state: StageState,
    /// Where its product came from.
    pub origin: Origin,
    /// Its product's digest, shortened, when committed.
    pub product: Option<String>,
    /// Why it failed.
    pub error: Option<String>,
    /// Its rollout slots by state, for an attempt or evaluation stage.
    pub slots: Vec<(String, usize)>,
    /// Whether its view holds trials.
    pub has_trials: bool,
    /// Whether it is an attempt stage a person plays (`interactive: true`).
    pub interactive: bool,
    /// Whether it, or a stage it is part of, is a protected evaluation,
    /// whose items are sealed.
    pub sealed: bool,
}

impl Stage {
    /// Whether it trains a model: its curves are the training view's.
    #[must_use]
    pub fn trains(&self) -> bool {
        self.operation.as_deref() == Some(names::TRAIN)
    }

    /// Whether it builds a dataset: its operation is one of `dataset.*`.
    #[must_use]
    pub fn is_dataset(&self) -> bool {
        self.operation
            .as_deref()
            .is_some_and(|o| o.starts_with("dataset."))
    }
}

/// One trial, named by where it was recorded.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrialKey {
    /// The run.
    pub run: RunId,
    /// The attempt stage whose view holds it.
    pub stage: String,
    /// The pass that ran it: a stage may hold several, each with the same
    /// tasks and slot indexes.
    pub pass: String,
    /// The task's id.
    pub task: String,
    /// Its slot among the task's attempts in the pass.
    pub slot: u32,
    /// The physical attempt.
    pub attempt: u32,
}

impl TrialKey {
    /// `task#slot.attempt`.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}#{}.{}", self.task, self.slot, self.attempt)
    }

    /// The run's slot name (`pass/task/index`) of the trial.
    #[must_use]
    pub fn slot_name(&self) -> String {
        format!("{}/{}/{}", self.pass, self.task, self.slot)
    }
}

/// One trial as the trials table shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialRow {
    /// Its identity.
    pub key: TrialKey,
    /// How it ended (`graded`, `model_error`, ...).
    pub status: String,
    /// Passed, failed, or not counted (`None`).
    pub passed: Option<bool>,
    /// The verifier's reward.
    pub score: Reading<f64>,
    /// Wall-clock seconds from start to finish.
    pub seconds: Reading<f64>,
    /// Prompt plus completion tokens.
    pub tokens: Reading<u64>,
    /// The model, `connection:model`.
    pub model: Option<String>,
    /// The agent and its version.
    pub agent: String,
    /// When it started (RFC 3339).
    pub started: Option<String>,
    /// Hard vetoes on its grade.
    pub vetoes: Vec<String>,
    /// Whether it has a trajectory to read.
    pub has_trace: bool,
    /// Its files by their paths in the run (its own directory, its
    /// trajectory): what `splinter view` names it by in a decision.
    pub files: Vec<String>,
    /// The decisions about it and its task, in the order written.
    pub reviews: Vec<ReviewMark>,
}

impl TrialRow {
    /// The decision that stands on it ([`standing`]).
    #[must_use]
    pub fn standing(&self) -> Option<Decision> {
        standing(&self.reviews)
    }
}

/// Who wrote a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role {
    /// The person or the task.
    User,
    /// The agent.
    Agent,
    /// The system prompt.
    System,
    /// Another source, as named.
    Other(String),
}

/// One tool call of a step, with its result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// The call's id.
    pub id: String,
    /// The tool.
    pub name: String,
    /// Its arguments, pretty-printed.
    pub arguments: String,
    /// What it returned, when recorded.
    pub result: Option<String>,
}

/// One step of a trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Its position, from 0.
    pub index: usize,
    /// Its id in the trajectory.
    pub id: String,
    /// Who wrote it.
    pub role: Role,
    /// The model that wrote it, for an agent step.
    pub model: Option<String>,
    /// What it says.
    pub text: String,
    /// The reasoning recorded with it.
    pub reasoning: Option<String>,
    /// Its tool calls.
    pub calls: Vec<ToolCall>,
    /// The person's intervention this step is (a correction sent to the
    /// running attempt through its live session): how it reached the agent
    /// and when, in words.
    pub intervention: Option<String>,
    /// The id of the latest intervention before this step: it was done
    /// after a person's correction.
    pub after_intervention: Option<String>,
    /// The step as recorded, pretty JSON.
    pub raw_json: String,
    /// The step as YAML.
    pub raw_yaml: String,
}

/// A trial's conversation, filled part by part.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conversation {
    /// The steps read so far, in order.
    pub steps: Vec<Step>,
    /// How many steps the trajectory holds, once known.
    pub total: Option<usize>,
    /// Why it could not be read.
    pub error: Option<String>,
}

impl Conversation {
    /// Whether every step is read.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.total.is_some_and(|t| self.steps.len() >= t)
    }
}

/// One line of a run's event trail.
#[derive(Clone, Debug, PartialEq)]
pub struct EventRow {
    /// Seconds since the epoch.
    pub at: Reading<u64>,
    /// The kind of change.
    pub kind: String,
    /// What changed.
    pub subject: String,
    /// The rest of the line, compact.
    pub detail: String,
}

/// Where a training stage's curves were read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveSource {
    /// The committed product.
    Committed,
    /// The working directory of a stage still training, or that died
    /// training: what is shown may still grow.
    Working,
    /// Nowhere: the stage keeps no progress (it has not started, or it was
    /// committed before progress was kept).
    Absent,
}

/// One numeric series a trainer reported, by name.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// Its name as the trainer sent it, nested names joined by `.`.
    pub name: String,
    /// Its samples, by step.
    pub history: Tiered,
}

/// A training stage's curves: every numeric series of its progress frames,
/// the loss first, and the checkpoints its report records.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingCurves {
    /// Where they were read from.
    pub source: CurveSource,
    /// The progress file, relative to the run.
    pub file: Option<String>,
    /// Lines read.
    pub frames: u64,
    /// Lines that were not a frame (a torn last line).
    pub unreadable: u64,
    /// How many times the training job was started (a step that did not
    /// follow the one before starts another).
    pub jobs: u32,
    /// The last step reported.
    pub last_step: Option<u64>,
    /// The steps the job was asked for, when it said.
    pub steps: Option<u64>,
    /// The series, the loss first, then by name.
    pub series: Vec<Series>,
    /// Series left out beyond the most kept.
    pub dropped: usize,
    /// The step whose checkpoint became the candidate, once committed.
    pub selected_step: Option<u64>,
    /// The steps of the checkpoints evaluated on the monitoring records.
    pub checkpoints: Vec<u64>,
}

/// A read the interface needs while a view shows its result.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Subscription {
    /// The project's runs.
    Runs,
    /// One run's stages.
    Stages(RunId),
    /// One attempt stage's trials.
    Trials(RunId, String),
    /// One trial's conversation.
    Conversation(TrialKey),
    /// One run's latest events.
    Events(RunId),
    /// One training stage's curves.
    Training(RunId, String),
    /// The project: what each run needs, and every run's findings.
    Overview,
    /// One run's observation: evaluations, candidates and releases.
    Observation(RunId),
    /// The state root's jobs.
    Jobs,
    /// One run's datasets.
    Datasets(RunId),
    /// A page of a dataset's records.
    Records(RecordsAt),
    /// The records one trial became.
    TrialRecords(TrialKey),
    /// The project's dataset snapshots.
    Snapshots,
    /// A page of a snapshot's records.
    SnapshotRecords(SnapshotRecordsAt),
    /// The project's inventory: its tasks, their attempts across runs, the
    /// trajectories awaiting review.
    Inventory,
    /// The project's capabilities, each judged by its evaluations.
    Capabilities,
    /// The attempts running now across the project's runs.
    Attempts,
    /// One running attempt's session, followed live.
    Live(LiveKey),
    /// A page of the project's recorded trajectories.
    Trajectories(TrajectoriesAt),
    /// The project's curation: its policies and their review queues.
    Curation,
    /// One trial's refinement: its annotations and its projected record.
    Refinement(TrialKey),
}

/// What a reader delivers.
#[derive(Clone, Debug, PartialEq)]
pub enum Update {
    /// The runs, or why they could not be read.
    Runs(Result<Vec<RunSummary>, String>),
    /// One run's stages.
    Stages(RunId, Result<Vec<Stage>, String>),
    /// One attempt stage's trials.
    Trials(RunId, String, Result<Vec<TrialRow>, String>),
    /// A run's latest events.
    Events(RunId, Result<Vec<EventRow>, String>),
    /// Steps `from..from + steps.len()` of a conversation of `total` steps.
    ConversationPart {
        /// The trial.
        key: TrialKey,
        /// The first step's index.
        from: usize,
        /// The steps.
        steps: Vec<Step>,
        /// How many steps there are.
        total: usize,
    },
    /// A conversation could not be read.
    ConversationFailed(TrialKey, String),
    /// One training stage's curves.
    Training(RunId, String, Result<TrainingCurves, String>),
    /// The project's overview.
    Overview(Result<Overview, String>),
    /// One run's observation.
    Observation(RunId, Result<Observation, String>),
    /// The state root's jobs.
    Jobs(Result<Vec<JobRow>, String>),
    /// One run's datasets.
    Datasets(RunId, Result<Vec<DatasetSummary>, String>),
    /// A page of a dataset's records.
    Records(RecordsAt, Result<RecordPage, String>),
    /// The records one trial became.
    TrialRecords(TrialKey, Result<TrialRecords, String>),
    /// The project's dataset snapshots.
    Snapshots(Result<Vec<SnapshotSummary>, String>),
    /// A page of a snapshot's records.
    SnapshotRecords(SnapshotRecordsAt, Result<RecordPage, String>),
    /// The project's inventory.
    Inventory(Result<Inventory, String>),
    /// The project's capabilities.
    Capabilities(Result<Vec<CapabilityRow>, String>),
    /// The attempts running now.
    Attempts(Result<Vec<AttemptRow>, String>),
    /// A followed attempt's session.
    Live(LiveKey, Result<LiveView, String>),
    /// A page of the project's recorded trajectories.
    Trajectories(TrajectoriesAt, Result<TrajectoryPage, String>),
    /// The project's curation.
    Curation(Result<Curation, String>),
    /// One trial's refinement.
    Refinement(TrialKey, Result<Refinement, String>),
}

/// Everything delivered, by what it was delivered for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    /// The project's runs.
    pub runs: Slot<Vec<RunSummary>>,
    /// Each run's stages.
    pub stages: BTreeMap<RunId, Slot<Vec<Stage>>>,
    /// Each attempt stage's trials.
    pub trials: BTreeMap<(RunId, String), Slot<Vec<TrialRow>>>,
    /// Conversations being read or read.
    pub conversations: BTreeMap<TrialKey, Conversation>,
    /// Each run's latest events.
    pub events: BTreeMap<RunId, Slot<Vec<EventRow>>>,
    /// Each training stage's curves.
    pub trainings: BTreeMap<(RunId, String), Slot<TrainingCurves>>,
    /// The project's overview.
    pub overview: Slot<Overview>,
    /// Each run's observation.
    pub observations: BTreeMap<RunId, Slot<Observation>>,
    /// The state root's jobs.
    pub jobs: Slot<Vec<JobRow>>,
    /// Each run's datasets.
    pub datasets: BTreeMap<RunId, Slot<Vec<DatasetSummary>>>,
    /// Pages of datasets' records.
    pub records: BTreeMap<RecordsAt, Slot<RecordPage>>,
    /// The records trials became.
    pub trial_records: BTreeMap<TrialKey, Slot<TrialRecords>>,
    /// The project's dataset snapshots.
    pub snapshots: Slot<Vec<SnapshotSummary>>,
    /// Pages of snapshots' records.
    pub snapshot_records: BTreeMap<SnapshotRecordsAt, Slot<RecordPage>>,
    /// The project's inventory.
    pub inventory: Slot<Inventory>,
    /// The project's capabilities.
    pub capabilities: Slot<Vec<CapabilityRow>>,
    /// The attempts running now.
    pub attempts: Slot<Vec<AttemptRow>>,
    /// The followed attempts' sessions.
    pub live: BTreeMap<LiveKey, Slot<LiveView>>,
    /// Pages of the project's recorded trajectories.
    pub trajectories: BTreeMap<TrajectoriesAt, Slot<TrajectoryPage>>,
    /// The project's curation.
    pub curation: Slot<Curation>,
    /// Trials' refinements.
    pub refinements: BTreeMap<TrialKey, Slot<Refinement>>,
}

impl Model {
    /// Takes in one update.
    pub fn apply(&mut self, update: Update) {
        match update {
            Update::Runs(result) => self.runs = std::mem::take(&mut self.runs).after(result),
            Update::Stages(run, result) => {
                let slot = self.stages.remove(&run).unwrap_or_default();
                self.stages.insert(run, slot.after(result));
            }
            Update::Trials(run, stage, result) => {
                let key = (run, stage);
                let slot = self.trials.remove(&key).unwrap_or_default();
                self.trials.insert(key, slot.after(result));
            }
            Update::Events(run, result) => {
                let slot = self.events.remove(&run).unwrap_or_default();
                self.events.insert(run, slot.after(result));
            }
            Update::ConversationPart {
                key,
                from,
                steps,
                total,
            } => {
                let conversation = self.conversations.entry(key).or_default();
                // A part that does not continue what is held restarts it (a
                // reader that started over); a repeated part is ignored.
                if from == 0 {
                    conversation.steps.clear();
                    conversation.error = None;
                }
                if from == conversation.steps.len() {
                    conversation.steps.extend(steps);
                }
                conversation.total = Some(total);
            }
            Update::ConversationFailed(key, error) => {
                self.conversations.entry(key).or_default().error = Some(error);
            }
            Update::Training(run, stage, result) => {
                let key = (run, stage);
                let slot = self.trainings.remove(&key).unwrap_or_default();
                self.trainings.insert(key, slot.after(result));
            }
            Update::Overview(result) => {
                self.overview = std::mem::take(&mut self.overview).after(result);
            }
            Update::Observation(run, result) => {
                let slot = self.observations.remove(&run).unwrap_or_default();
                self.observations.insert(run, slot.after(result));
            }
            Update::Jobs(result) => self.jobs = std::mem::take(&mut self.jobs).after(result),
            Update::Datasets(run, result) => {
                let slot = self.datasets.remove(&run).unwrap_or_default();
                self.datasets.insert(run, slot.after(result));
            }
            Update::Records(at, result) => {
                let slot = self.records.remove(&at).unwrap_or_default();
                self.records.insert(at, slot.after(result));
            }
            Update::TrialRecords(key, result) => {
                let slot = self.trial_records.remove(&key).unwrap_or_default();
                self.trial_records.insert(key, slot.after(result));
            }
            Update::Snapshots(result) => {
                self.snapshots = std::mem::take(&mut self.snapshots).after(result);
            }
            Update::SnapshotRecords(at, result) => {
                let slot = self.snapshot_records.remove(&at).unwrap_or_default();
                self.snapshot_records.insert(at, slot.after(result));
            }
            Update::Inventory(result) => {
                self.inventory = std::mem::take(&mut self.inventory).after(result);
            }
            Update::Capabilities(result) => {
                self.capabilities = std::mem::take(&mut self.capabilities).after(result);
            }
            Update::Attempts(result) => {
                self.attempts = std::mem::take(&mut self.attempts).after(result);
            }
            Update::Live(key, result) => {
                let slot = self.live.remove(&key).unwrap_or_default();
                self.live.insert(key, slot.after(result));
            }
            Update::Trajectories(at, result) => {
                let slot = self.trajectories.remove(&at).unwrap_or_default();
                self.trajectories.insert(at, slot.after(result));
            }
            Update::Curation(result) => {
                self.curation = std::mem::take(&mut self.curation).after(result);
            }
            Update::Refinement(key, result) => {
                let slot = self.refinements.remove(&key).unwrap_or_default();
                self.refinements.insert(key, slot.after(result));
            }
        }
    }

    /// Drops what no subscription in `kept` reads any more, so memory is
    /// bounded by what is on screen. The run list, the overview, the jobs,
    /// the inventory, the snapshots and the capabilities stay.
    pub fn retain(&mut self, kept: &BTreeSet<Subscription>) {
        self.stages
            .retain(|run, _| kept.contains(&Subscription::Stages(run.clone())));
        self.trials.retain(|(run, stage), _| {
            kept.contains(&Subscription::Trials(run.clone(), stage.clone()))
        });
        self.conversations
            .retain(|key, _| kept.contains(&Subscription::Conversation(key.clone())));
        self.events
            .retain(|run, _| kept.contains(&Subscription::Events(run.clone())));
        self.trainings.retain(|(run, stage), _| {
            kept.contains(&Subscription::Training(run.clone(), stage.clone()))
        });
        self.observations
            .retain(|run, _| kept.contains(&Subscription::Observation(run.clone())));
        self.datasets
            .retain(|run, _| kept.contains(&Subscription::Datasets(run.clone())));
        self.records
            .retain(|at, _| kept.contains(&Subscription::Records(at.clone())));
        self.trial_records
            .retain(|key, _| kept.contains(&Subscription::TrialRecords(key.clone())));
        self.snapshot_records
            .retain(|at, _| kept.contains(&Subscription::SnapshotRecords(at.clone())));
        self.live
            .retain(|key, _| kept.contains(&Subscription::Live(key.clone())));
        self.trajectories
            .retain(|at, _| kept.contains(&Subscription::Trajectories(at.clone())));
        self.refinements
            .retain(|key, _| kept.contains(&Subscription::Refinement(key.clone())));
    }

    /// The curves of the training stage `stage` in `run`, as delivered.
    #[must_use]
    pub fn training_of(&self, run: &RunId, stage: &str) -> Option<&Slot<TrainingCurves>> {
        self.trainings.get(&(run.clone(), stage.to_owned()))
    }

    /// The stages of `run`, as delivered.
    #[must_use]
    pub fn stages_of(&self, run: &RunId) -> Option<&Slot<Vec<Stage>>> {
        self.stages.get(run)
    }

    /// The trials of `stage` in `run`, as delivered.
    #[must_use]
    pub fn trials_of(&self, run: &RunId, stage: &str) -> Option<&Slot<Vec<TrialRow>>> {
        self.trials.get(&(run.clone(), stage.to_owned()))
    }
}
