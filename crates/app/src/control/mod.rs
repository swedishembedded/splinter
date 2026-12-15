// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches whose every action is
// the same operation its command line performs, for its clients. If your
// team needs expertise in operator interfaces for learning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What the workbench asks of the project, and what it hears back.
//!
//! Each [`Request`] is performed by the same SDK operation its CLI verb
//! calls ([`SdkControl`]): a new run is `run --detach`, a resume `resume
//! --detach`, a fork `fork --detach`, a replicate `fork --replicate
//! --detach`, a cancel `cancel`, a retry `jobs retry`, a verification
//! `verify`, a bundle `export`, a check `validate` with `plan --expanded`,
//! and a review decision the `splinter.review/v1` line `view --reviews`
//! writes. Anything that carries a run out is a detached job, so closing
//! the workbench never stops work. The reducer only emits requests; the
//! event loop performs them off its thread and hands each [`Outcome`] back.

pub mod capabilities;
pub mod counterfactual;
mod curation;
pub mod datasets;
mod derived;
mod documents;
mod import;
mod proposals;
mod refine;
pub mod releases;
pub mod saved;
mod sdk;
mod sentence;
mod tasks;
mod training;
mod written;

pub use sdk::SdkControl;

use std::sync::Arc;

use splinter_sdk::factory::binding_form::BindingField;
use splinter_sdk::factory::plan::ExpandedStage;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::review::Decision;
use splinter_sdk::Splinter;

use crate::document::{DocField, DocumentKind};
use crate::model::{Marking, MessageId, RunId, TrialKey};

/// What the workbench acts on the project with: a handle whose working
/// directory is the project and whose configuration is this machine's, and
/// how a run's controller is started as a detached job (`None`: this
/// executable cannot name itself, and nothing that carries a run out can be
/// done).
#[derive(Clone)]
pub struct Machine {
    /// The handle.
    pub splinter: Arc<Splinter>,
    /// The controller's command.
    pub controller: Option<ControllerCommand>,
}

/// A run to start: its recipe, its bindings as a `splinter.bindings/v1`
/// document, where it goes, and where its bindings are written first, when
/// they are to be kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    /// The recipe, relative to the project, or `std:NAME@N`.
    pub recipe: String,
    /// The bindings document, YAML.
    pub bindings: String,
    /// The new run's directory, relative to the project.
    pub out: String,
    /// The file the bindings are written to first, relative to the project.
    pub save: Option<String>,
}

/// One action on the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    /// The recipes a run can start from: the project's and the standard
    /// workflows.
    Recipes,
    /// What `recipe` leaves to its runner, and the bindings document a form
    /// starts from.
    Describe {
        /// The recipe.
        recipe: String,
    },
    /// `validate` and `plan --expanded` of `recipe` under `bindings`.
    Check {
        /// The recipe.
        recipe: String,
        /// The bindings document.
        bindings: String,
        /// Which edit of the form this is; an outcome of an older one is
        /// dropped.
        generation: u64,
    },
    /// `run RECIPE --out DIR --detach`.
    Start(Launch),
    /// `fork RUN --recipe RECIPE --out DIR --detach`.
    Fork {
        /// The run whose products are reused.
        from: RunId,
        /// The changed recipe, its bindings and the new run.
        launch: Launch,
    },
    /// `fork RUN --replicate --out DIR --detach`.
    Replicate {
        /// The run replicated.
        from: RunId,
        /// The new run's directory, relative to the project.
        out: String,
    },
    /// `resume RUN --detach`.
    Resume {
        /// The run.
        run: RunId,
    },
    /// `cancel RUN`.
    Cancel {
        /// The run.
        run: RunId,
    },
    /// `verify RUN`.
    Verify {
        /// The run.
        run: RunId,
    },
    /// `export RUN --out FILE`.
    Export {
        /// The run.
        run: RunId,
        /// The bundle, relative to the project.
        out: String,
    },
    /// `jobs retry`: every failed or lost job its retry policy allows
    /// another attempt.
    Retry,
    /// Trials saved as one of the project's views.
    SaveView(Box<ViewToSave>),
    /// Chosen trials corrected in a fork of their run, carried out as a
    /// detached job (`splinter derive corrections`).
    Correct(Box<CorrectionAsk>),
    /// A run's compute as its records say (`splinter query compute`); it
    /// changes nothing.
    Compute {
        /// The run.
        run: RunId,
    },
    /// What a loop, a study or a probe left behind; it changes nothing.
    Campaign(CampaignRead),
    /// A person's correction sent to a running attempt through its live
    /// session (`splinter attempts correct RUN ATTEMPT TEXT`): it steers the
    /// turn running, and the trajectory records it as an intervention.
    Steer {
        /// The run.
        run: RunId,
        /// The attempt, by its name in the run.
        attempt: String,
        /// The correction, one line.
        text: String,
    },
    /// The project's saved views; it changes nothing.
    ListViews,
    /// The rows of the project's view `name`; it changes nothing.
    RunView {
        /// The view.
        name: String,
    },
    /// Runs compared evaluation by evaluation (`splinter query compare`);
    /// it changes nothing.
    Compare {
        /// The runs, in the order compared.
        runs: Vec<RunId>,
    },
    /// A trial rejected and so excluded from every later dataset that
    /// reads the project's review file: the rejection names its trace
    /// (`splinter derive exclude`).
    Exclude {
        /// The trial.
        trial: Box<TrialKey>,
        /// Why; may be empty.
        reason: String,
    },
    /// A sentence routed as `splinter "SENTENCE"` routes it: a command the
    /// router settles on runs as a detached job, a reading it is unsure of
    /// is asked back.
    Sentence {
        /// The sentence.
        text: String,
    },
    /// The tasks named validated by `splinter tasks validate`, run as a
    /// process of its own: read from their files, then attempted by doing
    /// nothing and by their reference solution on the execution worker,
    /// each result recorded.
    Validate {
        /// The tasks, as `COLLECTION:ID`.
        tasks: Vec<String>,
    },
    /// A document a person edits, read with the fields its form shows.
    OpenDocument(DocumentKind),
    /// A document checked by the operation that owns it.
    CheckDocument {
        /// Which document.
        kind: DocumentKind,
        /// Its text.
        text: String,
        /// Which edit of the form this is; an outcome of an older one is
        /// dropped.
        generation: u64,
    },
    /// A document checked again and saved, whole or not at all.
    SaveDocument {
        /// Which document.
        kind: DocumentKind,
        /// Its text.
        text: String,
    },
    /// A curation proposal accepted as it stands (`splinter curation
    /// accept`): written through the review and annotation files.
    AcceptProposal {
        /// The proposal's identity.
        proposal: String,
    },
    /// Every proposal of a curation policy no person must review, accepted
    /// (`splinter curation accept --routine`).
    AcceptRoutine {
        /// The curation policy.
        policy: String,
    },
    /// The project's dataset snapshots with their provenance
    /// (`splinter dataset snapshot list`); one snapshot with its records
    /// when `id` names it.
    Snapshots {
        /// The snapshot, by its id, identity or a unique prefix.
        id: Option<String>,
    },
    /// A snapshot exported for brain and other readers (`splinter dataset
    /// snapshot export ID --out DIR`).
    ExportSnapshot {
        /// The snapshot.
        id: String,
        /// A new or empty directory, relative to the project.
        out: String,
    },
    /// A release action of the Models view: export, merge, publication or
    /// rollback.
    Release(Box<releases::ReleaseAsk>),
    /// A candidate evaluated on a capability and promoted by its
    /// requirements, as a detached fork of its run (`splinter capability
    /// evaluate --promote`).
    Evaluate(Box<capabilities::EvaluateAsk>),
    /// The trial a snapshot's record was made from, gone to.
    SnapshotRecord {
        /// The snapshot.
        id: String,
        /// `train` or `validation`.
        split: String,
        /// The record's line, from 0.
        line: usize,
    },
    /// Messages of a trial's trajectory set to a disposition, or restored
    /// (`splinter trajectories annotate`): appended to the project's
    /// annotation file, refused with the SDK's reason where the record
    /// cannot honour it.
    Annotate(Box<AnnotateAsk>),
    /// A note about messages of a trial's trajectory (`splinter
    /// trajectories note`).
    NoteMessages(Box<NoteAsk>),
    /// A trial's effective dispositions committed as a derived trajectory
    /// (`splinter trajectories commit`), the messages its latest commit
    /// replaced or added carried on.
    CommitRefinement {
        /// The trial.
        trial: TrialKey,
    },
    /// Two revisions of a trial's record compared message by message, each
    /// projected by the SDK; it changes nothing.
    CompareRevisions(Box<Revisions>),
    /// A derived trajectory of a trial replayed as a detached job
    /// (`splinter trajectories replay`): its verdict is recorded when it
    /// ends.
    Replay {
        /// The trial.
        trial: Box<TrialKey>,
        /// The derived trajectory's digest.
        derived: String,
    },
    /// A counterfactual of a trial made and run, compared, chosen to train,
    /// proposed or accepted (`splinter trajectories branch|transform|
    /// correct|compare|choose|propose|accept`).
    Counterfactual(Box<counterfactual::CounterfactualAct>),
    /// A counterfactual batch over the marked trajectories, started as a
    /// detached job (`splinter trajectories batch`).
    CounterfactualBatch(Box<counterfactual::CounterfactualBatchAsk>),
    /// A decision appended to the project's review file.
    Review {
        /// The run it concerns.
        run: RunId,
        /// What it concerns (`trial:...`, `task:...`, `record:...`).
        target: String,
        /// What was decided.
        decision: Decision,
        /// Why; may be empty.
        note: String,
    },
}

impl Request {
    /// Whether it takes long enough (attempts on the execution worker, a
    /// release action reaching brain or the Hub) that it is performed beside
    /// the other requests, not before them.
    #[must_use]
    pub fn is_long(&self) -> bool {
        matches!(self, Request::Validate { .. } | Request::Release(_))
    }

    /// What it does, for a notice that it failed.
    #[must_use]
    pub fn what(&self) -> String {
        match self {
            Request::Recipes => "listing the recipes".into(),
            Request::Describe { recipe } => format!("reading {recipe}"),
            Request::Check { recipe, .. } => format!("checking {recipe}"),
            Request::Start(launch) => format!("starting {}", launch.out),
            Request::Fork { from, launch } => format!("forking {} into {}", from.0, launch.out),
            Request::Replicate { from, out } => format!("replicating {} into {out}", from.0),
            Request::Resume { run } => format!("resuming {}", run.0),
            Request::Cancel { run } => format!("cancelling {}", run.0),
            Request::Verify { run } => format!("verifying {}", run.0),
            Request::Export { run, out } => format!("exporting {} to {out}", run.0),
            Request::Retry => "retrying the failed jobs".into(),
            Request::Review { target, .. } => format!("recording a decision on {target}"),
            Request::AcceptProposal { .. } => "accepting the proposal".into(),
            Request::AcceptRoutine { policy } => {
                format!("accepting the routine proposals of {policy}")
            }
            Request::Exclude { trial, .. } => format!("excluding {}", trial.label()),
            Request::Compare { runs } => format!("comparing {} runs", runs.len()),
            Request::SaveView(view) => format!("saving the view {}", view.name),
            Request::ListViews => "listing the saved views".into(),
            Request::Campaign(read) => format!("reading {}", read.what()),
            Request::Compute { run } => format!("reading the compute of {}", run.0),
            Request::Steer { attempt, .. } => format!("correcting {attempt}"),
            Request::Correct(ask) => {
                format!("correcting {} trials of {}", ask.trials.len(), ask.run.0)
            }
            Request::RunView { name } => format!("running the view {name}"),
            Request::Sentence { text } => format!("routing \"{text}\""),
            Request::Validate { tasks } => format!("validating {} tasks", tasks.len()),
            Request::OpenDocument(kind) => format!("reading the {}", kind.title().to_lowercase()),
            Request::CheckDocument { kind, .. } => {
                format!("checking the {}", kind.title().to_lowercase())
            }
            Request::SaveDocument { kind, .. } => {
                format!("saving the {}", kind.title().to_lowercase())
            }
            Request::Release(ask) => ask.what(),
            Request::Evaluate(ask) => ask.what(),
            Request::Snapshots { id: None } => "listing the dataset snapshots".into(),
            Request::Snapshots { id: Some(id) } => format!("reading the snapshot {id}"),
            Request::ExportSnapshot { id, out } => format!("exporting the snapshot {id} to {out}"),
            Request::SnapshotRecord { id, split, line } => {
                format!("finding the trial of {split} record {line} of {id}")
            }
            Request::Annotate(ask) => format!(
                "setting {} messages of {} to {}",
                ask.messages.len(),
                ask.trial.label(),
                crate::model::marking_word(ask.marking)
            ),
            Request::NoteMessages(ask) => format!("writing a note on {}", ask.trial.label()),
            Request::CommitRefinement { trial } => format!("committing {}", trial.label()),
            Request::CompareRevisions(revisions) => {
                format!("comparing revisions of {}", revisions.trial.label())
            }
            Request::Replay { trial, .. } => format!("replaying {}", trial.label()),
            Request::Counterfactual(act) => act.what(),
            Request::CounterfactualBatch(ask) => format!(
                "starting a counterfactual batch over {} trajectories",
                ask.trials.len()
            ),
        }
    }
}

/// The trials of `stage` of `run` under `filter` (the trial filter
/// grammar) and `sort`, as the project's view `name` keeps them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewToSave {
    /// The view's name.
    pub name: String,
    /// The run.
    pub run: RunId,
    /// The attempt stage.
    pub stage: String,
    /// The filter, when one is in force.
    pub filter: Option<String>,
    /// The sort columns, `-` first for descending.
    pub sort: Vec<String>,
}

/// Trials of one attempt stage to correct: the teacher role locates where
/// each went wrong (an instruction and the JSON Schema of a fork point,
/// both files of the project), and a fork of the run continues each from
/// there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorrectionAsk {
    /// The run.
    pub run: RunId,
    /// The attempt stage.
    pub stage: String,
    /// The trials, each its task's last failed attempt.
    pub trials: Vec<TrialKey>,
    /// The model role that locates the mistakes.
    pub teacher: String,
    /// The locating instruction.
    pub instruction: String,
    /// The JSON Schema of a fork point.
    pub output_schema: String,
    /// The derived run's directory, relative to the project.
    pub out: String,
}

/// Messages of one trial to set to a disposition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnotateAsk {
    /// The trial.
    pub trial: TrialKey,
    /// The messages.
    pub messages: Vec<MessageId>,
    /// What they are set to.
    pub marking: Marking,
    /// Why, in the person's words.
    pub reason: String,
    /// Whether it undoes an earlier disposition, which is then not undone
    /// again.
    pub undoing: bool,
}

/// A note about messages of one trial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoteAsk {
    /// The trial.
    pub trial: TrialKey,
    /// The messages.
    pub messages: Vec<MessageId>,
    /// The note.
    pub text: String,
}

/// Two revisions of one trial's record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Revisions {
    /// The trial.
    pub trial: TrialKey,
    /// The earlier: a derived trajectory's digest, or the recorded
    /// trajectory when `None`.
    pub from: Option<String>,
    /// The later: a derived trajectory's digest, or the draft when `None`.
    pub to: Option<String>,
}

/// What undoes one disposition: the reverse markings, appended as new
/// annotation events (the history keeps both).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Undo {
    /// The trial.
    pub trial: TrialKey,
    /// Each marking that restores what messages were set to before, with
    /// the messages it applies to.
    pub reverse: Vec<(Marking, Vec<MessageId>)>,
}

/// A campaign's record to read, by its paths in the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CampaignRead {
    /// A loop's directory of `gN` runs (`splinter loop run --out DIR`).
    Loop {
        /// The directory.
        dir: String,
    },
    /// A study's arms (`splinter study run STUDY --out DIR`).
    Study {
        /// The study file.
        study: String,
        /// The directory its cells ran into.
        out: String,
    },
    /// A probe run (`splinter probe`), against the run it forked.
    Probe {
        /// The probe's run.
        run: String,
    },
}

impl CampaignRead {
    /// What it reads, in words.
    #[must_use]
    pub fn what(&self) -> String {
        match self {
            Self::Loop { dir } => format!("the loop {dir}"),
            Self::Study { study, out } => format!("the study {study} in {out}"),
            Self::Probe { run } => format!("the probe {run}"),
        }
    }
}

/// A recipe a run can start from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecipeEntry {
    /// How a run names it: a path relative to the project, or `std:NAME@N`.
    pub path: String,
    /// Its `name:`, when it reads.
    pub name: Option<String>,
}

/// What a request came to.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// The recipes.
    Recipes(Result<Vec<RecipeEntry>, String>),
    /// What a recipe leaves to its runner.
    Described {
        /// The recipe.
        recipe: String,
        /// Its fields, or why it cannot be read.
        fields: Result<Vec<BindingField>, String>,
        /// The bindings document a form starts from (the project's default
        /// bindings, or an empty document).
        bindings: String,
    },
    /// A check: every problem at once, or the plan the run would compute.
    Checked {
        /// The edit it checked.
        generation: u64,
        /// Every problem `validate` reports; empty when it is valid.
        problems: Vec<String>,
        /// Every stage the run computes, as `plan --expanded` shows it.
        plan: Vec<ExpandedStage>,
    },
    /// A document to edit, read.
    DocumentOpened {
        /// Which document.
        kind: DocumentKind,
        /// Its text, or why it cannot be read.
        text: Result<String, String>,
        /// The fields its form shows.
        fields: Vec<DocField>,
        /// Where it is read from and saved to, in words.
        origin: String,
    },
    /// A check of a document: every problem at once, or what saving it
    /// makes.
    DocumentChecked {
        /// The edit it checked.
        generation: u64,
        /// Every problem; empty when it is valid.
        problems: Vec<String>,
        /// What saving it makes, resolved, in lines.
        preview: Vec<String>,
    },
    /// A document was saved: its form closes.
    DocumentSaved {
        /// Which document.
        kind: DocumentKind,
        /// What was done, in words.
        notice: String,
    },
    /// A run was started: the workbench goes to it.
    Started {
        /// The new run, named as the project lists it.
        run: RunId,
        /// What was done, in words.
        notice: String,
    },
    /// A trial to go to: its run, attempt stage, task and slot index.
    Trial {
        /// The run, as the project names it.
        run: RunId,
        /// The attempt stage.
        stage: String,
        /// The task.
        task: String,
        /// The slot's index among the task's attempts, when known.
        slot: Option<String>,
        /// What was done, in words.
        notice: String,
    },
    /// An action planned and checked, waiting for a person's yes: what it
    /// asks, what it does in lines, and the request sent on yes (which
    /// carries what the plan drew, and is refused when that changed).
    Ask {
        /// What it asks.
        title: String,
        /// What the action does, in lines.
        lines: Vec<String>,
        /// What is done on yes.
        request: Request,
    },
    /// A trial's refinement changed.
    Refined {
        /// The trial.
        trial: TrialKey,
        /// What was done, in words.
        notice: String,
        /// What undoes it, when it is a disposition that may be undone.
        undo: Option<Undo>,
        /// Whether it was committed: what came before may no longer be
        /// undone.
        committed: bool,
    },
    /// Done; what happened, in words.
    Done(String),
    /// A result to read whole (a verification).
    Report {
        /// What it reports on.
        title: String,
        /// Its lines.
        lines: Vec<String>,
        /// Whether it reports a failure.
        failed: bool,
    },
    /// The request was refused or failed.
    Failed {
        /// What was asked.
        what: String,
        /// Why it failed.
        error: String,
    },
}

/// What performs the workbench's requests.
pub trait ProjectControl: Send + Sync {
    /// Performs `request` and says what came of it.
    fn perform(&self, request: &Request) -> Outcome;

    /// The command line that plays `task` of the interactive stage `stage`
    /// of `run` on this terminal (`splinter play RUN --stage STAGE --task
    /// TASK --no-run`), program first.
    ///
    /// # Errors
    /// No command can be named here.
    fn play_command(&self, run: &RunId, stage: &str, task: &str) -> Result<Vec<String>, String>;

    /// The command line that gives this terminal to the running attempt
    /// `attempt` of `run` in sven's own interface until the person detaches
    /// (`splinter attempts attach RUN ATTEMPT`), program first.
    ///
    /// # Errors
    /// No command can be named here.
    fn attach_command(&self, run: &RunId, attempt: &str) -> Result<Vec<String>, String>;
}
