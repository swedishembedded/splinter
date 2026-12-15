// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that say what a
// project holds, what runs and what needs a person, for its clients. If your
// team needs expertise in operating learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The project-wide part of the read model: what each run needs and why, the
//! findings the factory's observation makes with the evidence each rests
//! on, the evaluations and the candidates and releases of a run, and the
//! project's jobs. Every value is as the SDK reported it; what it did not
//! report is absent.

use super::RunId;

/// What a run needs, as `splinter project status` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Verdict {
    /// Every stage committed and its report written.
    Complete,
    /// A controller runs it.
    Running,
    /// No controller runs it, and restarting one continues it.
    Resumable,
    /// The repository no longer matches it: a fork carries the change.
    Changed,
    /// A person stopped it.
    Cancelled,
    /// A person must look.
    Attention,
}

impl Verdict {
    /// The verdict as `project status` prints it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Complete => "complete",
            Verdict::Running => "running",
            Verdict::Resumable => "resumable",
            Verdict::Changed => "changed",
            Verdict::Cancelled => "cancelled",
            Verdict::Attention => "attention",
        }
    }
}

/// How far a stage being run got.
#[derive(Clone, Debug, PartialEq)]
pub enum StageProgress {
    /// A training stage: the last step its progress reported, of how many.
    Steps {
        /// The last step.
        at: u64,
        /// The steps it was asked for, when it said.
        of: Option<u64>,
    },
    /// A stage of rollouts: its slots by state.
    Slots(Vec<(String, usize)>),
    /// Nothing recorded says.
    Unknown,
}

/// A stage being run, and how far it got.
#[derive(Clone, Debug, PartialEq)]
pub struct RunningStage {
    /// The stage.
    pub key: String,
    /// How far it got.
    pub progress: StageProgress,
}

/// One run of the overview.
#[derive(Clone, Debug, PartialEq)]
pub struct RunStatus {
    /// The run.
    pub id: RunId,
    /// What it needs; `None` when the project's status could not be read.
    pub verdict: Option<Verdict>,
    /// Why, in words.
    pub reason: Option<String>,
    /// What a person can do, when the verdict asks for one.
    pub action: Option<String>,
    /// Stages committed.
    pub committed: usize,
    /// Stages the run knows of.
    pub total: usize,
    /// The stages being run, and how far each got.
    pub running: Vec<RunningStage>,
}

/// How much a finding asks of a person.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// Something went wrong.
    Problem,
    /// What the run concludes is weakened.
    Warning,
    /// A conclusion the run reached.
    Note,
}

impl Severity {
    /// Its name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Problem => "problem",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }
}

/// Where a finding's evidence is, in its run.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Evidence {
    /// An evaluation stage.
    Evaluation(String),
    /// A release stage.
    Release(String),
    /// A training stage.
    Training(String),
    /// An attempt stage's trials.
    Attempts(String),
}

impl Evidence {
    /// The stage the evidence is in.
    #[must_use]
    pub fn stage(&self) -> &str {
        match self {
            Evidence::Evaluation(s)
            | Evidence::Release(s)
            | Evidence::Training(s)
            | Evidence::Attempts(s) => s,
        }
    }

    /// What the evidence is, in a word.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Evidence::Evaluation(_) => "evaluation",
            Evidence::Release(_) => "release",
            Evidence::Training(_) => "training",
            Evidence::Attempts(_) => "trials",
        }
    }
}

/// One finding of a run's observation.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    /// The run.
    pub run: RunId,
    /// How much it asks of a person.
    pub severity: Severity,
    /// The rule that made it.
    pub rule: String,
    /// What it says.
    pub text: String,
    /// Where its evidence is.
    pub evidence: Evidence,
}

/// The project: every run and what it needs, and every run's findings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overview {
    /// Each run the project lists.
    pub runs: Vec<RunStatus>,
    /// Why no run has a verdict, when the project's status was not read.
    pub verdicts_unread: Option<String>,
    /// Every run's findings: by severity, then by run.
    pub findings: Vec<Finding>,
    /// Runs that could not be observed, and why.
    pub unobserved: Vec<(RunId, String)>,
}

/// A share with its 95% Wilson interval, as the observation states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Share {
    /// Counted in favour.
    pub successes: usize,
    /// Counted.
    pub total: usize,
    /// The share.
    pub value: f64,
    /// The interval's lower end.
    pub low: f64,
    /// Its upper end.
    pub high: f64,
}

/// One arm of an evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct Arm {
    /// The model it ran.
    pub model: Option<String>,
    /// Its pass rate over counted attempts.
    pub pass_rate: Option<Share>,
    /// Its attempts.
    pub trials: Option<u64>,
}

/// One evaluation of a candidate, as the observation states it.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationRow {
    /// The evaluation stage.
    pub stage: String,
    /// The candidate's training stage.
    pub candidate: String,
    /// The generation it belongs to, from 1.
    pub generation: usize,
    /// The purpose its release gave it.
    pub purpose: Option<String>,
    /// The task set, in words.
    pub task_set: String,
    /// How many tasks it holds.
    pub tasks: usize,
    /// Its decision.
    pub decision: Option<String>,
    /// The baseline arm.
    pub baseline: Arm,
    /// The candidate arm.
    pub candidate_arm: Arm,
    /// Paired slots the candidate won.
    pub wins: Option<u64>,
    /// Paired slots it lost.
    pub losses: Option<u64>,
    /// Paired slots.
    pub pairs: Option<u64>,
    /// The sign test's one-sided p.
    pub p: Option<f64>,
    /// Candidate pass rate minus the baseline's.
    pub difference: Option<f64>,
    /// The interval of the mean per-task difference: low, high.
    pub interval: Option<(f64, f64)>,
    /// Tasks the interval rests on.
    pub interval_tasks: usize,
    /// The share of slots either arm never counted.
    pub uncounted_share: Option<f64>,
    /// The candidate arm's pass rate per task.
    pub task_rates: Vec<(String, f64)>,
    /// The evaluation's parts that hold trials (its arms), to drill into.
    pub arms: Vec<String>,
}

/// Whether a model row is a trained candidate or a release decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelKind {
    /// A candidate a training stage made.
    Candidate,
    /// A release stage's decision.
    Release,
    /// A release of the state root's release store, with its lineage
    /// (`splinter release list --lineage`).
    Stored,
}

/// A candidate or a release of a run, with the chain it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRow {
    /// Which.
    pub kind: ModelKind,
    /// Its stage.
    pub stage: String,
    /// Its generation, from 1.
    pub generation: usize,
    /// What it is, in a line: a candidate's training, a release's decision.
    pub summary: String,
    /// The chain it came from, nearest first, one line each.
    pub lineage: Vec<String>,
    /// For a release, what trained the candidate it promoted (the training
    /// stage, the dataset and its product, as the release names them), or
    /// why that is not known; `None` for a candidate.
    pub trained: Option<Result<TrainedLink, String>>,
    /// For a candidate a run trained, how it was trained and what decided
    /// it; `None` for a release and for a candidate whose training was not
    /// recorded.
    pub candidate: Option<CandidateDetail>,
}

/// What a candidate's training started from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Parent {
    /// A fresh adapter on the base.
    Base,
    /// The adapter of another candidate of the run, continued.
    Candidate(String),
    /// The adapter of a champion, continued: its digest, shortened, and the
    /// release stage of this run that made it the champion when its own
    /// did.
    Champion {
        /// The adapter's digest, shortened.
        adapter: String,
        /// The run's release that made it the champion.
        release: Option<String>,
    },
}

/// A candidate's training configuration as its stage resolved it; a
/// setting it neither stated nor resolved is absent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingConfiguration {
    /// The base model, as its reference resolved.
    pub base: Option<String>,
    /// The method (`lora`, `full`).
    pub method: Option<String>,
    /// The adapter's rank.
    pub rank: Option<u64>,
    /// The steps the trainer was given.
    pub steps: Option<u64>,
    /// The passes over the data the budget asked for.
    pub epochs: Option<f64>,
    /// The peak learning rate.
    pub learning_rate: Option<f64>,
    /// What the base is held in while it trains.
    pub precision: Option<String>,
    /// The longest training row, in tokens.
    pub max_block: Option<u64>,
    /// Records averaged into one optimiser step.
    pub grad_accum: Option<u64>,
    /// The training seed.
    pub seed: Option<u64>,
}

/// Whether a capability requirement holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requirement {
    /// Every evaluation it reads meets it.
    Met,
    /// An evaluation it reads does not meet it.
    Failed,
    /// No evaluation measured it.
    Unmeasured,
}

/// One requirement of a capability, judged on a candidate's evaluations.
#[derive(Clone, Debug, PartialEq)]
pub struct Judgement {
    /// The requirement, as its capability file spells it.
    pub requirement: String,
    /// The limit the capability states.
    pub limit: f64,
    /// Whether it holds.
    pub state: Requirement,
    /// The value that decided; absent when none was measured.
    pub measured: Option<f64>,
    /// The evaluation stage that measured it.
    pub evaluation: Option<String>,
    /// Why, in words.
    pub why: String,
}

/// What a release decided about a candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct ReleaseDecision {
    /// The release stage.
    pub release: String,
    /// Whether it promoted this candidate.
    pub promoted: bool,
    /// Whether the candidate could be promoted at all.
    pub eligible: Option<bool>,
    /// The gate each purpose reached, by purpose.
    pub gates: Vec<(String, String)>,
    /// The capability whose requirements were judged, when one was named.
    pub capability: Option<String>,
    /// Its requirements, each judged on the candidate's evaluations.
    pub requirements: Vec<Judgement>,
}

/// How a candidate was trained and what the run decided about it.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateDetail {
    /// What it started from.
    pub parent: Parent,
    /// Its training configuration as resolved.
    pub configuration: TrainingConfiguration,
    /// The dataset stage it trained on, then the stages it replayed.
    pub datasets: Vec<String>,
    /// What each release that read it decided about it, in the run's
    /// order; empty when none did.
    pub decisions: Vec<ReleaseDecision>,
}

/// What trained a release's promoted candidate, as the release names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainedLink {
    /// The training stage: the candidate.
    pub training: String,
    /// The dataset stage it trained on.
    pub dataset: String,
    /// That dataset's product digest, which the run's dataset still is.
    pub product: String,
}

/// One run's observation: its evaluations, candidates, releases and
/// findings, with the seed its bootstrap intervals were drawn with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observation {
    /// The seed of its intervals.
    pub seed: u64,
    /// Its evaluations.
    pub evaluations: Vec<EvaluationRow>,
    /// Its candidates and releases, generation by generation.
    pub models: Vec<ModelRow>,
    /// What it finds.
    pub findings: Vec<Finding>,
}

/// One job of the project's state root, as `splinter jobs` lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct JobRow {
    /// Its identity (the specification's digest).
    pub id: String,
    /// What it runs, in words.
    pub label: String,
    /// Where it is.
    pub state: String,
    /// Attempts made.
    pub attempts: u32,
    /// The launcher that runs it.
    pub launcher: String,
    /// Seconds since the epoch of its last change.
    pub updated: Option<u64>,
    /// The rest, a line each: its launch, its exit, why it failed.
    pub detail: Vec<String>,
}
