// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-set curation that projects
// verified agent experience into supervised datasets, for its clients. If
// your team needs expertise in dataset curation for fine-tuning, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Views: many training sets projected from one store of verified
//! experiences.
//!
//! A [`View`] reads a [`Corpus`] - experiences with their annotations, and
//! the tasks and sources beside them - and returns a [`Projection`]: the
//! [`Record`]s it yields for one [`Objective`], and how many candidates it
//! excluded for each [`Exclusion`] reason. Views never write to the store:
//! re-grading an experience (a new annotation) changes what a view yields,
//! while the experience stays as it was.
//!
//! | View | Objective | Projection |
//! |---|---|---|
//! | [`SftFinal`] | SFT | a passed experience's instruction and final answer |
//! | [`SftStep`] | SFT | each action of a trajectory, in the context before it |
//! | [`Critic`] | SFT | a task and candidate answer, and a verified critique of it |
//! | [`Preference`] | preference | a chosen and a rejected continuation of one prompt: a verified pass and a verified fail of one task by one policy, or a repair against the failure it continues |
//! | [`Feedback`] | feedback (KTO) | a verified attempt's continuation of its prompt, desirable when it passed |
//! | [`VerifierView`] | classification | a task and candidate answer, and `pass` or `fail` |
//! | [`DecisionView`] | SFT | the passing action where a passing and a failed attempt part |
//! | [`Retrieval`] | contrastive | an instruction and the source span it is grounded in |
//! | [`OutcomeView`] | reward | a whole trajectory and its derived reward |
//! | [`PolicyGradient`] | policy gradient | each action of every graded attempt, with the attempt's reward and the group of attempts of its task it is compared with |
//! | [`DenoiseView`] | SFT | a denoise task's corrupted passage and its original |
//! | [`Cpt`] | continued pretraining | the raw text of source parts |
//! | [`Voice`] | SFT | the writer's own text, a stretch of whole sections at a time, as the answer |
//! | [`Rehearsal`] | SFT | a model's own answers as given, unless a verifier decided one wrong |
//! | [`Transition`] | SFT | what the environment answered each action of an attempt, passed or failed, in the context through the action |
//!
//! Every conversation a view projects starts with [`SYSTEM_PROMPT`](splinter_core::prompt::SYSTEM_PROMPT), the
//! system turn every model run on a task is sent: the policy is trained
//! under the prompt it answers under. What a student sees in its own turn
//! is decided by a [`Strip`] policy: by default only the instruction, never
//! what only the teacher saw - also when the experience is a teacher's
//! solve, prompted with the task's grounding material. A view drops
//! privileged context only from an instruction [`splinter_core::selfcontained::check_self_contained`]
//! accepts; see [`strip`](Strip) for the rules.
//!
//! [`write_dataset`] writes a projection in the one format its objective
//! maps to - brain's `generic-messages-v2` for chat records and
//! `generic-preference-v1` for preference pairs, Splinter's export-only
//! format on request for what brain cannot train - with a manifest beside
//! it.
//! [`DatasetStore`] keeps such datasets under the state root, each named by
//! its manifest's digest. [`replay_sample`] picks which earlier records are
//! replayed beside new ones. [`wire`] makes chat records straight from an
//! agent's recorded model calls, the request as sent and its reply
//! supervised, for episodes whose requests were captured on the wire.
//!
//! Record datasets (one subject per line, such as `timeline-v1`) are not
//! projected from experiences; what this crate decides for them is how they
//! are divided for evaluation: [`partition`] holds out a locked test and
//! lays out repeated grouped stratified cross-validation over the rest,
//! pinned by digest before anything trains. [`split`] adds the temporal and
//! leave-one-source-out splits and the leakage gates a split passes: no group
//! in two parts, a held-out source held out whole, nothing after a cutoff in
//! training, nothing fitted outside the training units, and
//! [`split::content_overlaps`] finds records of different parts that repeat
//! each other's content.
//! [`timeline_dataset`]
//! projects longitudinal episodes (kept by `splinter-store`) into
//! participant-safe `timeline-v1` records at a prediction point and writes
//! them, and the parts of a split, with manifests.

#![warn(missing_docs)]

pub mod audio_folder;
mod block_split;
pub mod calls;
pub mod conversation_pg;
mod corpus;
pub mod curation;
mod dataset;
mod exclusion;
pub mod export;
pub mod frozen;
pub mod holdout;
pub mod images;
pub mod load;
mod markers;
pub mod observed;
pub mod partition;
pub mod pii;
pub mod process;
mod projection;
mod record;
pub mod refine;
mod render;
mod replay;
pub mod request_log;
mod requests;
mod rewards;
mod sampled;
mod scrub;
pub mod session;
pub mod split;
mod store;
mod strip;
mod system_turn;
pub mod timeline_dataset;
pub mod timeline_store;
mod tool_errors;
mod trajectory;
mod unprojectable;
mod views;
pub mod wire;

use serde::{Deserialize, Serialize};
use splinter_core::annotation::Strength;
use splinter_core::dataset::DatasetId;
use splinter_core::experience::{ExperienceError, ExperienceId};
use splinter_store::decision::decide;
use splinter_store::experiences::StoreError;

pub use corpus::{Corpus, Entry};
pub use dataset::{
    dataset_line, manifest_path, named_tokenizers, write_dataset, Counts, Dataset, DatasetCheck,
    Format, Manifest, Unchecked, EXPORT_FORMAT,
};
pub use exclusion::Exclusion;
pub use markers::{has_human_turn, is_human_turn};
use projection::Provenance;
pub use projection::{BlockMeasure, FeedbackBalance, PairingPolicy, Projection, ProjectionReport};
pub use record::{
    PairSource, Record, RecordBody, RecordMetadata, RolloutIdentity, RolloutOutcome, Sampler, Side,
    SplitDraw, TeacherMessage, TrialSource,
};
pub use replay::{replay_sample, select_replay, ReplayPolicy};
pub use requests::native_record;
pub use rewards::{
    signals, AdvantageFloor, AdvantageKind, AdvantageNorm, GroupKind, GroupReport, Overlong,
    PartialCredit, RewardShape, TrialReport,
};
pub use sampled::{decode_ids, ProxyReason, SampledTurn, SampledTurns, TokenReport};
pub use store::{DatasetStore, StoredDataset};
pub use strip::{Fraction, Strip};
pub use tool_errors::mask_failed_actions;
pub use trajectory::{call_step, portable_record, scoped_call_id, NativeRecord};
pub use trajectory::{projection_refusal, session_dialogue};
pub use unprojectable::Unprojectable;
pub use views::{
    chars_as_tokens, cut_text, description, Control, Cpt, Critic, DecisionView, DenoiseView,
    DescriptionOf, Distill, Feedback, Measure, OutcomeView, PolicyGradient, Preference, Rehearsal,
    Retrieval, Sectioner, SftFinal, SftStep, TextBlock, Transition, VerifierView, Voice,
    DEFAULT_MAX_FAMILY_SHARE, DEFAULT_PER_TRANSITION_CAP, PAIRING_RULE,
};

/// The training objective a view's records serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    /// Supervised fine-tuning on chat records.
    Sft,
    /// A label predicted from an input. Rendered as SFT for now: the label
    /// is the supervised assistant turn, so brain's chat fine-tuning trains
    /// it, with no classification head.
    Classification,
    /// Preference optimisation on (chosen, rejected) pairs, by the pair loss
    /// a run names (DPO, IPO, SimPO, ORPO). Read as `dpo` too, the name a
    /// dataset built before the other losses records.
    #[serde(alias = "dpo")]
    Preference,
    /// KTO on judged completions: each one desirable or undesirable, no
    /// second completion needed.
    Feedback,
    /// Contrastive retrieval on (query, positive, negatives).
    Contrastive,
    /// A whole trajectory with a scalar reward.
    Reward,
    /// Reinforcement learning from rollouts: chat records that each carry the
    /// reward of the attempt they come from and its group, trained with a
    /// clipped policy gradient on the advantages the trainer computes.
    PolicyGradient,
    /// Continued pretraining on raw text.
    Cpt,
}

impl Objective {
    /// The line format this objective's records are written in: chat lines
    /// for SFT and classification (rendered as SFT), raw-text records for
    /// continued pretraining, preference
    /// pairs for preference optimisation, judged completions for KTO, and
    /// Splinter's own export format for the objectives
    /// whose records no trainer reads as a dataset file (contrastive
    /// triples, rewarded trajectories). Whether a backend trains a
    /// format is that backend's to say.
    #[must_use]
    pub fn line_format(self) -> Format {
        match self {
            Self::Sft | Self::Classification | Self::PolicyGradient => Format::GenericMessagesV2,
            Self::Cpt => Format::TextV1,
            Self::Preference => Format::GenericPreferenceV1,
            Self::Feedback => Format::GenericFeedbackV1,
            Self::Contrastive | Self::Reward => Format::SplinterExportV1,
        }
    }
}

/// Which of items of `sizes` to keep so that they hold at most `budget`
/// between them, evenly spread over the items: every item when they fit,
/// else the share of them the budget is of the total, taken at a steady
/// stride rather than from the front. The first item taken is kept even when
/// it alone is over the budget: a budget of something is never nothing.
pub(crate) fn spread(sizes: &[usize], budget: usize) -> Vec<bool> {
    let total: usize = sizes.iter().sum();
    if total <= budget {
        return vec![true; sizes.len()];
    }
    let share = budget as f64 / total as f64;
    let (mut owed, mut used) = (0.5f64, 0usize);
    let mut kept: Vec<bool> = sizes
        .iter()
        .map(|&size| {
            owed += share;
            let keep = owed >= 1.0 - 1e-9 && (used + size <= budget || used == 0);
            if keep {
                owed -= 1.0;
                used += size;
            }
            keep
        })
        .collect();
    if budget > 0 && !kept.contains(&true) {
        kept[sizes.len() / 2] = true;
    }
    kept
}

/// A projection of a corpus into training records for one objective.
pub trait View {
    /// The view's name, recorded in every record it yields.
    fn name(&self) -> &str;
    /// The objective its records serve.
    fn objective(&self) -> Objective;
    /// The records `corpus` yields, and what was left out.
    fn project(&self, corpus: &Corpus) -> Result<Projection, ViewError>;

    /// The empty projection [`View::project`] fills: this view's name and
    /// objective, under `strip` and `min_strength`. A view states its name
    /// and objective once, in [`View::name`] and [`View::objective`].
    fn projection(&self, strip: Option<Strip>, min_strength: Option<Strength>) -> Projection {
        Projection::new(self.name(), self.objective(), strip, min_strength)
    }
}

/// Requires `entry` to be decided pass at `min_strength` or stronger.
fn require_pass(entry: &Entry, min_strength: Strength) -> Result<(), Exclusion> {
    let decision = decide(&entry.notes).ok_or(Exclusion::Undecided)?;
    if !decision.passed {
        return Err(Exclusion::Failed);
    }
    if decision.strength < min_strength {
        return Err(Exclusion::TooWeak);
    }
    Ok(())
}

/// Why a view or the dataset writer failed.
#[derive(Debug, thiserror::Error)]
pub enum ViewError {
    /// An annotation passed with an experience is about another one.
    #[error("an annotation of {annotation_of} was passed with experience {experience}")]
    ForeignAnnotation {
        /// The experience being added.
        experience: ExperienceId,
        /// The experience the annotation is about.
        annotation_of: ExperienceId,
    },
    /// A recorded model call cannot be made a training record.
    #[error("a recorded model call cannot be a record: {0}")]
    Call(String),
    /// An experience was added to a corpus twice.
    #[error("experience {0} is already in the corpus")]
    DuplicateExperience(ExperienceId),
    /// The experience's id cannot be computed.
    #[error(transparent)]
    Experience(#[from] ExperienceError),
    /// The experience or source store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// A view parameter is out of range.
    #[error("invalid view parameter {name}: {reason}")]
    Parameter {
        /// The parameter.
        name: &'static str,
        /// Why it is refused.
        reason: String,
    },
    /// No dataset is stored under this id.
    #[error("no dataset {0} in the store")]
    UnknownDataset(DatasetId),
    /// There are no records to write; a dataset that trains on nothing is
    /// a producer bug, not a dataset.
    #[error("no records to write (left out: {excluded})")]
    Empty {
        /// What the projection left out and why, as `reason: count` pairs.
        excluded: String,
    },
    /// A record does not have the shape its projection's objective needs.
    #[error("record {index} is a {shape} record, which does not serve objective {objective:?}")]
    Shape {
        /// The record's index.
        index: usize,
        /// Its shape.
        shape: &'static str,
        /// The projection's objective.
        objective: Objective,
    },
    /// A record or manifest cannot be serialized.
    #[error("cannot serialize a record: {0}")]
    Serialize(#[from] serde_json::Error),
    /// A dataset too small to hold a record out.
    #[error(
        "{path} holds {records} record(s); scoring needs at least {} so one can be held out",
        crate::holdout::MIN_SAMPLES
    )]
    TooFewRecords {
        /// The dataset file.
        path: std::path::PathBuf,
        /// Records in it.
        records: usize,
    },
    /// A dataset line the split cannot read: it is not a JSON object, or the
    /// side it fixes (`metadata.split`) is neither `train` nor `held_out`.
    /// Placing it as a free sample would let a typo decide what is trained on
    /// and what is scored.
    #[error("record at line {line} cannot be split: {reason}")]
    MalformedRecord {
        /// The record's position among the non-blank lines, counted from 1.
        line: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// No whole group can be held out: the records come from too few
    /// independent source texts, and dividing one would train on a print of
    /// what is scored.
    #[error(
        "{records} record(s) come from {groups} independent source text(s) and none can be held out whole; \
         a held-out measurement needs at least two, so add sources"
    )]
    NoGroupToHoldOut {
        /// Records in the dataset.
        records: usize,
        /// The distinct groups they fall in; an ungrouped record is its own.
        groups: usize,
    },
    /// The dataset's validator refused it.
    #[error("{path} is refused by the dataset validator: {reason}")]
    Invalid {
        /// The dataset file.
        path: std::path::PathBuf,
        /// The validator's error.
        reason: String,
    },
    /// A split or a dataset about to be written fails a leakage gate.
    #[error(transparent)]
    Leakage(#[from] split::LeakageError),
    /// The records name two tokenizers: the attempts were encoded by two
    /// models' servers, and one dataset holds the attempts of one.
    #[error(
        "the records name two tokenizers, {first} and {second}: the attempts of one dataset are \
         encoded by one tokenizer, so build one dataset per policy"
    )]
    MixedTokenizerDigest {
        /// The tokenizer the first record names.
        first: String,
        /// Another tokenizer a later record names.
        second: String,
    },
    /// A file operation failed.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: std::path::PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
}

#[cfg(test)]
mod thinning_tests;
