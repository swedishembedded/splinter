// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-set curation that projects
// verified agent experience into supervised datasets, for its clients. If
// your team needs expertise in dataset curation for fine-tuning, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What one `dataset build` asks for: the experience sets, the view with
//! exactly the options it reads ([`ViewOptions`]), and what is done with the
//! records any view writes ([`OutputOptions`]). An option a view would not
//! read cannot be stated for it.

use std::path::PathBuf;

use splinter_core::annotation::Strength;
use splinter_core::chat::LossWeight;
use splinter_core::model_ref::ModelRef;
use splinter_data::curation::{HistoryCuration, PassCuration};
use splinter_data::{Control, Strip};
use splinter_store::experiences::SetId;

use super::{RewardOptions, ViewName, DEFAULT_MIN_STRENGTH};
use crate::describe::DescribeRequest;

/// One `dataset build`.
#[derive(Clone, Debug)]
pub struct BuildRequest {
    /// The experience sets, by id.
    pub sets: Vec<SetId>,
    /// The view, with its options.
    pub view: ViewOptions,
    /// What is done with the records the view writes.
    pub output: OutputOptions,
}

impl BuildRequest {
    /// A build of `sets` through `view`, its records written as projected
    /// ([`OutputOptions::default`]).
    #[must_use]
    pub fn new(sets: Vec<SetId>, view: ViewOptions) -> Self {
        Self {
            sets,
            view,
            output: OutputOptions::default(),
        }
    }
}

/// What is done with the records of any view. The default writes them as
/// projected: the default system prompt, nothing exported, thinned or
/// bounded, the split seed derived from the experiences, the policy as the
/// base.
#[derive(Clone, Debug, Default)]
pub struct OutputOptions {
    /// The system prompt every conversation opens with, in place of the
    /// default: a person's, for a policy to be trained as them. `None` keeps
    /// the default.
    pub system_prompt: Option<String>,
    /// Write an objective brain cannot train in the export format.
    pub export_only: bool,
    /// The most records, kept evenly spread over the projection
    /// ([`splinter_data::Projection::thinned_to`]); `None` keeps every one.
    pub limit: Option<usize>,
    /// The longest record the training that reads the dataset fits; `None`
    /// keeps every record.
    pub block: Option<BlockBound>,
    /// The seed the held-out and monitoring sets of the dataset are drawn by
    /// (every record carries it, with its stratum: `splinter_data::holdout`).
    /// `None` derives it from the experiences the records come from, so a
    /// dataset built again from the same experiences is split the same; the
    /// manifest records it either way.
    pub split_seed: Option<u64>,
    /// The model the training that reads the dataset starts from (`train
    /// --from`): its trainer reads every record (brain's check, through the
    /// service), a record it refuses is left out
    /// ([`splinter_data::Exclusion::TrainerRefused`]), and its tokenizer,
    /// chat template and vision configuration count the records of a
    /// [`Self::block`] bound; named, the build is refused when no brain
    /// service can be asked. `None` is the policy, which is also `train`'s
    /// default, and is checked only under a block bound, where the service
    /// can be asked.
    pub base: Option<ModelRef>,
}

/// The longest record, in tokens, the training that reads the dataset fits
/// ([`splinter_data::Projection::within_block`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockBound {
    /// The longest record, in tokens.
    pub max_tokens: usize,
    /// A longer chat record is split into consecutive windows that each fit
    /// ([`splinter_data::Projection::split_over_block`]): every window
    /// repeats the instruction and keeps each supervised turn exactly once.
    /// Otherwise it is left out and counted as
    /// [`splinter_data::Exclusion::OverBlock`] instead of being refused in
    /// the middle of a run.
    pub split: bool,
}

impl BlockBound {
    /// A bound of `max_tokens` that leaves a longer record out.
    #[must_use]
    pub fn leaving_out(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            split: false,
        }
    }
}

/// A view and exactly the options it reads.
#[derive(Clone, Debug)]
pub enum ViewOptions {
    /// A passed experience's instruction and final answer.
    SftFinal(GradedOptions),
    /// Each action of a trajectory, in the context before it.
    SftStep(SftStepOptions),
    /// A task and candidate answer, and a verified critique of it.
    Critic(GradedOptions),
    /// A prompt and two continuations of it, the first preferred.
    Preference(PreferenceOptions),
    /// A verified attempt's continuation of its prompt, desirable when it
    /// passed: KTO.
    Feedback(FeedbackOptions),
    /// A task and candidate answer, and `pass` or `fail`.
    Verifier(GradedOptions),
    /// The passing action where a passing and a failed attempt part.
    Decision(GradedOptions),
    /// An instruction and the source span it is grounded in.
    Retrieval(GradedOptions),
    /// A whole trajectory and its derived reward.
    Outcome(GradedOptions),
    /// A denoise task's corrupted passage and its original, the student
    /// shown what the strip keeps; it reads no verdict.
    Denoise(Strip),
    /// The raw text of source parts.
    Cpt,
    /// The writer's own text as the answer.
    Voice(VoiceOptions),
    /// A model's own answers as given, unless a verifier decided one wrong.
    Rehearsal,
    /// Each action of every graded attempt, with the attempt's advantage.
    PolicyGradient(PolicyGradientOptions),
    /// The student's own conversation of every attempt, with a teacher
    /// context built from what the verifier knows.
    SelfDistill(AttemptOptions),
    /// What the environment answered each action of every attempt.
    Transition(TransitionOptions),
}

impl ViewOptions {
    /// The view's name.
    #[must_use]
    pub fn name(&self) -> ViewName {
        match self {
            Self::SftFinal(_) => ViewName::SftFinal,
            Self::SftStep(_) => ViewName::SftStep,
            Self::Critic(_) => ViewName::Critic,
            Self::Preference(_) => ViewName::Preference,
            Self::Feedback(_) => ViewName::Feedback,
            Self::Verifier(_) => ViewName::Verifier,
            Self::Decision(_) => ViewName::Decision,
            Self::Retrieval(_) => ViewName::Retrieval,
            Self::Outcome(_) => ViewName::Outcome,
            Self::Denoise(_) => ViewName::Denoise,
            Self::Cpt => ViewName::Cpt,
            Self::Voice(_) => ViewName::Voice,
            Self::Rehearsal => ViewName::Rehearsal,
            Self::PolicyGradient(_) => ViewName::PolicyGradient,
            Self::SelfDistill(_) => ViewName::SelfDistill,
            Self::Transition(_) => ViewName::Transition,
        }
    }

    /// The view `name` with every option at its default.
    #[must_use]
    pub fn default_of(name: ViewName) -> Self {
        match name {
            ViewName::SftFinal => Self::SftFinal(GradedOptions::default()),
            ViewName::SftStep => Self::SftStep(SftStepOptions::default()),
            ViewName::Critic => Self::Critic(GradedOptions::default()),
            ViewName::Preference => Self::Preference(PreferenceOptions::default()),
            ViewName::Feedback => Self::Feedback(FeedbackOptions::default()),
            ViewName::Verifier => Self::Verifier(GradedOptions::default()),
            ViewName::Decision => Self::Decision(GradedOptions::default()),
            ViewName::Retrieval => Self::Retrieval(GradedOptions::default()),
            ViewName::Outcome => Self::Outcome(GradedOptions::default()),
            ViewName::Denoise => Self::Denoise(Strip::default()),
            ViewName::Cpt => Self::Cpt,
            ViewName::Voice => Self::Voice(VoiceOptions::default()),
            ViewName::Rehearsal => Self::Rehearsal,
            ViewName::PolicyGradient => Self::PolicyGradient(PolicyGradientOptions::default()),
            ViewName::SelfDistill => Self::SelfDistill(AttemptOptions::default()),
            ViewName::Transition => Self::Transition(TransitionOptions::default()),
        }
    }

    /// The practice material the view's rewards read: none for a view that
    /// rewards no attempt.
    #[must_use]
    pub fn practice(&self) -> &[PathBuf] {
        match self {
            Self::PolicyGradient(options) => &options.attempts.rewards.practice,
            Self::SelfDistill(attempts) => &attempts.rewards.practice,
            _ => &[],
        }
    }
}

/// What a view that reads verdicts shows the student, and the weakest
/// verdict it counts. The default strips every privileged item and counts
/// [`DEFAULT_MIN_STRENGTH`].
#[derive(Clone, Debug, PartialEq)]
pub struct GradedOptions {
    /// What the student sees.
    pub strip: Strip,
    /// The weakest decision counted.
    pub min_strength: Strength,
}

impl Default for GradedOptions {
    fn default() -> Self {
        Self {
            strip: Strip::default(),
            min_strength: DEFAULT_MIN_STRENGTH,
        }
    }
}

impl GradedOptions {
    /// The default strip, counting decisions at `min_strength` or stronger.
    #[must_use]
    pub fn at_least(min_strength: Strength) -> Self {
        Self {
            min_strength,
            ..Self::default()
        }
    }
}

/// The curation filters of a view that renders agent runs action by action:
/// which conversations and which actions it keeps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunFilters {
    /// Keep only the actions whose tool calls are all named here, plus
    /// every action that calls no tool (the final answer); the rest become
    /// context and are counted as `ActionNotWanted`. Empty keeps every
    /// action.
    pub only_actions: Vec<String>,
    /// Keep only the harness conversations answered by one of these model
    /// roles; every other experience is counted as `RoleNotWanted`. Empty
    /// keeps every conversation.
    pub roles: Vec<String>,
}

/// The sft-step view's options.
#[derive(Clone, Debug, Default)]
pub struct SftStepOptions {
    /// What the student sees and the weakest verdict counted.
    pub graded: GradedOptions,
    /// Which conversations and actions are kept.
    pub filters: RunFilters,
    /// Read a trajectory exported as one agent step as one tool call per
    /// turn ([`splinter_data::SftStep::serialise_calls`]).
    pub serialise_calls: bool,
    /// One record per trajectory with every admitted action supervised
    /// ([`splinter_data::SftStep::packed`]), not one record per action.
    pub pack: bool,
    /// A negative control to build instead of the verified dataset.
    pub control: Control,
    /// The training base reads images, so a harness conversation whose model
    /// was shown some is built from the requests it was sent, pictures in
    /// the turns that carried them ([`splinter_data::SftStep::images`]).
    /// Without it such a conversation is counted as `ShownImages`.
    pub images: bool,
    /// What becomes of an action that reads the repository's history or
    /// git's raw storage (`splinter_data::curation`): by default it is not
    /// supervised.
    pub history: HistoryCuration,
    /// How the passes of each task are curated ([`PassCuration`]): without a
    /// final answer left out, the same tool calls kept once, at most a
    /// number per task. The default curates none.
    pub pass_curation: PassCuration,
}

/// The preference view's options.
#[derive(Clone, Debug, Default)]
pub struct PreferenceOptions {
    /// What the student sees and the weakest verdict counted.
    pub graded: GradedOptions,
    /// Keep only the harness conversations answered by one of these model
    /// roles; empty keeps every one.
    pub roles: Vec<String>,
    /// Read a trajectory exported as one agent step as one call per turn.
    pub serialise_calls: bool,
    /// What becomes of a pair whose continuation reads the repository's
    /// history.
    pub history: HistoryCuration,
    /// The most pairs of one group of attempts (one task version by one
    /// policy) or one repaired task; `None` is
    /// [`super::DEFAULT_PAIRS_PER_GROUP`].
    pub pairs_per_group: Option<usize>,
    /// The seed the pairs of a group are chosen by; `None` derives it from
    /// the experiences, so building again from them pairs the same.
    pub pair_seed: Option<u64>,
}

/// The feedback view's options.
#[derive(Clone, Debug, Default)]
pub struct FeedbackOptions {
    /// What the student sees and the weakest verdict counted.
    pub graded: GradedOptions,
    /// Keep only the harness conversations answered by one of these model
    /// roles; empty keeps every one.
    pub roles: Vec<String>,
    /// Read a trajectory exported as one agent step as one call per turn.
    pub serialise_calls: bool,
    /// What becomes of a completion that reads the repository's history.
    pub history: HistoryCuration,
}

/// What the views that weigh every graded attempt (policy-gradient and
/// self-distill) read of the attempts: the self-distill view's options, and
/// the policy-gradient view's beside its own two.
#[derive(Clone, Debug, Default)]
pub struct AttemptOptions {
    /// What the student sees and the weakest verdict counted.
    pub graded: GradedOptions,
    /// Which conversations and actions are kept.
    pub filters: RunFilters,
    /// Read a trajectory exported as one agent step as one tool call per
    /// turn ([`splinter_data::SftStep::serialise_calls`]).
    pub serialise_calls: bool,
    /// How an attempt is rewarded and its advantage read.
    pub rewards: RewardOptions,
    /// Build a conversation whose model was shown images from the requests
    /// it was sent, pictures included; without it such a conversation is
    /// counted as `ShownImages`.
    pub images: bool,
}

/// The policy-gradient view's options.
#[derive(Clone, Debug, Default)]
pub struct PolicyGradientOptions {
    /// What it reads of the attempts.
    pub attempts: AttemptOptions,
    /// Distil the groups whose attempts all failed alike (the cliff, where
    /// GRPO's advantage is zero) with a teacher context, and keep the scalar
    /// advantage for the other groups. The self-distill view distils every
    /// attempt.
    pub cliff_distill: bool,
    /// One record per conversation with every action supervised, not one
    /// record per action.
    pub pack: bool,
}

/// The transition view's options: it reads no verdict, every attempt is a
/// source.
#[derive(Clone, Debug, Default)]
pub struct TransitionOptions {
    /// Which conversations and actions are kept.
    pub filters: RunFilters,
    /// Read a trajectory exported as one agent step as one tool call per
    /// turn ([`splinter_data::SftStep::serialise_calls`]).
    pub serialise_calls: bool,
    /// The loss weight written on every supervised observation
    /// ([`splinter_data::Transition::loss_weight`]); `None` is the trainer's
    /// default weight.
    pub loss_weight: Option<LossWeight>,
    /// The most times one transition (task, call, observation) is supervised;
    /// `None` is [`splinter_data::DEFAULT_PER_TRANSITION_CAP`].
    pub per_transition_cap: Option<usize>,
    /// The negative control: the supervised observations' texts permuted
    /// across the dataset by this seed, none kept in place.
    pub shuffle_seed: Option<u64>,
}

/// The voice view's options: how the writer's own text is written into
/// records. It reads no verdict and shows no task.
#[derive(Clone, Debug, Default)]
pub struct VoiceOptions {
    /// Who the writer is: the requests are written as theirs and half the
    /// records are asked under their persona prompt, half under the line
    /// that says who the model is. Excludes
    /// [`OutputOptions::system_prompt`], which would replace both. `None`
    /// writes requests with no writer named, under the system prompt asked
    /// for or the default.
    pub writer: Option<String>,
    /// The most tokens of the writer's text, kept evenly spread over it
    /// ([`splinter_data::Projection::thinned_to_tokens`]); `None` keeps all
    /// of it.
    pub token_budget: Option<usize>,
    /// The most of the tokens one family (the prints of one text, or one
    /// work) may supply; `None` is [`super::DEFAULT_MAX_FAMILY_SHARE`].
    pub max_family_share: Option<f64>,
    /// Ask each passage by what a model says it is about
    /// ([`crate::describe`]) instead of by its heading and opening; a
    /// passage that gets no admitted description keeps the latter. `None`
    /// asks every passage by its heading and opening.
    pub describe: Option<DescribeRequest>,
}
