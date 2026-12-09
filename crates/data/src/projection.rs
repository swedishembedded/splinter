// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! What a view yields: its records, what it left out, and what it states
//! about how the records were made ([`ProjectionReport`]), with the
//! operations every caller applies to the records before they are written
//! (a system prompt, thinning, a block bound, a seeded split draw).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use splinter_core::annotation::Strength;
use splinter_core::digest::Digest;
use splinter_core::experience::ExperienceId;
use splinter_core::prompt::SYSTEM_PROMPT;

use crate::rewards::{AdvantageKind, GroupReport, Overlong, PartialCredit};
use crate::{
    curation, holdout, render, session, spread, system_turn, Exclusion, Objective, Record,
    RecordBody, RecordMetadata, SplitDraw, Strip, TokenReport, ViewError,
};

/// A view's output: its records and what it left out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Projection {
    /// The view's name.
    pub view: String,
    /// The objective its records serve.
    pub objective: Objective,
    /// The records, in the corpus's order.
    pub records: Vec<Record>,
    /// Candidates left out, by reason.
    pub excluded: BTreeMap<Exclusion, usize>,
    /// What the view applied in making the records, and what it found: what
    /// the dataset's manifest records of the projection.
    #[serde(flatten)]
    pub report: ProjectionReport,
    /// How [`Projection::within_block`] / [`Projection::split_over_block`]
    /// measured the records, when the caller bounded them; `None` when it did
    /// not. Set by the caller that supplied the measure, so a build reports
    /// whether the bound is the trainer's own count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_measure: Option<BlockMeasure>,
    /// How a packed policy-gradient view wrote each session (merged, or one
    /// record per action and why); empty for any other view.
    #[serde(default, skip_serializing_if = "session::SessionReport::is_empty")]
    pub sessions: session::SessionReport,
}

/// What a projection states about how its records were made: the policies
/// its view applied and what it found applying them. A dataset's
/// [`Manifest`](crate::Manifest) records it as it is, each field under its own key, so a new
/// fact about a projection is one field here.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectionReport {
    /// The strip policy it applied; `None` for a view with no student
    /// input.
    pub strip: Option<Strip>,
    /// The minimum decision strength it required; `None` for a view that
    /// reads no verdict.
    pub min_strength: Option<Strength>,
    /// The groups of attempts a policy-gradient view compared, with the
    /// reward of each attempt and whether it was written; empty for any
    /// other view.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<GroupReport>,
    /// How the records' rewards become advantages, for records that carry a
    /// reward and a group: the normalisation the trainer is asked for
    /// ([`AdvantageKind::norm`]). `None` for a view that writes no reward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advantage: Option<AdvantageKind>,
    /// How many rewarded actions carry the tokens the policy sampled, and why
    /// the others are trained against brain's start-of-run proxy; empty for a
    /// view that attaches none.
    #[serde(default, skip_serializing_if = "TokenReport::is_empty")]
    pub tokens: TokenReport,
    /// The system prompt every conversation opens with when it is not the
    /// default ([`SYSTEM_PROMPT`]): a person's, for a policy trained to be
    /// them. A dataset records it, so what a model was trained under is
    /// what it is asked under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Whether each record holds a whole trajectory with several supervised
    /// turns ([`SftStep::packed`](crate::SftStep::packed)), which training must keep as one sequence;
    /// a manifest written before this existed is not packed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub packed: bool,
    /// Whether every record comes from an experience an independent verdict
    /// passed (an [`SftStep`](crate::SftStep) whose control is `OutcomeVerified`); without it
    /// an action labelled good is admitted from an unverified or failed
    /// experience.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub outcome_verified_only: bool,
    /// The terms the records' data came under, combined over their sources
    /// ([`splinter_core::terms::combine_stated`]: the most restrictive of each
    /// axis); `None` when no source stated any, which consumers treat as
    /// unknown. Set by whoever resolved the sources, never by a view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terms: Option<splinter_core::terms::Terms>,
    /// The curation policy the view applied to its demonstrations
    /// ([`curation`]); what it left out is counted with the exclusions.
    /// `None` when it applied none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curation: Option<curation::Curation>,
    /// How the view curated the passes of each task
    /// ([`curation::PassCuration`]); `None` when it curated none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_curation: Option<curation::PassCuration>,
    /// DAPO's over-length penalty the records' rewards carry, with its
    /// thresholds ([`Overlong`]); `None` when they carry none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlong: Option<Overlong>,
    /// The partial credit the records' failed attempts earned above their
    /// tasks' naive floors, under `shaped-partial` ([`PartialCredit`]); `None`
    /// under any other reward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_credit: Option<PartialCredit>,
    /// How a preference view chose its pairs, the seed and the pairs from
    /// each source ([`PairingPolicy`]); `None` for any other view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing: Option<PairingPolicy>,
    /// The classes of a feedback view's records and their weights
    /// ([`FeedbackBalance`]); `None` for any other view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feedback: Option<FeedbackBalance>,
}

/// How a preference dataset's pairs were chosen, as its manifest records it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairingPolicy {
    /// The rule: [`PAIRING_RULE`](crate::PAIRING_RULE).
    pub rule: String,
    /// The most pairs of one group (or one repaired task); `None` for every
    /// pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_group: Option<usize>,
    /// The seed the pairs of a bounded group are chosen by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Pairs from recorded preferences.
    pub recorded: usize,
    /// Pairs from grouped attempts.
    pub attempts: usize,
    /// Pairs from repairs.
    pub repairs: usize,
}

/// The two classes of a feedback dataset and the weight of each, as its
/// manifest records them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedbackBalance {
    /// Desirable examples: verified passes.
    pub desirable: usize,
    /// Undesirable examples: verified fails.
    pub undesirable: usize,
    /// The weight of a desirable example's term.
    pub desirable_weight: f64,
    /// The weight of an undesirable example's term.
    pub undesirable_weight: f64,
}

impl FeedbackBalance {
    /// `desirable` and `undesirable` examples, the smaller class weighed up
    /// so both weigh the same in all; one when a class is empty.
    #[must_use]
    pub fn of(desirable: usize, undesirable: usize) -> Self {
        let ratio = |more: usize, fewer: usize| {
            if fewer == 0 || more <= fewer {
                1.0
            } else {
                more as f64 / fewer as f64
            }
        };
        Self {
            desirable,
            undesirable,
            desirable_weight: ratio(undesirable, desirable),
            undesirable_weight: ratio(desirable, undesirable),
        }
    }
}

/// What a record's size was counted by when a projection was bounded to a
/// training block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockMeasure {
    /// The trainer's own count: the dataset line the record is written as,
    /// read and encoded by the training backend's chat reader. A record
    /// fitting the bound by it is not refused by the trainer's length check.
    Trainer {
        /// The checkpoint whose tokenizer, chat template and image
        /// preprocessing counted the records: the base the training starts
        /// from.
        #[serde(default)]
        base: std::path::PathBuf,
        /// The first reason the trainer refused a record, if it refused any:
        /// every such record was left out ([`Exclusion::TrainerRefused`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_refusal: Option<String>,
    },
    /// The record's JSON text through a tokenizer (else a character ratio)
    /// plus image rows: a floor on the trainer's count, which also counts the
    /// chat template's markup. A record fitting the bound by it can still be
    /// refused by the trainer.
    Floor {
        /// Why the trainer's count was not used.
        reason: String,
    },
}

impl Projection {
    /// An empty projection of `view`, for a producer outside this crate that
    /// builds its records itself.
    #[must_use]
    pub fn new(
        view: &str,
        objective: Objective,
        strip: Option<Strip>,
        min_strength: Option<Strength>,
    ) -> Self {
        Self {
            view: view.into(),
            objective,
            records: Vec::new(),
            excluded: BTreeMap::new(),
            report: ProjectionReport {
                strip,
                min_strength,
                ..ProjectionReport::default()
            },
            block_measure: None,
            sessions: session::SessionReport::default(),
        }
    }

    /// The same projection with `prompt` as the first turn of every
    /// conversation in place of the default - inserted where a conversation
    /// has no system turn - and recorded as the prompt the projection trains
    /// under.
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: &str) -> Self {
        for record in &mut self.records {
            let messages = match &mut record.body {
                RecordBody::Chat { messages, .. } | RecordBody::Rewarded { messages, .. } => {
                    Some(messages)
                }
                RecordBody::Preference { prompt, .. } | RecordBody::Feedback { prompt, .. } => {
                    Some(prompt)
                }
                _ => None,
            };
            let Some(messages) = messages else { continue };
            let changed = match messages.first_mut().filter(|m| m.role == "system") {
                Some(first) if first.content == prompt => false,
                Some(first) => {
                    first.content = prompt.to_string();
                    true
                }
                None => {
                    messages.insert(0, render::message("system", prompt, false));
                    true
                }
            };
            // The sampled ids are of the prompt the policy was sent: a
            // replaced one leaves them describing text the record no longer
            // holds, so they go, counted.
            if let RecordBody::Chat {
                outcome: Some(outcome),
                ..
            } = &mut record.body
            {
                if changed {
                    if let Some(sampled) = outcome.sampled.take() {
                        let traced = sampled.turns.iter().flatten().count();
                        self.report.tokens.exact = self.report.tokens.exact.saturating_sub(traced);
                        *self
                            .report
                            .tokens
                            .proxy
                            .entry(crate::sampled::ProxyReason::PromptReplaced)
                            .or_insert(0) += traced;
                    }
                }
            }
        }
        self.report.system_prompt = Some(prompt.to_string());
        self
    }

    /// The same projection with the system prompt its records open with
    /// recorded as the prompt it trains under, when it has none recorded and
    /// they all open with the same prompt that is not the default: a dataset
    /// of runs made under the coding-agent prompt says so, and a model trained
    /// on it is asked under it. Refused when its records open with different
    /// prompts, which only [`Projection::with_system_prompt`] can settle: a
    /// model cannot be trained to answer under two.
    pub fn settled_system_prompt(mut self) -> Result<Self, ViewError> {
        if self.report.system_prompt.is_some() {
            return Ok(self);
        }
        let mut opening: Vec<&str> = Vec::new();
        for record in &self.records {
            let messages = match &record.body {
                RecordBody::Chat { messages, .. } | RecordBody::Rewarded { messages, .. } => {
                    messages
                }
                RecordBody::Preference { prompt, .. } | RecordBody::Feedback { prompt, .. } => {
                    prompt
                }
                _ => continue,
            };
            if let Some(first) = messages.first().filter(|m| m.role == "system") {
                if !opening.contains(&first.content.as_str()) {
                    opening.push(&first.content);
                }
            }
        }
        match opening[..] {
            [] => Ok(self),
            [only] => {
                if only != SYSTEM_PROMPT {
                    self.report.system_prompt = Some(only.to_string());
                }
                Ok(self)
            }
            _ => Err(ViewError::Parameter {
                name: "system prompt",
                reason: format!(
                    "the records open with {} different system prompts (the runs were made under \
                     different ones); pass a system prompt to write them all under one",
                    opening.len()
                ),
            }),
        }
    }

    /// The same projection thinned to at most `limit` records, kept evenly
    /// spread over it - the first and the last among them - and the rest
    /// counted as [`Exclusion::OverLimit`].
    #[must_use]
    pub fn thinned_to(mut self, limit: usize) -> Self {
        let total = self.records.len();
        if limit >= total {
            return self;
        }
        let kept: std::collections::BTreeSet<usize> = match limit {
            0 => std::collections::BTreeSet::new(),
            1 => std::iter::once(0).collect(),
            _ => (0..limit).map(|i| i * (total - 1) / (limit - 1)).collect(),
        };
        let records = std::mem::take(&mut self.records);
        self.records = records
            .into_iter()
            .enumerate()
            .filter_map(|(n, record)| kept.contains(&n).then_some(record))
            .collect();
        *self.excluded.entry(Exclusion::OverLimit).or_insert(0) += total - self.records.len();
        self
    }

    /// The same projection thinned to at most `budget` tokens as `size`
    /// counts them, kept evenly spread over it: a budget reaches the whole
    /// of what the view projects rather than its first part. The records dropped are counted
    /// as [`Exclusion::OverLimit`].
    #[must_use]
    pub fn thinned_to_tokens(mut self, budget: usize, size: &dyn Fn(&Record) -> usize) -> Self {
        let sizes: Vec<usize> = self.records.iter().map(size).collect();
        let kept = spread(&sizes, budget);
        let total = self.records.len();
        let records = std::mem::take(&mut self.records);
        self.records = records
            .into_iter()
            .zip(kept)
            .filter_map(|(record, keep)| keep.then_some(record))
            .collect();
        *self.excluded.entry(Exclusion::OverLimit).or_insert(0) += total - self.records.len();
        self
    }

    /// The same projection without the records longer than `max_block`
    /// tokens as `size` counts them, which the trainer would refuse mid-run;
    /// they are counted as [`Exclusion::OverBlock`]. `size` sees the record
    /// as it stands, so a system prompt set before this call is counted; a
    /// bound set to a trainer's limit needs the trainer's own count as
    /// `size` ([`BlockMeasure::Trainer`]), not a floor on it.
    #[must_use]
    pub fn within_block(mut self, max_block: usize, size: &dyn Fn(&Record) -> usize) -> Self {
        let total = self.records.len();
        self.records.retain(|record| size(record) <= max_block);
        let dropped = total - self.records.len();
        if dropped > 0 {
            *self.excluded.entry(Exclusion::OverBlock).or_insert(0) += dropped;
        }
        self
    }

    /// The same projection with every record drawn by `seed` in the stratum
    /// `stratum_of` gives it (`metadata.split_draw`), so that the holdout rule
    /// splits it by seed and stratum ([`holdout`]) and its manifest records
    /// how ([`holdout::SplitPolicy`]).
    #[must_use]
    pub fn drawn_by(mut self, seed: u64, stratum_of: &dyn Fn(&Record) -> Option<String>) -> Self {
        for record in &mut self.records {
            record.metadata.split_draw = Some(SplitDraw {
                seed,
                stratum: stratum_of(record),
            });
        }
        self
    }

    /// How the records' split is drawn, when they carry a draw: the seed of
    /// the first that does, and the records of each stratum.
    #[must_use]
    pub fn split_policy(&self) -> Option<holdout::SplitPolicy> {
        let seed = self
            .records
            .iter()
            .find_map(|r| r.metadata.split_draw.as_ref())?
            .seed;
        let mut strata = BTreeMap::new();
        for draw in self
            .records
            .iter()
            .filter_map(|r| r.metadata.split_draw.as_ref())
        {
            let name = draw.stratum.as_deref().unwrap_or(holdout::NO_STRATUM);
            *strata.entry(name.to_string()).or_insert(0) += 1;
        }
        Some(holdout::SplitPolicy {
            rule: holdout::SEEDED_STRATIFIED.into(),
            seed,
            strata,
        })
    }

    /// Candidates excluded for `reason`.
    #[must_use]
    pub fn count(&self, reason: Exclusion) -> usize {
        self.excluded.get(&reason).copied().unwrap_or(0)
    }

    pub(crate) fn exclude(&mut self, reason: Exclusion) {
        *self.excluded.entry(reason).or_insert(0) += 1;
    }

    /// Counts `count` candidates left out for `reason` before the view saw
    /// them ([`Corpus::withhold_human_context`](crate::Corpus::withhold_human_context)).
    #[must_use]
    pub fn with_excluded(mut self, reason: Exclusion, count: usize) -> Self {
        if count > 0 {
            *self.excluded.entry(reason).or_insert(0) += count;
        }
        self
    }

    /// Adds a record with this projection's view and objective, a
    /// conversation starting with the system turn (see
    /// [`system_turn::under_system_prompt`]).
    pub(crate) fn push(&mut self, body: RecordBody, provenance: Provenance) {
        self.records.push(Record {
            body: system_turn::under_system_prompt(body),
            metadata: RecordMetadata {
                trial: None,
                experiences: provenance.experiences,
                task: provenance.task,
                sources: provenance.sources,
                group: None,
                split: None,
                split_draw: None,
                view: self.view.clone(),
                objective: self.objective,
            },
        });
    }

    /// Records `outcome`: its record, or its exclusion.
    pub(crate) fn take(&mut self, outcome: Result<(RecordBody, Provenance), Exclusion>) {
        match outcome {
            Ok((body, provenance)) => self.push(body, provenance),
            Err(reason) => self.exclude(reason),
        }
    }
}

/// Where a record came from, before the view names itself on it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Provenance {
    pub(crate) experiences: Vec<ExperienceId>,
    pub(crate) task: Option<Digest>,
    pub(crate) sources: Vec<Digest>,
}

impl Provenance {
    pub(crate) fn of(experiences: Vec<ExperienceId>) -> Self {
        Self {
            experiences,
            ..Self::default()
        }
    }
}
