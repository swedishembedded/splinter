// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reinforcement learning from the verified
// rewards of agent rollouts for its clients. If your team needs expertise in
// training agents against verifiers that do not trust them, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The policy-gradient view: every action of every graded attempt, weighted by
//! how much better the attempt did than the others at the same task.
//!
//! Where [`SftStep`](super::SftStep) imitates the actions of verified work,
//! this view keeps the failures too, and tells the trainer how each attempt
//! did:
//!
//! * An attempt is a trial of the verifier ([`splinter_core::harness`]): its
//!   conversations are one rollout. The verdict the bench ingestion records on
//!   each experience names the trial, the task (id and version), the model
//!   that ran it and the metrics the verifier measured. An experience whose
//!   verdict names no trial or task, or only one of the two, cannot be placed
//!   in a group and is counted as [`Exclusion::NoRollout`]; one with no
//!   decision, or one decided below the minimum strength, as
//!   [`Exclusion::Undecided`] or [`Exclusion::TooWeak`]; one that broke a
//!   constraint (the exposure audit's) as [`Exclusion::Failed`], never a
//!   member of a group. Preference and feedback name attempts by the same
//!   rule (`attempts::identify`).
//! * The attempt's reward is [`RewardShape::reward`]: a pass earns `1.0`, a
//!   failure what the configured metrics earn below the ceiling (or, under
//!   `shaped-partial`, its credit above its task's naive floor), either less
//!   DAPO's over-length penalty when one is set ([`crate::Overlong`]), from the
//!   completion tokens the attempt recorded.
//! * A group is the trials of one task version made by one policy (the model
//!   recorded on the verdict). Each trial counts once, however many
//!   conversations (roles) it had. A group of one trial, or whose trials all
//!   earned the same, says nothing: its experiences are counted as
//!   [`Exclusion::NoGroupSignal`]. Every trial of a group with a spread of
//!   rewards is written, under every [`AdvantageKind`]; [`AdvantageKind::Positive`]
//!   has brain clamp the advantages at zero instead of leaving trials out.
//! * A written trial none of whose conversations the view can render (shown
//!   images, an unrepresentable step: each counted under its reason) still
//!   took part in its group: one record of its instruction, nothing supervised,
//!   carries its reward and group as `baseline_only`, so brain counts it in the
//!   group's baseline and trains none of it.
//! * Each action of each conversation of a written trial is a record carrying
//!   the trial's reward, its group's key and the trial's name (brain's
//!   training-record contract, version 2: the trainer computes each trial's
//!   advantage from its group's rewards by the normalisation
//!   [`AdvantageKind::norm`] names, counting a trial once however many records
//!   it has), rendered exactly as `sft-step` renders it
//!   (the requests the model was sent, `images`, `only_roles`; see
//!   [`Rendering`]), and the records are in the corpus's order. A single
//!   agent's requests that do not extend one another are read request by
//!   request, each action's context the request it answered; a step no
//!   request answered is counted ([`Exclusion::RequestsUnpaired`]), and a
//!   trial none of whose steps pairs with a request keeps only its baseline
//!   record. A context rebuilt from the
//!   trajectory is never trained where the requests were recorded. Step labels
//!   judge nothing here: the reward is the only judge.
//!
//! * An action whose agent step recorded the policy's own trace (the ids it
//!   was given, the ids it generated, their log-probabilities, the tokenizer's
//!   digest) is written with exactly those ([`SampledTurns`]), never
//!   re-rendered; any other is written without per-token fields and counted
//!   under why in [`ProjectionReport::tokens`](crate::ProjectionReport::tokens) ([`ProxyReason`]). Only a conversation
//!   read from the requests its model was sent carries them (brain checks the
//!   context it renders against the prompt ids and refuses another), and not
//!   one the scrub changed: ids decode to the unscrubbed text.
//!
//! Every group is reported ([`ProjectionReport::groups`](crate::ProjectionReport::groups)), including those that
//! yielded no records, with its kind ([`GroupKind`]).
//!
//! ## Self-distillation
//!
//! A group whose attempts all failed alike has no advantage: GRPO learns
//! nothing from the cliff. [`Distill`] says what to do instead. For the
//! attempts it covers the view emits the attempt's own conversation, exactly
//! as the student saw it, with a teacher context beside it (what the verifier
//! knows: the hidden checks that failed, the reference change; see
//! [`privileged`](super::privileged)). The trainer scores the student's own
//! tokens with the frozen model shown that context, and the difference to
//! the student's own log-probability is the dense per-token advantage. The
//! privileged text is never part of the student's messages. An attempt with
//! nothing privileged to show is counted as
//! [`Exclusion::NoPrivilegedContext`].

use std::collections::BTreeMap;

use serde_json::Value;
use splinter_core::annotation::Strength;
use splinter_core::harness::HarnessConversation;
use splinter_core::usage::TokenUsage;
use splinter_store::decision::decide;

use super::attempts::identify;
use super::privileged::teacher_context;
use super::rendering::{Judgement, Rendering};
use super::rewards::{AdvantageKind, GroupKind, GroupReport, RewardShape, TrialReport};
use crate::curation::HistoryCuration;
use crate::sampled::{
    agreeing, trace_of, turns_of, ProxyReason, SampledTurn, SampledTurns, TokenReport,
};
use crate::session::{check_turns, forwarded, FallbackReason};
use crate::trajectory::{Action, Conversation};
use crate::{render, RecordBody, RolloutOutcome};
use crate::{Corpus, Entry, Exclusion, Objective, Projection, Provenance, Strip, View, ViewError};

/// The name every policy-gradient record carries.
const NAME: &str = "policy-gradient";

/// The name of the view that distils every attempt.
const SELF_DISTILL: &str = "self-distill";

/// Which attempts become self-distillation records (a teacher context) and
/// which carry the group's scalar advantage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Distill {
    /// None: every attempt of a group with a spread of rewards carries its
    /// reward (the trainer's scalar advantage), any other group yields nothing.
    #[default]
    Off,
    /// The attempts of a group that all failed alike (the cliff) are
    /// distilled; the groups with a spread of rewards keep GRPO's scalar
    /// advantage, computed by the trainer from their rewards.
    /// What the campaign runs.
    Cliff,
    /// Every attempt of every group is distilled, passed or failed, and none
    /// carries a scalar advantage.
    Every,
}

/// Which attempts are compared: one task version, one policy.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GroupKey {
    task: String,
    version: String,
    policy: String,
}

/// What a verdict says of the attempt an experience is part of.
struct Rollout {
    group: GroupKey,
    trial: String,
    reward: f64,
    passed: bool,
    /// The task's content digest, as the verdict records it.
    digest: Option<String>,
    /// What the attempt's requests processed, as its score counts them.
    usage: Option<TokenUsage>,
    /// The completion tokens the attempt wrote: what the over-length penalty
    /// reads and the group report prints.
    completion_tokens: Option<u64>,
    /// The evidence of the deciding verdict: what the verifier recorded.
    evidence: Value,
}

/// The conversations of one trial seen so far, and the reward all of them
/// agree it earned.
struct TrialSeen {
    reward: f64,
    passed: bool,
    conversations: usize,
    usage: Option<TokenUsage>,
    completion_tokens: Option<u64>,
}

/// What an attempt becomes in the dataset.
enum Treatment {
    /// A record carrying the attempt's reward and group.
    Reward(RolloutOutcome),
    /// A record with a teacher context.
    Teacher,
    /// Nothing: its group says nothing.
    Nothing,
}

/// Reinforcement learning from verified rewards: every action of every graded
/// attempt, with the attempt's reward and the group it is compared with.
#[derive(Clone, Debug)]
pub struct PolicyGradient {
    min_strength: Strength,
    rendering: Rendering,
    reward: RewardShape,
    advantage: AdvantageKind,
    distill: Distill,
    sampled_only: bool,
    session_block: Option<u64>,
}

impl PolicyGradient {
    /// The view, accepting verdicts decided at `min_strength` or stronger,
    /// showing the student only the instruction, rewarding a pass with one
    /// and a failure with nothing, the trainer standardising the rewards of a
    /// group.
    #[must_use]
    pub fn new(min_strength: Strength) -> Self {
        Self {
            min_strength,
            // The reward judges an attempt here, history reads and all.
            rendering: Rendering {
                history: HistoryCuration::Keep,
                ..Rendering::default()
            },
            reward: RewardShape::unshaped(),
            advantage: AdvantageKind::default(),
            distill: Distill::Off,
            sampled_only: false,
            session_block: None,
        }
    }

    /// The same view training only the tokens the policy sampled: a rewarded
    /// record whose actions do not all carry their exact sampled tokens is
    /// left out and counted as [`Exclusion::ProxyTokens`]; its trial still
    /// sets its group's baseline. Every trained token then has the behaviour
    /// policy's own log-probability, so the importance ratio is exact.
    #[must_use]
    pub fn sampled_only(self, sampled_only: bool) -> Self {
        Self {
            sampled_only,
            ..self
        }
    }

    /// The same view distilling the attempts `distill` says.
    #[must_use]
    pub fn distilling(self, distill: Distill) -> Self {
        Self { distill, ..self }
    }

    /// The same view earning a reward as `reward` says.
    #[must_use]
    pub fn rewards(self, reward: RewardShape) -> Self {
        Self { reward, ..self }
    }

    /// The same view writing the attempts `advantage` keeps, for the trainer
    /// to normalise as it names.
    #[must_use]
    pub fn advantage(self, advantage: AdvantageKind) -> Self {
        Self { advantage, ..self }
    }

    /// The same view under `strip`.
    #[must_use]
    pub fn with_strip(mut self, strip: Strip) -> Self {
        self.rendering.strip = strip;
        self
    }

    /// The same view keeping only the actions whose tool calls are all named
    /// in `names` ([`SftStep::only_actions`](super::SftStep::only_actions)).
    #[must_use]
    pub fn only_actions(mut self, names: Vec<String>) -> Self {
        self.rendering.only_actions = (!names.is_empty()).then_some(names);
        self
    }

    /// The same view keeping only the conversations answered by one of the
    /// model `roles` ([`SftStep::only_roles`](super::SftStep::only_roles)). A
    /// trial none of whose conversations a wanted role answered is not in any
    /// group: it taught this role nothing to compare.
    #[must_use]
    pub fn only_roles(mut self, roles: Vec<String>) -> Self {
        self.rendering.only_roles = (!roles.is_empty()).then_some(roles);
        self
    }

    /// The same view admitting the conversations whose model was shown images
    /// ([`SftStep::images`](super::SftStep::images)).
    #[must_use]
    pub fn images(mut self, images: bool) -> Self {
        self.rendering.images = images;
        self
    }

    /// The same view writing one record per conversation of a trial instead of
    /// one per action ([`SftStep::packed`](super::SftStep::packed)): every
    /// action supervised, the context once. Each record still carries its
    /// trial's reward, group and rollout, so the trainer counts the trial once
    /// in its group either way. A rewarded conversation whose actions carry
    /// the tokens the policy sampled is one record per segment: a run of
    /// actions each of whose prompt ids extend the one before under one
    /// tokenizer and tool list (a session-merged record, which brain trains
    /// to exactly its per-action records' gradient under `token-sum`). Only
    /// a conversation with an untraced action is written one record per
    /// action, counted in [`Projection::sessions`]
    /// ([`crate::session::FallbackReason`]).
    #[must_use]
    pub fn packed(mut self, packed: bool) -> Self {
        self.rendering.packed = packed;
        self
    }

    /// The same view ending a packed session's segment before an action
    /// whose sequence would take it past `block` ids; any length when `None`.
    #[must_use]
    pub fn session_block(self, block: Option<u64>) -> Self {
        Self {
            session_block: block,
            ..self
        }
    }

    /// The same view reading a run exported as one agent step as one call per
    /// turn ([`SftStep::serialise_calls`](super::SftStep::serialise_calls)).
    #[must_use]
    pub fn serialise_calls(mut self, serialise_calls: bool) -> Self {
        self.rendering.serialise_calls = serialise_calls;
        self
    }

    /// The attempt `entry` is part of and the reward it earned, or why the
    /// experience cannot be placed in a group.
    fn rollout(&self, entry: &Entry) -> Result<Result<Rollout, Exclusion>, ViewError> {
        let Some(decision) = decide(&entry.notes) else {
            return Ok(Err(Exclusion::Undecided));
        };
        if decision.strength < self.min_strength {
            return Ok(Err(Exclusion::TooWeak));
        }
        let identity = match identify(entry, decision) {
            Ok(identity) => identity,
            Err(reason) => return Ok(Err(reason)),
        };
        // The view must know which conversations are one trial.
        let Some(trial) = identity.trial else {
            return Ok(Err(Exclusion::NoRollout));
        };
        let evidence = identity.evidence;
        let digest = identity.digest;
        let usage = TokenUsage::of_trial(evidence);
        let completion_tokens = completion_tokens(usage, &entry.experience.trajectory);
        let reward = self.reward.reward(
            decision.passed,
            evidence.get("metrics"),
            digest.as_deref(),
            completion_tokens,
            &trial,
        )?;
        Ok(Ok(Rollout {
            group: GroupKey {
                task: identity.task,
                version: identity.version,
                policy: identity.policy,
            },
            trial,
            reward,
            passed: decision.passed,
            digest,
            usage,
            completion_tokens,
            evidence: evidence.clone(),
        }))
    }
}

/// The completion tokens the attempt an experience is part of wrote, as
/// recorded: the trial's `usage` on its verdict (its score's, else its
/// manifest's, the one source the group report's cost also reads), else the
/// trajectory's own total (sven's final metrics), else the sum over its agent
/// steps when every one recorded its count. A source that states no
/// completion count is passed over, never read as zero.
fn completion_tokens(usage: Option<TokenUsage>, trajectory: &atif::Trajectory) -> Option<u64> {
    usage
        .and_then(|usage| usage.completion)
        .or_else(|| {
            trajectory
                .final_metrics
                .as_ref()
                .and_then(|m| m.total_completion_tokens)
        })
        .or_else(|| {
            let mut agent_steps = trajectory
                .steps
                .iter()
                .filter(|step| step.source == atif::StepOrigin::Agent)
                .peekable();
            agent_steps.peek()?;
            agent_steps
                .map(|step| step.metrics.as_ref().and_then(|m| m.completion_tokens))
                .sum()
        })
}

/// The tokens the policy sampled for the `actions` one rewarded record
/// supervises, counted in `report`; `None` when no action has any. An action
/// carries them only when its conversation is the requests the model was sent
/// (a reconstruction from the trajectory is not the context the ids follow),
/// its step recorded the policy's own trace, the step is that action alone,
/// and the scrub left the conversation as the model saw it (the ids decode to
/// the unscrubbed text).
fn sampled_tokens(
    trajectory: &atif::Trajectory,
    conversation: &Conversation,
    actions: &[Action],
    report: &mut TokenReport,
) -> Option<SampledTurns> {
    let traces = actions
        .iter()
        .map(|action| {
            if !conversation.as_sent {
                Err(ProxyReason::ContextReconstructed)
            } else if conversation.scrubbed {
                Err(ProxyReason::Scrubbed)
            } else if conversation
                .actions
                .iter()
                .filter(|a| a.step == action.step)
                .count()
                > 1
            {
                Err(ProxyReason::SplitStep)
            } else {
                trace_of(trajectory, action.step)
            }
        })
        .collect();
    let traces = agreeing(traces);
    for trace in &traces {
        report.count(trace);
    }
    turns_of(traces)
}

impl PolicyGradient {
    /// The rewarded records of a trial's `conversations`, each carrying
    /// `outcome` and the tokens the policy sampled: one per action, or,
    /// packed, one per conversation whose session merges
    /// ([`Self::merged_session`]) and one per action of any other, counted
    /// under why in [`Projection::sessions`]. Under `sampled_only` an action
    /// record without its exact tokens is left out.
    fn rewarded(
        &self,
        trajectory: &atif::Trajectory,
        conversations: &[Conversation],
        outcome: &RolloutOutcome,
        projection: &mut Projection,
    ) -> Vec<RecordBody> {
        let one_each = Rendering {
            packed: false,
            ..self.rendering.clone()
        };
        let singles = one_each.records_of_actions(conversations, projection, |_| Judgement::Admit);
        // Requests that are not one conversation were read request by
        // request (a compaction rewrote the history): each conversation is
        // its own segments.
        let mut records = Vec::new();
        let mut at = 0;
        while at < singles.len() {
            let conversation = singles[at].2;
            let end = at
                + singles[at..]
                    .iter()
                    .take_while(|(_, _, c)| std::ptr::eq(*c, conversation))
                    .count();
            let group = &singles[at..end];
            at = end;
            let traced: Vec<Option<SampledTurns>> = group
                .iter()
                .map(|(_, actions, c)| {
                    sampled_tokens(trajectory, c, actions, &mut projection.report.tokens)
                })
                .collect();
            if self.rendering.packed {
                if let Some(merged) = self.merged_session(conversation, group, &traced, projection)
                {
                    records.extend(merged.into_iter().map(|(body, sampled)| {
                        body.with_outcome(outcome.clone().with_sampled(sampled))
                    }));
                    continue;
                }
            }
            for ((record, _, _), sampled) in group.iter().zip(traced) {
                let exact = sampled
                    .as_ref()
                    .is_some_and(|s| s.turns.iter().all(Option::is_some));
                if self.sampled_only && !exact {
                    projection.exclude(Exclusion::ProxyTokens);
                    continue;
                }
                records.push(
                    record
                        .clone()
                        .with_outcome(outcome.clone().with_sampled(sampled)),
                );
            }
        }
        records
    }

    /// The records of `conversation`'s admitted actions `group` (each with
    /// its sampled tokens `traced`), one per segment: a run of actions each
    /// of which extends the one before (one tokenizer and tool list, prompt
    /// ids that start with the previous action's prompt and generated ids;
    /// brain's rule `session_not_append_only`), cut further before an action
    /// whose sequence would pass the block. `None` when an action carries no
    /// sampled tokens, counted as untraced; a session none of whose actions
    /// carries them is packed as one text record.
    fn merged_session(
        &self,
        conversation: &Conversation,
        group: &[(RecordBody, Vec<Action>, &Conversation)],
        traced: &[Option<SampledTurns>],
        projection: &mut Projection,
    ) -> Option<Vec<(RecordBody, Option<SampledTurns>)>> {
        let actions: Vec<&Action> = group.iter().flat_map(|(_, a, _)| a).collect();
        let one_tool_list = actions.iter().all(|a| a.tools == actions[0].tools);
        if one_tool_list && traced.iter().all(Option::is_none) {
            projection.sessions.untraced();
            return conversation
                .packed_record(&actions)
                .map(|body| vec![(body, None)]);
        }
        // One action per traced turn, in order: a group's records each hold
        // one action and its one turn.
        let mut turns = Vec::with_capacity(traced.len());
        for s in traced {
            match s.as_ref().map(|s| (s, s.turns.as_slice())) {
                Some((s, [Some(turn)]))
                    if check_turns(&[(s.tokenizer_digest.as_str(), turn)]).is_ok() =>
                {
                    turns.push((s.tokenizer_digest.as_str(), turn));
                }
                _ => {
                    projection.sessions.fell_back(FallbackReason::Untraced);
                    return None;
                }
            }
        }
        if turns.len() != actions.len() {
            projection.sessions.fell_back(FallbackReason::Untraced);
            return None;
        }
        let extends = |k: usize| {
            turns[k - 1].0 == turns[k].0
                && actions[k - 1].tools == actions[k].tools
                && check_turns(&[turns[k - 1], turns[k]]).is_ok()
        };
        let mut out = Vec::new();
        let mut start = 0;
        for end in 1..=turns.len() {
            let closes = end == turns.len()
                || !extends(end)
                || self
                    .session_block
                    .is_some_and(|block| forwarded(&[turns[end].1]).0 > block);
            if closes {
                let sampled: Vec<&SampledTurn> =
                    turns[start..end].iter().map(|(_, t)| *t).collect();
                let (tokens, per_call) = forwarded(&sampled);
                projection.sessions.merged(tokens, per_call);
                let body = conversation.packed_record(&actions[start..end])?;
                let turns = SampledTurns {
                    tokenizer_digest: turns[start].0.to_string(),
                    turns: sampled.into_iter().cloned().map(Some).collect(),
                };
                out.push((body, Some(turns)));
                start = end;
            }
        }
        Some(out)
    }
}

impl View for PolicyGradient {
    fn name(&self) -> &str {
        if self.distill == Distill::Every {
            SELF_DISTILL
        } else {
            NAME
        }
    }

    fn objective(&self) -> Objective {
        Objective::PolicyGradient
    }

    fn project(&self, corpus: &Corpus) -> Result<Projection, ViewError> {
        let mut projection = Projection::new(
            self.name(),
            Objective::PolicyGradient,
            Some(self.rendering.strip.clone()),
            Some(self.min_strength),
        );
        // First every experience is placed in the group of its attempt: an
        // group's rewards decide what is written, so no record can be made
        // before all of the group is known.
        let mut placed: Vec<(&Entry, Option<HarnessConversation>, Rollout)> = Vec::new();
        let mut groups: BTreeMap<GroupKey, BTreeMap<String, TrialSeen>> = BTreeMap::new();
        let mut digests: BTreeMap<GroupKey, String> = BTreeMap::new();
        for entry in corpus.entries() {
            let harness = match self.rendering.wanted_conversation(entry) {
                Ok(harness) => harness,
                Err(reason) => {
                    projection.exclude(reason);
                    continue;
                }
            };
            let rollout = match self.rollout(entry)? {
                Ok(rollout) => rollout,
                Err(reason) => {
                    projection.exclude(reason);
                    continue;
                }
            };
            let seen = groups
                .entry(rollout.group.clone())
                .or_default()
                .entry(rollout.trial.clone())
                .or_insert(TrialSeen {
                    reward: rollout.reward,
                    passed: rollout.passed,
                    conversations: 0,
                    usage: rollout.usage,
                    completion_tokens: rollout.completion_tokens,
                });
            if let Some(digest) = &rollout.digest {
                digests
                    .entry(rollout.group.clone())
                    .or_insert_with(|| digest.clone());
            }
            // The conversations of a trial are graded together, so they
            // agree; if not, the store holds two grades of one trial.
            if (seen.reward - rollout.reward).abs() > f64::EPSILON {
                return Err(ViewError::Parameter {
                    name: "reward",
                    reason: format!(
                        "trial {} of task {} has conversations graded {} and {}",
                        rollout.trial, rollout.group.task, seen.reward, rollout.reward
                    ),
                });
            }
            seen.conversations += 1;
            placed.push((entry, harness, rollout));
        }
        projection.report.advantage = Some(self.advantage);
        projection.report.packed = self.rendering.packed;
        projection.report.overlong = self.reward.overlong();
        projection.report.partial_credit = self.reward.partial_credit().cloned();
        let mut treatment_of: BTreeMap<(&GroupKey, &str), Treatment> = BTreeMap::new();
        for (key, trials) in &groups {
            let rewards: Vec<f64> = trials.values().map(|t| t.reward).collect();
            let signal = super::rewards::signals(&rewards);
            let kind = GroupKind::of(signal, trials.values().map(|t| t.passed));
            let distilled = match self.distill {
                Distill::Off => false,
                Distill::Cliff => kind == GroupKind::AllFail,
                Distill::Every => true,
            };
            let mut reports = Vec::with_capacity(trials.len());
            for (trial, seen) in trials {
                let treatment = match (distilled, signal) {
                    (true, _) => Treatment::Teacher,
                    (false, true) => Treatment::Reward(RolloutOutcome::of(
                        seen.reward,
                        &[&key.task, &key.version, &key.policy],
                        trial,
                    )),
                    (false, false) => Treatment::Nothing,
                };
                reports.push(TrialReport {
                    trial: trial.clone(),
                    reward: seen.reward,
                    written: !matches!(treatment, Treatment::Nothing),
                    baseline_only: false,
                    conversations: seen.conversations,
                    cost: seen.usage.and_then(|u| u.cost()),
                    completion_tokens: seen.completion_tokens,
                });
                treatment_of.insert((key, trial), treatment);
            }
            let digest = digests.get(key).cloned();
            let naive_floor = projection
                .report
                .partial_credit
                .as_mut()
                .and_then(|credit| {
                    let floor = credit.floor(digest.as_deref());
                    credit.groups_without_floor += usize::from(floor.is_none());
                    floor
                });
            projection.report.groups.push(GroupReport {
                task: key.task.clone(),
                version: key.version.clone(),
                policy: key.policy.clone(),
                trials: reports,
                signal,
                kind,
                distilled,
                naive_floor,
                digest,
            });
        }
        // The trials that wrote a record, and the first conversation of each
        // that carries a reward: a trial none of whose conversations could be
        // rendered still sets its group's baseline, as one record that trains
        // nothing.
        let mut rendered: BTreeMap<(&GroupKey, &str), bool> = BTreeMap::new();
        for (entry, harness, rollout) in &placed {
            let treatment = treatment_of.get(&(&rollout.group, rollout.trial.as_str()));
            let Some(treatment @ (Treatment::Reward(_) | Treatment::Teacher)) = treatment else {
                projection.exclude(Exclusion::NoGroupSignal);
                continue;
            };
            let written = rendered
                .entry((&rollout.group, rollout.trial.as_str()))
                .or_insert(false);
            let teacher = match treatment {
                Treatment::Teacher => {
                    match teacher_context(&entry.experience, &rollout.evidence, rollout.passed) {
                        Ok(context) => Some(context),
                        Err(reason) => {
                            projection.exclude(reason);
                            continue;
                        }
                    }
                }
                _ => None,
            };
            let conversations = match self.rendering.conversations_of(entry, harness.as_ref()) {
                Ok(conversations) => conversations,
                Err(reason) => {
                    projection.exclude(reason);
                    continue;
                }
            };
            if conversations
                .iter()
                .all(|c| c.actions.is_empty() && c.left_out.is_empty())
            {
                projection.exclude(Exclusion::NoAction);
                continue;
            }
            let records = match (treatment, &teacher) {
                (Treatment::Reward(outcome), _) => self.rewarded(
                    &entry.experience.trajectory,
                    &conversations,
                    outcome,
                    &mut projection,
                ),
                (_, context) => self
                    .rendering
                    .records(&conversations, &mut projection, |_| Judgement::Admit)
                    .into_iter()
                    .map(|record| match context {
                        Some(context) => record.with_teacher_context(context.clone()),
                        None => record,
                    })
                    .collect(),
            };
            for record in records {
                projection.push(record, Provenance::of(vec![entry.id.clone()]));
                *written = true;
            }
        }
        for (entry, _, rollout) in &placed {
            let key = (&rollout.group, rollout.trial.as_str());
            let Some(Treatment::Reward(outcome)) = treatment_of.get(&key) else {
                continue;
            };
            if rendered.get(&key) != Some(&false) {
                continue;
            }
            rendered.insert(key, true);
            let baseline = vec![render::message(
                "user",
                &entry.experience.instruction,
                false,
            )];
            projection.push(
                RecordBody::chat(baseline).with_outcome(outcome.clone().baseline()),
                Provenance::of(vec![entry.id.clone()]),
            );
            if let Some(report) = projection
                .report
                .groups
                .iter_mut()
                .filter(|g| {
                    (&g.task, &g.version, &g.policy) == (&key.0.task, &key.0.version, &key.0.policy)
                })
                .flat_map(|g| g.trials.iter_mut())
                .find(|t| t.trial == key.1)
            {
                report.baseline_only = true;
            }
        }
        Ok(projection)
    }
}
