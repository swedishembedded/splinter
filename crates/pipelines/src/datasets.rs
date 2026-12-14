// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-set curation that projects
// verified agent experience into supervised datasets, for its clients. If
// your team needs expertise in dataset curation for fine-tuning, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The dataset stage: experience sets projected through one view into a
//! dataset stored under the state root, named by its manifest.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_core::annotation::intake_terms;
use splinter_core::dataset::DatasetId;
use splinter_core::digest::{canonical_json, Digest};
use splinter_core::experience::{Environment, ExperienceId};
use splinter_core::model_ref::ModelRef;
use splinter_core::session_grant::unstated_session;
use splinter_core::source::{Origin, SourceId};
use splinter_core::terms::{combine_stated, training_refusal, Terms};
pub use splinter_data::curation::{Curation, HistoryCuration};
pub use splinter_data::holdout::SplitPolicy;
use splinter_data::{
    manifest_path, Corpus, Cpt, Critic, DecisionView, DenoiseView, Distill, Entry, Exclusion,
    Feedback, Format, Objective, OutcomeView, PolicyGradient, Preference, Projection, RecordBody,
    Rehearsal, Retrieval, SftFinal, SftStep, StoredDataset, Transition, VerifierView, View, Voice,
    DEFAULT_MAX_FAMILY_SHARE, DEFAULT_PER_TRANSITION_CAP,
};
pub use splinter_data::{AdvantageKind, BlockMeasure, GroupKind, GroupReport, RewardShape};
pub use splinter_data::{Control, Strip};
use splinter_knowledge::sections::sections;
use splinter_model::TrainingCapabilities;
use splinter_store::error::StoreError;
use splinter_store::lineage::DatasetLineage;

mod check;
mod request;
mod speech;

pub use check::{check, DatasetCheck};
pub use request::{
    AttemptOptions, BlockBound, BuildRequest, FeedbackOptions, GradedOptions, OutputOptions,
    PolicyGradientOptions, PreferenceOptions, RunFilters, SftStepOptions, TransitionOptions,
    ViewOptions, VoiceOptions,
};
pub use speech::{verify_speech, HeardRow, SpeechCheck, SpeechVerification};

use crate::describe::{describe, Described};
use crate::exam_seal;
use crate::grouping::{assign_draws, assign_groups, part_families};
use crate::practice_material::PracticeFacts;
use crate::variants::refuse_variants;
use splinter_eval::campaign::learning_signal::{
    Attempt as SignalAttempt, SignalReport, TaskSignal,
};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};
use splinter_orchestrator::ids;
use splinter_orchestrator::runs::to_json;

pub use crate::dataset_views::{parse_advantage, ViewName, DEFAULT_MIN_STRENGTH};
pub use crate::rl_build::{
    RewardOptions, RewardPreset, DEFAULT_FAIL_CEILING, DEFAULT_PAIRS_PER_GROUP, PARTIAL_METRIC,
};

/// What a dataset build reports.
#[derive(Clone, Debug, Serialize)]
pub struct Built {
    /// The dataset (`train <dataset>`, `dataset export <dataset>`).
    pub dataset: DatasetId,
    /// The view it was projected through.
    pub view: String,
    /// The objective its records serve.
    pub objective: Objective,
    /// Its file format.
    pub format: Format,
    /// Records in it.
    pub records: usize,
    /// Candidates left out, by reason.
    pub excluded: BTreeMap<Exclusion, usize>,
    /// The dataset file.
    pub path: PathBuf,
    /// How the passages of a described voice dataset were described.
    pub described: Option<Described>,
    /// The groups of attempts a policy-gradient dataset compared: each
    /// attempt's reward and advantage.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<GroupReport>,
    /// What the groups can teach per token: the learning signal per task and
    /// per family (lineage, from the practice material of
    /// [`RewardOptions::practice`]), and the
    /// informative share and reward variance per completion token, uniform
    /// and under the variance-per-cost draw; `None` without groups.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signal: Option<SignalReport>,
    /// What a block bound ([`OutputOptions::block`]) measured records by, when
    /// one was given: the
    /// trainer's own count, or the floor that stands in where that is
    /// unavailable, with the reason. Not stored with the dataset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_measure: Option<BlockMeasure>,
    /// How the dataset's held-out and monitoring sets are drawn: the seed and
    /// the records of each stratum, as its manifest records them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitPolicy>,
    /// The curation policy the records were built under, as the manifest
    /// records it; what it left out is counted in `excluded`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curation: Option<Curation>,
    /// How many rewarded actions carry the tokens the policy sampled, and why
    /// the others are trained against a proxy; empty for a view that attaches
    /// none.
    pub tokens: splinter_data::TokenReport,
}

impl From<StoredDataset> for Built {
    fn from(stored: StoredDataset) -> Self {
        Self {
            dataset: stored.id,
            view: stored.manifest.view,
            objective: stored.manifest.objective,
            format: stored.manifest.format,
            records: stored.manifest.counts.records,
            excluded: stored.manifest.counts.excluded,
            path: stored.path,
            described: None,
            signal: None,
            groups: stored.manifest.report.groups,
            block_measure: None,
            split: stored.manifest.split,
            curation: stored.manifest.report.curation,
            tokens: stored.manifest.report.tokens,
        }
    }
}

/// Projects `request.sets` through `request.view` and stores the dataset.
pub fn build(ctx: &Context, request: &BuildRequest) -> Result<Built, OrchestratorError> {
    let facts = practice_facts(request)?;
    let (projection, described) = project_sealed(ctx, request, &facts)?;
    let stored = store_dataset(ctx, &projection, request.output.export_only)?;
    Ok(Built {
        described,
        block_measure: projection.block_measure.clone(),
        signal: group_signal(&projection.report.groups, &facts),
        ..Built::from(stored)
    })
}

/// The projection [`build`] stores, and how a described voice dataset's
/// passages were described: for a caller that adds to the records before
/// they are stored.
pub fn project_with(
    ctx: &Context,
    request: &BuildRequest,
) -> Result<(Projection, Option<Described>), OrchestratorError> {
    project_sealed(ctx, request, &practice_facts(request)?)
}

/// [`project_with`], with the facts of the request's practice material read.
fn project_sealed(
    ctx: &Context,
    request: &BuildRequest,
    facts: &PracticeFacts,
) -> Result<(Projection, Option<Described>), OrchestratorError> {
    let (projection, described, corpus) = project_unsealed(ctx, request, facts)?;
    crate::sealed::admit_corpus(ctx, &corpus)?;
    exam_seal::seal(ctx, &corpus)?;
    Ok((projection, described))
}

/// [`project_with`] without the exam seal: the projection and the corpus it
/// was made from; `facts` are the request's practice material's.
fn project_unsealed(
    ctx: &Context,
    request: &BuildRequest,
    facts: &PracticeFacts,
) -> Result<(Projection, Option<Described>, Corpus), OrchestratorError> {
    let output = &request.output;
    let trains_actions = matches!(
        request.view,
        ViewOptions::SftStep(_)
            | ViewOptions::PolicyGradient(_)
            | ViewOptions::SelfDistill(_)
            | ViewOptions::Transition(_)
    );
    let store = ctx.experiences();
    let mut ids: Vec<ExperienceId> = Vec::new();
    for set in &request.sets {
        for member in store.get_set(set)?.members {
            if !ids.contains(&member) {
                ids.push(member);
            }
        }
    }
    let mut corpus = Corpus::load(&store, &ids)?;
    // Same observation: a guided run's tokens were produced with a person's
    // message in context, which a student never sees.
    let human_guided = corpus.withhold_human_context();
    let withdrawn = crate::withdrawals::withhold_withdrawn(ctx, &mut corpus)?;
    refuse_variants(ctx, corpus.entries().iter().map(|entry| &entry.experience))?;
    let mut sources = BTreeSet::new();
    for entry in corpus.entries() {
        for span in &entry.experience.evidence {
            if let Some(part) = &span.part {
                sources.insert(part.source.clone());
            }
        }
    }
    let terms = dataset_terms(
        source_terms(ctx, sources.iter())?,
        corpus.entries().iter().filter_map(observed_terms),
    );
    for source in sources {
        corpus.add_source(source);
    }
    let source_store = ctx.sources();
    let mut described = None;
    let mut projection = match &request.view {
        ViewOptions::SftFinal(graded) => SftFinal::new(graded.min_strength)
            .with_strip(graded.strip.clone())
            .project(&corpus),
        ViewOptions::SftStep(options) => SftStep::new(options.graded.min_strength)
            .with_strip(options.graded.strip.clone())
            .packed(options.pack)
            .control(options.control)
            .serialise_calls(options.serialise_calls)
            .only_actions(options.filters.only_actions.clone())
            .only_roles(options.filters.roles.clone())
            .images(options.images)
            .history(options.history)
            .pass_curation(options.pass_curation.clone())
            .project(&corpus),
        ViewOptions::PolicyGradient(options) => attempts_view(&options.attempts, facts)?
            .distilling(if options.cliff_distill {
                Distill::Cliff
            } else {
                Distill::Off
            })
            .packed(options.pack)
            .project(&corpus),
        ViewOptions::SelfDistill(attempts) => attempts_view(attempts, facts)?
            .distilling(Distill::Every)
            .project(&corpus),
        ViewOptions::Transition(options) => Transition::new()
            .loss_weight(options.loss_weight)
            .per_transition_cap(
                options
                    .per_transition_cap
                    .unwrap_or(DEFAULT_PER_TRANSITION_CAP),
            )
            .shuffle_observations(options.shuffle_seed)
            .serialise_calls(options.serialise_calls)
            .only_actions(options.filters.only_actions.clone())
            .only_roles(options.filters.roles.clone())
            .project(&corpus),
        ViewOptions::Critic(graded) => Critic::new(graded.min_strength)
            .with_strip(graded.strip.clone())
            .project(&corpus),
        ViewOptions::Preference(options) => Preference::new(options.graded.min_strength)
            .with_strip(options.graded.strip.clone())
            .history(options.history)
            .only_roles(options.roles.clone())
            .serialise_calls(options.serialise_calls)
            .pairs_per_group(
                options.pairs_per_group.unwrap_or(DEFAULT_PAIRS_PER_GROUP),
                options.pair_seed.unwrap_or_else(|| corpus_seed(&corpus)),
            )
            .project(&corpus),
        ViewOptions::Feedback(options) => Feedback::new(options.graded.min_strength)
            .with_strip(options.graded.strip.clone())
            .history(options.history)
            .only_roles(options.roles.clone())
            .serialise_calls(options.serialise_calls)
            .project(&corpus),
        ViewOptions::Verifier(graded) => VerifierView::new(graded.min_strength)
            .with_strip(graded.strip.clone())
            .project(&corpus),
        ViewOptions::Decision(graded) => DecisionView::new(graded.min_strength)
            .with_strip(graded.strip.clone())
            .project(&corpus),
        ViewOptions::Retrieval(graded) => Retrieval::new(graded.min_strength, &source_store)
            .with_strip(graded.strip.clone())
            .project(&corpus),
        ViewOptions::Outcome(graded) => OutcomeView::new(graded.min_strength)
            .with_strip(graded.strip.clone())
            .project(&corpus),
        ViewOptions::Denoise(strip) => DenoiseView::new()
            .with_strip(strip.clone())
            .project(&corpus),
        ViewOptions::Rehearsal => Rehearsal::new().project(&corpus),
        ViewOptions::Cpt => Cpt::new(&source_store).project(&corpus),
        ViewOptions::Voice(options) => {
            // The stretches are measured in characters at a ratio that holds
            // for text that tokenizes badly: no tokenizer runs here, and the
            // row a run trains is sized by the trainer's own count when the
            // dataset is checked before training.
            let tokens = splinter_data::chars_as_tokens;
            let sectioner = |text: &str, media_type: &str| {
                sections(text, media_type)
                    .into_iter()
                    .map(|section| section.range)
                    .collect()
            };
            // Prints of one text are one family: one of them is projected.
            let families = part_families(ctx, corpus.sources())?;
            let family_of = |content: &Digest| families.get(content).cloned();
            let share = options.max_family_share.unwrap_or(DEFAULT_MAX_FAMILY_SHARE);
            if !(share > 0.0 && share <= 1.0) {
                return Err(OrchestratorError::Refused(format!(
                    "the family share {share} is not a share in (0, 1]"
                )));
            }
            let voice = Voice::new(&source_store)
                .measured_by(&tokens)
                .sectioned_by(&sectioner)
                .keeping_one_print_of(&family_of)
                .bounding_families_to(share);
            let voice = match options.writer.as_deref() {
                Some(_) if output.system_prompt.is_some() => {
                    return Err(OrchestratorError::Refused(
                        "the voice view writes its own system turns when it is told the \
                         writer, so no system prompt applies as well"
                            .into(),
                    ))
                }
                Some(writer) => voice.written_as(writer),
                None => voice,
            };
            let answer_tokens = |record: &splinter_data::Record| match &record.body {
                RecordBody::Chat { messages, .. } => messages
                    .iter()
                    .filter(|m| m.train)
                    .map(|m| tokens(&m.content))
                    .sum(),
                _ => 0,
            };
            let thinned = |projection: Projection| match options.token_budget {
                Some(budget) => projection.thinned_to_tokens(budget, &answer_tokens),
                None => projection,
            };
            let projection = thinned(voice.project(&corpus)?);
            match &options.describe {
                None => Ok(projection),
                // The passages the dataset keeps are the ones described;
                // the projection is made again with their descriptions.
                Some(describe_request) => {
                    let answers: Vec<&str> = projection
                        .records
                        .iter()
                        .filter_map(|record| match &record.body {
                            RecordBody::Chat { messages, .. } => messages
                                .iter()
                                .find(|m| m.train)
                                .map(|m| m.content.as_str()),
                            _ => None,
                        })
                        .collect();
                    let (written, report) = describe(ctx, describe_request, &answers)?;
                    described = Some(report);
                    let description_of =
                        |answer: &str| written.get(&Digest::of(answer.as_bytes())).cloned();
                    Ok(thinned(
                        voice.described_by(&description_of).project(&corpus)?,
                    ))
                }
            }
        }
    }?;
    projection = projection
        .with_excluded(Exclusion::HumanContext, human_guided)
        .with_excluded(Exclusion::Withdrawn, withdrawn);
    projection.report.terms = terms;
    if let Some(limit) = output.limit {
        projection = projection.thinned_to(limit);
    }
    if let Some(prompt) = &output.system_prompt {
        projection = projection.with_system_prompt(prompt);
    }
    // A benchmark trial keeps the system prompt its agent was served, which
    // varies with the repository's commit; the prompt a model is asked under is
    // whatever its agent builds, so nothing is settled for it.
    let own_prompts = corpus
        .entries()
        .iter()
        .all(|entry| entry.experience.environment.kind == Environment::BENCH);
    if trains_actions && !own_prompts {
        // The prompt the runs were made under is the prompt the dataset trains
        // under, so a model trained on it is asked under it.
        projection = projection
            .settled_system_prompt()
            .map_err(|e| OrchestratorError::Refused(e.to_string()))?;
    }
    if output.block.is_some() || output.base.is_some() {
        let base = crate::block::trained_base(
            ctx,
            output.base.as_ref().unwrap_or(&ModelRef::policy_default()),
        )?;
        projection = crate::block::trainer_checked(
            ctx,
            &base,
            projection,
            output.block.map(|block| block.max_tokens),
            output.block.is_some_and(|block| block.split),
            output.base.is_some(),
        )?;
    }
    assign_groups(ctx, &corpus, &mut projection)?;
    let projection = assign_draws(&corpus, projection, output.split_seed);
    Ok((projection, described, corpus))
}

/// The view that weighs every graded attempt, reading them as `options`
/// says; `facts` hold the naive floors a `shaped-partial` reward measures
/// from. What it distils and whether it packs are the caller's.
fn attempts_view(
    options: &AttemptOptions,
    facts: &PracticeFacts,
) -> Result<PolicyGradient, OrchestratorError> {
    Ok(PolicyGradient::new(options.graded.min_strength)
        .with_strip(options.graded.strip.clone())
        .rewards(options.rewards.shape(facts)?)
        .advantage(options.rewards.advantage)
        .sampled_only(options.rewards.sampled_only)
        .serialise_calls(options.serialise_calls)
        .only_actions(options.filters.only_actions.clone())
        .only_roles(options.filters.roles.clone())
        .images(options.images))
}

/// The learning signal of `groups` ([`SignalReport`]), each group a task's
/// attempts by one policy, its family the lineage `facts` names for its
/// task's digest, else the task; `None` without groups.
fn group_signal(groups: &[GroupReport], facts: &PracticeFacts) -> Option<SignalReport> {
    (!groups.is_empty()).then(|| {
        SignalReport::of(
            groups
                .iter()
                .map(|group| {
                    let attempts: Vec<SignalAttempt> = group
                        .trials
                        .iter()
                        .map(|t| SignalAttempt {
                            reward: t.reward,
                            cost: t.cost,
                            completion: t.completion_tokens,
                        })
                        .collect();
                    let family = facts
                        .lineage(group.digest.as_deref())
                        .unwrap_or(&group.task);
                    TaskSignal::of(&group.task, family, &attempts)
                })
                .collect(),
        )
    })
}

/// The facts of the practice material `request` names: none when it names
/// none.
fn practice_facts(request: &BuildRequest) -> Result<PracticeFacts, OrchestratorError> {
    PracticeFacts::read(request.view.practice())
        .map_err(|e| OrchestratorError::Refused(e.to_string()))
}

/// A seed that is a function of the experiences of `corpus`, in no particular
/// order: the first eight bytes of the digest of their sorted ids. Building
/// again from the same experiences draws the same.
fn corpus_seed(corpus: &Corpus) -> u64 {
    let ids: BTreeSet<String> = corpus.entries().iter().map(|e| e.id.to_string()).collect();
    let joined = ids.into_iter().collect::<Vec<_>>().join("\n");
    Digest::of(joined.as_bytes()).leading_u64()
}

/// The terms a dataset made from `sources` comes under: the most restrictive
/// of each axis over every source. A source that states none, or that the
/// store does not hold, counts as unknown, so one unread licence among stated
/// ones fails closed; a stored session that states none is unknown; `None`
/// when no source states any.
pub fn source_terms<'a>(
    ctx: &Context,
    sources: impl IntoIterator<Item = &'a SourceId>,
) -> Result<Option<Terms>, OrchestratorError> {
    let store = ctx.sources();
    let mut stated = Vec::new();
    for source in sources {
        stated.push(match store.get_source(source) {
            // A session stored before sessions stated terms was never said to
            // be trainable: unknown, not unstated.
            Ok(found) => found
                .terms
                .or_else(|| matches!(found.origin, Origin::Session { .. }).then(unstated_session)),
            Err(StoreError::UnknownSource(_)) => None,
            Err(other) => return Err(other.into()),
        });
    }
    Ok(combine_stated(stated.iter().map(Option::as_ref)))
}

/// The terms an observed session's experience was taken in under: what its
/// intake annotations state, and unknown for one with none (taken in before
/// intake stated terms), so that a stored session can never train by having
/// been stored early. `None` for an experience that is not a session's.
fn observed_terms(entry: &Entry) -> Option<Terms> {
    intake_terms(&entry.notes).or_else(|| {
        (entry.experience.environment.kind == Environment::OBSERVED).then(unstated_session)
    })
}

/// The terms of a dataset whose sources state `sources` and whose observed
/// experiences state `observed`: the most restrictive of each axis, `None`
/// when nothing states any.
fn dataset_terms(sources: Option<Terms>, observed: impl Iterator<Item = Terms>) -> Option<Terms> {
    let parts: Vec<Terms> = sources.into_iter().chain(observed).collect();
    combine_stated(parts.iter().map(Some))
}

/// Stores `projection` as a dataset and records where it came from: the
/// experience it was projected from, with the database pinned as it is, so
/// whatever is trained on it can be traced back and what it read stays
/// readable. Storing the same projection again changes nothing.
///
/// A dataset to train on (`export_only` unset) whose terms do not allow
/// training is refused ([`splinter_core::terms::training_refusal`]); one only
/// exported is not.
pub fn store_dataset(
    ctx: &Context,
    projection: &Projection,
    export_only: bool,
) -> Result<StoredDataset, OrchestratorError> {
    crate::bench::admit_projection(
        ctx,
        projection
            .records
            .iter()
            .flat_map(|record| record.metadata.experiences.iter().cloned()),
    )?;
    if !export_only {
        if let Some(why) =
            training_refusal(projection.report.terms.as_ref(), &ctx.clock().utc_now())
        {
            return Err(OrchestratorError::Refused(format!(
                "the dataset cannot be made to train on: {why}"
            )));
        }
        TrainingCapabilities::BRAIN
            .require(projection.objective)
            .map_err(|e| OrchestratorError::Refused(e.to_string()))?;
    }
    let stored = ctx.datasets().put(projection, &splinter_data::Unchecked)?;
    record_dataset_lineage(ctx, &stored)?;
    Ok(stored)
}

/// Records where the stored dataset `stored` came from, if that was not
/// recorded yet. It is made official by one commit and its lineage by a second,
/// so a crash between them leaves a dataset without; this repairs it, and
/// `train` calls it before spending any time.
pub fn record_dataset_lineage(
    ctx: &Context,
    stored: &StoredDataset,
) -> Result<(), OrchestratorError> {
    ctx.workspace().record_dataset(
        &stored.id.0,
        &DatasetLineage {
            recipe: to_json("dataset manifest", &stored.manifest)?,
            records: stored.manifest.counts.records as u64,
        },
        &stored.manifest.experiences,
    )?;
    Ok(())
}

/// The stored dataset `id` (or a unique prefix of it) names, verified.
pub fn resolve_dataset(ctx: &Context, id: &str) -> Result<StoredDataset, OrchestratorError> {
    let stored = ctx.datasets().list()?.into_iter().map(|d| d.0);
    let id = DatasetId(ids::resolve("dataset", id, stored)?);
    Ok(ctx.datasets().get(&id)?)
}

/// What `dataset export` reports.
#[derive(Clone, Debug, Serialize)]
pub struct Exported {
    /// The dataset.
    pub dataset: DatasetId,
    /// The copy of its records.
    pub path: PathBuf,
    /// The copy of its manifest.
    pub manifest: PathBuf,
}

/// Copies the dataset `id` names, with its manifest, into `out`, as
/// `<view>-<id prefix>.jsonl`. An existing file of that name is replaced
/// only when it already holds the same bytes.
pub fn export(ctx: &Context, id: &str, out: &Path) -> Result<Exported, OrchestratorError> {
    let stored = resolve_dataset(ctx, id)?;
    std::fs::create_dir_all(out).map_err(io(out))?;
    let name = format!(
        "{}-{}.jsonl",
        stored.manifest.view,
        &stored.id.0.hex()[..12]
    );
    let path = out.join(name);
    let manifest = manifest_path(&path);
    put_once(
        &path,
        &std::fs::read(&stored.path).map_err(io(&stored.path))?,
    )?;
    let manifest_bytes =
        canonical_json(&stored.manifest).map_err(|source| OrchestratorError::Json {
            what: "dataset manifest".into(),
            source,
        })?;
    put_once(&manifest, &manifest_bytes)?;
    Ok(Exported {
        dataset: stored.id,
        path,
        manifest,
    })
}

/// Writes `bytes` to `to`, refusing to replace a different file.
fn put_once(to: &Path, bytes: &[u8]) -> Result<(), OrchestratorError> {
    match std::fs::read(to) {
        Ok(existing) if existing == bytes => return Ok(()),
        Ok(_) => {
            return Err(OrchestratorError::Refused(format!(
                "{} exists and holds something else; export into another directory",
                to.display()
            )))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(io(to)(e)),
    }
    std::fs::write(to, bytes).map_err(io(to))
}

/// How many examples a training run reads from the dataset at `path`: for a
/// chat dataset, the supervised assistant turns of its records (a dialogue is
/// trained one answer at a time); for any other, its lines.
///
/// # Errors
/// The file cannot be read or holds a line that is not JSON.
pub fn examples_in(path: &Path) -> std::io::Result<usize> {
    let text = std::fs::read_to_string(path)?;
    let mut examples = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        examples += match record.get("messages").and_then(serde_json::Value::as_array) {
            Some(messages) => messages
                .iter()
                .filter(|m| {
                    m.get("role").and_then(serde_json::Value::as_str) == Some("assistant")
                        && m.get("train") == Some(&serde_json::Value::Bool(true))
                })
                .count(),
            None => 1,
        };
    }
    Ok(examples)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dialogue is trained one answer at a time, so a run is sized by its
    /// answers, not its records.
    #[test]
    fn a_dialogue_is_as_many_examples_as_it_has_supervised_answers() {
        let path =
            std::env::temp_dir().join(format!("splinter-examples-{}.jsonl", std::process::id()));
        let turn = |role: &str, train: bool| serde_json::json!({"role": role, "content": "x", "train": train});
        let dialogue = serde_json::json!({"messages": [
            turn("system", false), turn("user", false), turn("assistant", true),
            turn("user", false), turn("assistant", true), turn("assistant", false)
        ]});
        let single =
            serde_json::json!({"messages": [turn("user", false), turn("assistant", true)]});
        let pair = serde_json::json!({"prompt": "q", "chosen": "a", "rejected": "b"});
        std::fs::write(&path, format!("{dialogue}\n\n{single}\n{pair}\n")).unwrap();
        assert_eq!(examples_in(&path).unwrap(), 4);
        std::fs::remove_file(&path).unwrap();
    }
}
