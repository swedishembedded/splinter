// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The projection preview: a trial's record as a dataset would write it,
//! through the dataset build's own projection
//! (`run::dataset::trial_record`), with what it supervises, its length in
//! the target's tokens, its validation and its evidence class.
//!
//! The record's line is the one the build writes for the trial, byte for
//! byte, under the same settings. What only a dataset decides across its
//! records (the validation split, `per_task`, a negative control) is not
//! previewed: a preview of a dataset that builds a control is refused.
//!
//! The rendered chat template and its per-token loss mask are brain's: its
//! dataset check renders the record with the target's chat template and
//! tokenizer in the dataset's reasoning mode and returns, per example, its
//! runs of one loss-mask value ([`Preview::rendered`]), which expand to the
//! trainer's exact per-token mask. A trainer that renders nothing (no brain
//! configured, or one that predates rendering) leaves the mask per message,
//! with why ([`Preview::template_unavailable`]).

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_data::refine::{Origin, StructuralProblem};
use splinter_data::{Objective, RecordBody};

use super::{read_log, recorded, RefineError, TrialName};
use crate::ops::{Continued, ProjectParams, Supervise};
use crate::recipe::ModelRef;
use crate::refine::{
    replay, CausalReport, DerivedTrajectory, Disposition, EvidenceClass, MessageId, Refinement,
};
use crate::resolve::Resolved;
use crate::run::dataset::trial_record::{project_trial, Attempted, Refining, Settings};
use crate::run::dataset::RunPlan;
use crate::training::{RenderedLine, Trainer};

/// Which trajectory of a trial is previewed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Subject {
    /// The recorded trajectory as it is.
    Original,
    /// The recorded trajectory under its effective dispositions, before
    /// they are committed.
    Draft,
    /// A derived trajectory of it.
    Derived(Digest),
}

/// The dataset settings a preview projects under.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreviewSettings {
    /// `native-sft` or `portable-sft`.
    pub projection: String,
    /// Which actions are supervised.
    pub supervise: Supervise,
    /// How a continued attempt is written.
    pub continued: Continued,
    /// Whether the record keeps the target's reasoning.
    pub thinking: bool,
    /// The model the record is for, whose tokenizer counts it.
    pub target: ModelRef,
    /// The longest record the dataset keeps, in the target's tokens.
    pub max_block: Option<u64>,
    /// The attempt stages that ran continued tasks' later steps alone.
    pub solved_alone: Vec<String>,
    /// The evidence classes the dataset admits.
    pub admit: Vec<EvidenceClass>,
}

impl PreviewSettings {
    /// The settings of a dataset for `target` that names nothing else.
    #[must_use]
    pub fn new(target: ModelRef) -> Self {
        Self {
            projection: "native-sft".into(),
            supervise: Supervise::All,
            continued: Continued::Context,
            thinking: false,
            target,
            max_block: None,
            solved_alone: Vec::new(),
            admit: EvidenceClass::DEFAULT_ADMITTED.to_vec(),
        }
    }

    /// The settings of the `dataset.project` stage `stage` of `resolved`.
    ///
    /// # Errors
    /// No such stage, it is not an SFT dataset of attempts, it builds a
    /// negative control, or its target is not bound.
    pub fn of_dataset(resolved: &Resolved, stage: &str) -> Result<Self, RefineError> {
        let planned = resolved
            .plan
            .stage(stage)
            .ok_or_else(|| RefineError::one(format!("the run's recipe has no stage {stage}")))?;
        let params: ProjectParams = planned.params().map_err(|e| {
            RefineError::one(format!("{stage} is not a dataset.project stage: {e}"))
        })?;
        if params.objective != "sft" || planned.sources("attempts").is_empty() {
            return Err(RefineError::one(format!(
                "{stage} is not an sft dataset of attempts; only those are previewed"
            )));
        }
        if params.control.is_some() {
            return Err(RefineError::one(format!(
                "{stage} builds a negative control, which draws across its records; a record of \
                 it is not previewed alone"
            )));
        }
        let target = resolved.model(&params.target).cloned().ok_or_else(|| {
            RefineError::one(format!("model role {} is not bound", params.target))
        })?;
        Ok(Self {
            projection: params.projection,
            supervise: params.supervise,
            continued: params.continued,
            thinking: params.thinking,
            target,
            max_block: params.max_block,
            solved_alone: planned
                .sources("solved_alone")
                .into_iter()
                .map(str::to_owned)
                .collect(),
            admit: params
                .admit
                .unwrap_or_else(|| EvidenceClass::DEFAULT_ADMITTED.to_vec()),
        })
    }
}

/// What to preview.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreviewRequest {
    /// The trial.
    pub trial: TrialName,
    /// Which of its trajectories.
    pub subject: Subject,
    /// Under which settings.
    pub settings: PreviewSettings,
}

/// One message of a previewed record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreviewMessage {
    /// Its index in the record.
    pub index: usize,
    /// Its role.
    pub role: String,
    /// Where it came from.
    pub origin: Origin,
    /// The recorded message it renders, when it renders one.
    pub message_id: Option<MessageId>,
    /// Whether it is in the loss.
    pub supervised: bool,
    /// The disposition a person gave the message, when one did.
    pub disposition: Option<Disposition>,
    /// What it says, as the record renders it.
    pub content: String,
    /// The tool calls it makes, in order.
    pub tool_calls: Vec<PreviewCall>,
}

/// A tool call of a previewed message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewCall {
    /// The tool called.
    pub name: String,
    /// Its arguments, the JSON text the record holds.
    pub arguments: String,
}

/// A record's length in the target's tokens, as brain counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCounts {
    /// The record before the refinement (the same record when none).
    pub original: u64,
    /// The projected record.
    pub projected: u64,
    /// Of the projected record, the supervised tokens; absent when not
    /// counted.
    pub supervised: Option<u64>,
    /// Of the projected record, the context tokens; absent when not counted.
    pub context: Option<u64>,
}

/// A previewed record's validation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Validation {
    /// Its structural problems; none for a sound record.
    pub structural: Vec<StructuralProblem>,
    /// Its causal validation; empty when nothing was refined.
    pub causal: CausalReport,
    /// Its evidence class.
    pub evidence: EvidenceClass,
    /// Whether a verified replay of the derived trajectory is recorded;
    /// absent for a trajectory that is not a derived one.
    pub replayed: Option<bool>,
}

/// A trial's record as a dataset would write it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Preview {
    /// The trial.
    pub trial: TrialName,
    /// Its task.
    pub task: String,
    /// Its trace.
    pub trace: Digest,
    /// What was previewed.
    pub subject: Subject,
    /// The settings.
    pub settings: PreviewSettings,
    /// The record's messages, in order, each with its supervision.
    pub messages: Vec<PreviewMessage>,
    /// The recorded messages the refinement omitted.
    pub omitted: Vec<MessageId>,
    /// Messages of the record before the refinement.
    pub original_messages: usize,
    /// Messages of the record omitted by the refinement.
    pub omitted_messages: usize,
    /// Messages of the projected record in the loss.
    pub supervised_messages: usize,
    /// Messages of the projected record that are context.
    pub context_messages: usize,
    /// Its length in the target's tokens; absent when not counted.
    pub tokens: Option<TokenCounts>,
    /// Why the tokens were not counted, when they were not.
    pub tokens_unavailable: Option<String>,
    /// The training record, exactly as the dataset writes it.
    pub line: String,
    /// For each message, whether it is in the loss.
    pub loss_mask: Vec<bool>,
    /// The projected record as the trainer trains on it, rendered by the
    /// target's chat template and tokenizer: each example's runs of one
    /// loss-mask value; absent when not rendered.
    pub rendered: Option<RenderedLine>,
    /// Why the record was not rendered, when it was not: the mask is then
    /// `loss_mask`, per message.
    pub template_unavailable: Option<String>,
    /// Its validation.
    pub validation: Validation,
    /// What the dataset would exclude it for (`reason`, `detail`); empty
    /// when it would be admitted.
    pub exclusions: Vec<(String, String)>,
}

/// Why a preview could not be made.
#[derive(Debug, thiserror::Error)]
pub enum PreviewError {
    /// The trial or the refinement cannot be read or honoured.
    #[error(transparent)]
    Refine(#[from] RefineError),
    /// The projection makes no record of the trial.
    #[error("{reason}: {detail}")]
    NoRecord {
        /// The reason code a dataset excludes it with.
        reason: String,
        /// What exactly.
        detail: String,
    },
}

/// `request`'s trial of the run `resolved` was started from, projected as
/// the dataset build projects it; its tokens counted by `trainer` when one
/// is given. The project `project` holds the annotations and derived
/// trajectories.
///
/// # Errors
/// The trial or the derived trajectory cannot be read, the refinement asks
/// what the record cannot honour, or the projection makes no record.
pub fn preview(
    resolved: &Resolved,
    project: &Path,
    request: &PreviewRequest,
    trainer: Option<&dyn Trainer>,
) -> Result<Preview, PreviewError> {
    let name = &request.trial;
    let found = recorded(name)?;
    let log = read_log(project)?;
    let (refinement, replayed) = match &request.subject {
        Subject::Original => (None, None),
        Subject::Draft => (
            Some(Refinement {
                dispositions: log.effective(&found.trace),
                edits: Vec::new(),
            }),
            None,
        ),
        Subject::Derived(id) => {
            let derived = DerivedTrajectory::load(project, id).map_err(RefineError::one)?;
            if derived.source.trace != found.trace {
                return Err(RefineError::one(format!(
                    "the derived trajectory {id} was made from {}, not this trial's trace",
                    derived.source.trace
                ))
                .into());
            }
            if derived.counterfactual.is_some() {
                return Err(RefineError::one(format!(
                    "{id} is a counterfactual: it trains as the record of its run, not as a \
                     refinement of this trial (compare it with its source, or preview the trial its \
                     run made)"
                ))
                .into());
            }
            let passed = log
                .replays(id)
                .any(|event| replay::verified(project, event).is_ok_and(|ok| ok));
            (Some(derived.refinement), Some(passed))
        }
    };
    let settings = &request.settings;
    let solved_alone = settings.solved_alone.iter().any(|stage| {
        crate::view::read_trials(&name.run.join(stage)).is_ok_and(|trials| {
            trials
                .flatten()
                .any(|t| t.task == found.trial.task && t.verified_success())
        })
    });
    let plan = RunPlan {
        plan: &resolved.plan,
        run: &name.run,
    };
    let projected = project_trial(
        &Attempted {
            plan,
            stage: &name.stage,
            pass: &name.stage,
        },
        &found.trial,
        &Settings {
            projection: &settings.projection,
            supervise: settings.supervise,
            continued: settings.continued,
            thinking: settings.thinking,
        },
        solved_alone,
        refinement.as_ref().map(|refinement| Refining {
            refinement,
            replay_passed: replayed == Some(true),
        }),
    )
    .map_err(|(reason, detail)| PreviewError::NoRecord { reason, detail })?;
    let line = splinter_data::dataset_line(Objective::Sft, &projected.record).map_err(|e| {
        PreviewError::NoRecord {
            reason: "unwritable".into(),
            detail: e.to_string(),
        }
    })?;
    let before = projected
        .refined
        .as_ref()
        .map_or(&projected.record, |r| &r.before);
    let before_line = splinter_data::dataset_line(Objective::Sft, before).map_err(|e| {
        PreviewError::NoRecord {
            reason: "unwritable".into(),
            detail: e.to_string(),
        }
    })?;
    let dispositions = refinement.map(|r| r.dispositions).unwrap_or_default();
    let origins = match &projected.refined {
        Some(refined) => refined.origins.clone(),
        None => projected
            .steps
            .message_steps(&projected.record.body)
            .into_iter()
            .map(|s| s.map_or(Origin::Projection, Origin::Step))
            .collect(),
    };
    let RecordBody::Chat { messages, .. } = &projected.record.body else {
        return Err(PreviewError::NoRecord {
            reason: "not_a_chat".into(),
            detail: "the projection made a record that is not a conversation".into(),
        });
    };
    let shown: Vec<PreviewMessage> = messages
        .iter()
        .zip(&origins)
        .enumerate()
        .map(|(index, (m, origin))| {
            let step = match origin {
                Origin::Step(step) => Some(*step),
                Origin::Edit(_) | Origin::Projection => None,
            };
            PreviewMessage {
                index,
                role: m.role.clone(),
                origin: *origin,
                message_id: step.map(|s| MessageId::new(found.trace.clone(), s)),
                supervised: m.train,
                disposition: step.and_then(|s| dispositions.get(&s).copied()),
                content: m.content.clone(),
                tool_calls: m
                    .tool_calls
                    .iter()
                    .map(|c| PreviewCall {
                        name: c.function.name.clone(),
                        arguments: c.function.arguments.clone(),
                    })
                    .collect(),
            }
        })
        .collect();
    let omitted_steps: BTreeSet<u64> = dispositions
        .iter()
        .filter(|(_, d)| **d == Disposition::Omit)
        .map(|(s, _)| *s)
        .collect();
    let before_steps = projected.steps.message_steps(&before.body);
    let omitted_messages = before_steps
        .iter()
        .filter(|s| s.is_some_and(|s| omitted_steps.contains(&s)))
        .count();
    let original_messages = match &before.body {
        RecordBody::Chat { messages, .. } => messages.len(),
        _ => 0,
    };
    let measured = measured(trainer, settings, before_line, &line);
    let (structural, causal, evidence) = match &projected.refined {
        Some(r) => (r.problems.clone(), r.causal.clone(), r.evidence),
        None => (Vec::new(), CausalReport::default(), EvidenceClass::Original),
    };
    let mut exclusions = Vec::new();
    if !structural.is_empty() {
        exclusions.push((
            "invalid_refinement".to_owned(),
            format!("{} structural problem(s)", structural.len()),
        ));
    }
    if !found.trial.verified_success() && evidence != EvidenceClass::VerifiedDerived {
        exclusions.push((
            "not_a_success".to_owned(),
            "the trial did not pass, and no verified replay of a refinement that changed what ran stands for it"
                .to_owned(),
        ));
    }
    if !settings.admit.contains(&evidence) {
        exclusions.push((
            format!("not_admitted:{evidence}"),
            format!("its evidence class is {evidence}"),
        ));
    }
    if let (Some(limit), Some(counted)) = (settings.max_block, measured.tokens) {
        if counted.projected > limit {
            exclusions.push((
                "longer_than_max_block".to_owned(),
                format!("{} tokens where max_block is {limit}", counted.projected),
            ));
        }
    }
    let supervised_messages = shown.iter().filter(|m| m.supervised).count();
    Ok(Preview {
        trial: name.clone(),
        task: found.trial.task.clone(),
        trace: found.trace.clone(),
        subject: request.subject.clone(),
        settings: settings.clone(),
        loss_mask: shown.iter().map(|m| m.supervised).collect(),
        context_messages: shown.len() - supervised_messages,
        supervised_messages,
        messages: shown,
        omitted: omitted_steps
            .iter()
            .map(|s| MessageId::new(found.trace.clone(), *s))
            .collect(),
        original_messages,
        omitted_messages,
        tokens: measured.tokens,
        tokens_unavailable: measured.tokens_unavailable,
        line,
        rendered: measured.rendered,
        template_unavailable: measured.template_unavailable,
        validation: Validation {
            structural,
            causal,
            evidence,
            replayed,
        },
        exclusions,
    })
}

/// What the trainer measured of a previewed record: its tokens and its
/// rendering, each absent with why when not had.
struct Measured {
    tokens: Option<TokenCounts>,
    tokens_unavailable: Option<String>,
    rendered: Option<RenderedLine>,
    template_unavailable: Option<String>,
}

/// The record before the refinement (`before`) and the projected one
/// (`line`) measured by `trainer` for the target of `settings`: rendered in
/// the dataset's reasoning mode when the trainer renders (their counts then
/// come with the rendering), else counted alone, the rendering's absence
/// said.
fn measured(
    trainer: Option<&dyn Trainer>,
    settings: &PreviewSettings,
    before: String,
    line: &str,
) -> Measured {
    let Some(trainer) = trainer else {
        return Measured {
            tokens: None,
            tokens_unavailable: Some(
                "no brain service is configured to count the target's tokens".to_owned(),
            ),
            rendered: None,
            template_unavailable: Some(
                "no brain service is configured to render the record with the target's chat \
                 template; the mask is given per message"
                    .to_owned(),
            ),
        };
    };
    let lines = [before, line.to_owned()];
    let not_rendered = match trainer.render_lines(&settings.target, &lines, settings.thinking) {
        Ok(rendered) => match <[_; 2]>::try_from(rendered) {
            Ok([Ok(original), Ok(projected)]) => {
                return Measured {
                    tokens: Some(TokenCounts {
                        original: original.tokens.total,
                        projected: projected.tokens.total,
                        supervised: projected.tokens.supervised,
                        context: projected.tokens.context,
                    }),
                    tokens_unavailable: None,
                    template_unavailable: projected.omitted_bytes.map(|bytes| {
                        format!(
                            "the rendering would take {bytes} bytes, more than brain returns; \
                             the mask is given per message"
                        )
                    }),
                    rendered: Some(projected).filter(|p| p.omitted_bytes.is_none()),
                };
            }
            Ok([Err(why), _] | [_, Err(why)]) => why,
            Err(_) => "the trainer rendered another number of records".to_owned(),
        },
        Err(e) => e.to_string(),
    };
    let template_unavailable = Some(format!("{not_rendered}; the mask is given per message"));
    match trainer.measure_tokens(&settings.target, &lines) {
        Ok(counts) if counts.len() == 2 => Measured {
            tokens: Some(TokenCounts {
                original: counts[0].total,
                projected: counts[1].total,
                supervised: counts[1].supervised,
                context: counts[1].context,
            }),
            tokens_unavailable: None,
            rendered: None,
            template_unavailable,
        },
        Ok(_) => Measured {
            tokens: None,
            tokens_unavailable: Some("the trainer counted another number of records".into()),
            rendered: None,
            template_unavailable,
        },
        Err(e) => Measured {
            tokens: None,
            tokens_unavailable: Some(e.to_string()),
            rendered: None,
            template_unavailable,
        },
    }
}
