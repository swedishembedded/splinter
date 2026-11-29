// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! A rollout pass as an arm runs it: an `attempt.collect` stage's
//! parameters with its model role resolved and the stages whose solved
//! tasks it leaves out, or an evaluation's arm.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Serialize;
use splinter_core::factory::task::TaskRef;
use splinter_core::factory::trial::{RunBudget, TimeoutPolicy};

use super::rollout::trials_of;
use super::{stage_error, Factory, RunError};
use crate::ops::{AttemptParams, Hint};
use crate::plan::PlannedStage;
use crate::recipe::ModelRef;

/// Which tasks a pass takes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TaskSelector {
    /// Only the tasks with no verified success in any of these stages,
    /// frozen when the pass starts.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unsolved_by: Vec<String>,
    /// Only the tasks with a verified success in one of these stages (an
    /// `oracle` stage: the tasks whose reference solution passes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub solved_by: Vec<String>,
    /// Only the tasks this stage attempted and never solved: the failed
    /// attempts a fork correction continues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuing: Option<String>,
    /// The stage whose fork points also admit a task this stage solved in another attempt: its failed
    /// attempt is continued when a fork point was written for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub briefed_by: Option<String>,
    /// Only these task ids.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ids: Vec<String>,
}

/// A pass as an arm runs it: an `attempt.collect` stage's parameters with
/// its model resolved and the stages whose solved tasks it leaves out, or an
/// evaluation's arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutPass {
    /// The slot namespace of its attempts (the stage's id).
    pub name: String,
    /// The agent adapter.
    pub agent: String,
    /// The agent's own arguments.
    pub args: Vec<String>,
    /// Files the arguments refer to.
    pub files: Vec<String>,
    /// The model, unless the agent brings its own.
    pub model: Option<ModelRef>,
    /// A system prompt file appended to the agent's own.
    pub system_prompt: Option<String>,
    /// Environment variables for the agent.
    pub environment_variables: BTreeMap<String, String>,
    /// The environment file.
    pub environment: String,
    /// Which tasks.
    pub tasks: TaskSelector,
    /// Attempts per task.
    pub attempts: u32,
    /// Attempts run at once.
    pub concurrency: u32,
    /// The per-trial budget.
    pub budget: Option<RunBudget>,
    /// The timeout policy.
    pub timeout_policy: TimeoutPolicy,
    /// Extra attempts the infrastructure's failures may take.
    pub retries: u32,
    /// The seed attempt seeds are drawn from.
    pub seed: u64,
    /// Played by people.
    pub interactive: bool,
    /// A hinted pass.
    pub hint: Option<Hint>,
    /// The harness every attempt runs, when not the agent's conversation.
    pub harness: Option<String>,
    /// A harness the run made (a search's candidate) that every attempt
    /// runs instead: read from this file, published to the worker as
    /// `harness/<its file name>`.
    pub made_harness: Option<PathBuf>,
}

/// The pass an `attempt.collect` stage runs.
pub(crate) fn pass(factory: &Factory<'_>, stage: &PlannedStage) -> Result<RolloutPass, RunError> {
    let params: AttemptParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let model =
        params
            .model
            .as_deref()
            .map(|role| {
                factory.resolved.model(role).cloned().ok_or_else(|| {
                    stage_error(&stage.key, format!("model role {role} is not bound"))
                })
            })
            .transpose()?;
    Ok(RolloutPass {
        name: stage.key.clone(),
        args: crate::sampling::args(&params.agent, params.args, params.sampling.as_ref())
            .map_err(|e| stage_error(&stage.key, e))?,
        agent: params.agent,
        files: params.files,
        model,
        system_prompt: params.system_prompt,
        environment_variables: params.environment_variables,
        environment: params.environment,
        tasks: TaskSelector {
            continuing: stage.source("continue_from").map(str::to_owned),
            briefed_by: stage.source("briefs").map(str::to_owned),
            solved_by: stage
                .sources("solved_by")
                .into_iter()
                .map(str::to_owned)
                .collect(),
            unsolved_by: stage
                .sources("unsolved_by")
                .into_iter()
                .map(str::to_owned)
                .collect(),
            ids: params.tasks,
        },
        attempts: params.attempts,
        concurrency: params.concurrency,
        budget: params.budget,
        timeout_policy: params.timeout_policy,
        retries: params.retries,
        seed: params.seed,
        interactive: params.interactive,
        hint: params.hint,
        harness: params.harness,
        made_harness: None,
    })
}

/// The `tasks.pin` stage feeding `stage`.
pub(crate) fn pin(stage: &PlannedStage) -> Result<&str, RunError> {
    stage
        .source("tasks")
        .ok_or_else(|| stage_error(&stage.key, "its tasks come from no stage"))
}

/// The tasks of `tasks` that `selector` selects, in order: the named ones,
/// or those no `unsolved_by` stage solved; of those only the ones a
/// `solved_by` stage solved, and, continuing a stage, only the ones it
/// attempted and never solved.
pub(crate) fn select<'t>(
    factory: &Factory<'_>,
    selector: &TaskSelector,
    tasks: &'t [TaskRef],
) -> Result<Vec<&'t TaskRef>, RunError> {
    let solved_in = |stages: &[String]| -> Result<BTreeSet<String>, RunError> {
        let mut solved = BTreeSet::new();
        for upstream in stages {
            factory.product(upstream)?;
            for trial in trials_of(&factory.view(upstream))? {
                if trial.verified_success() {
                    solved.insert(trial.task);
                }
            }
        }
        Ok(solved)
    };
    let mut selected: Vec<&TaskRef> = if selector.ids.is_empty() {
        let solved = solved_in(&selector.unsolved_by)?;
        tasks.iter().filter(|t| !solved.contains(&t.id)).collect()
    } else {
        let wanted: BTreeSet<&str> = selector.ids.iter().map(String::as_str).collect();
        tasks
            .iter()
            .filter(|t| wanted.contains(t.id.as_str()))
            .collect()
    };
    if !selector.solved_by.is_empty() {
        let proven = solved_in(&selector.solved_by)?;
        selected.retain(|t| proven.contains(&t.id));
    }
    if let Some(from) = &selector.continuing {
        factory.product(from)?;
        let trials = trials_of(&factory.view(from))?;
        let solved: BTreeSet<&str> = trials
            .iter()
            .filter(|t| t.verified_success())
            .map(|t| t.task.as_str())
            .collect();
        let briefs = match &selector.briefed_by {
            Some(stage) => {
                factory.product(stage)?;
                Some(factory.view(stage))
            }
            None => None,
        };
        let failed: BTreeSet<&str> = trials
            .iter()
            .filter(|t| !t.verified_success() && t.trace.is_some())
            .map(|t| t.task.as_str())
            .filter(|t| {
                !solved.contains(t)
                    || briefs
                        .as_ref()
                        .is_some_and(|b| super::fork::fork_point(b, t).is_ok())
            })
            .collect();
        selected.retain(|t| failed.contains(t.id.as_str()));
    }
    Ok(selected)
}
