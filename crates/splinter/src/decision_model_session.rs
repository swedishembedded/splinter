// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements specialised decision models trained on a
// person's reviews and released only on measured decision quality, for its
// clients. If your team needs expertise in curating training data at scale,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter curation train-decision-model`, `release-decision-model` and
//! `decision-models`: argument handling and output only; the work is
//! `splinter_sdk::curation`'s.

use std::fmt::Write as _;

use serde::Serialize;
use splinter_sdk::authoring::{Launch, Started};
use splinter_sdk::curation::{
    self, DecisionModelOutcome, DecisionModelRelease, DecisionReleaseRequest,
    DecisionTrainingRequest, PlannedDecisionTraining, StartedDecisionTraining,
};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::TrainerArgs;
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// What `train-decision-model` was asked.
pub struct Training {
    /// The curation policy.
    pub policy: String,
    /// The training settings.
    pub trainer: TrainerArgs,
    /// The share of examples held for validation.
    pub validation_share: f64,
    /// The split's seed, when given.
    pub split_seed: Option<u64>,
    /// Plan only.
    pub plan: bool,
}

#[derive(Serialize)]
struct TrainReport {
    #[serde(flatten)]
    planned: PlannedDecisionTraining,
    seed: u64,
    split_seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<StartedDecisionTraining>,
}

/// `curation train-decision-model`.
pub fn train(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    asked: Training,
) -> Result<Exit, Error> {
    let seed = splinter_sdk::seed::resolve("seed", asked.trainer.seed);
    let split_seed = splinter_sdk::seed::resolve("split-seed", asked.split_seed);
    let request = DecisionTrainingRequest {
        policy: asked.policy,
        form: asked.trainer.form(String::new(), seed),
        validation_share: asked.validation_share,
        split_seed,
    };
    let planned = curation::plan_decision_model(config, &request)?;
    let started = if asked.plan {
        None
    } else {
        let jobs = splinter.jobs();
        let controller = controller.ok_or_else(|| {
            Error::Refused(
                "this executable cannot name itself, so no controller can be started as a job"
                    .into(),
            )
        })?;
        Some(curation::start_decision_training(
            config,
            &request,
            &planned,
            Launch::Detached {
                jobs: &jobs,
                controller,
            },
        )?)
    };
    emit(
        format,
        &TrainReport {
            planned,
            seed,
            split_seed,
            started,
        },
    );
    Ok(Exit::Ok)
}

impl Report for TrainReport {
    fn human(&self) -> String {
        let plan = &self.planned.plan;
        let mut out = format!(
            "decision model {} of policy {} from {} (seed {}, split seed {})\n",
            plan.dir.display(),
            plan.policy.name,
            plan.base,
            self.seed,
            self.split_seed
        );
        for line in &self.planned.brain {
            let _ = writeln!(out, "  brain: {line}");
        }
        match &self.started {
            None => {
                out.push_str("the recipe it runs:\n");
                for line in plan.recipe.lines() {
                    let _ = writeln!(out, "  {line}");
                }
            }
            Some(started) => {
                let _ = writeln!(
                    out,
                    "{} training and {} validation records in {}",
                    started.dataset.train,
                    started.dataset.validation,
                    plan.dataset.display()
                );
                if let Started::Detached(detached) = &started.started {
                    let _ = writeln!(
                        out,
                        "training run {} launched as job {}",
                        plan.run.display(),
                        detached.job.spec.as_str()
                    );
                }
                let _ = writeln!(
                    out,
                    "once it ends: splinter curation release-decision-model --policy {} --model {} \
                     --run LABELLED --stage STAGE",
                    plan.policy.name,
                    plan.dir.display()
                );
            }
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Released(DecisionModelOutcome);

/// `curation release-decision-model`: exit 1 when the candidate is not
/// released.
pub fn release(
    config: &Config,
    format: Format,
    request: &DecisionReleaseRequest,
) -> Result<Exit, Error> {
    let outcome = curation::release_decision_model(config, request)?;
    let released = outcome.released.is_some();
    emit(format, &Released(outcome));
    Ok(if released { Exit::Ok } else { Exit::Failed })
}

impl Report for Released {
    fn human(&self) -> String {
        let o = &self.0;
        let mut out = format!(
            "{} calibrated on {} labelled trajectories\n",
            o.reference, o.calibration.measured.labelled
        );
        match &o.comparison.current {
            Some(current) => {
                let _ = writeln!(
                    out,
                    "  current {}: {}",
                    current.binding,
                    if current.meets() {
                        "meets every criterion".to_owned()
                    } else {
                        current.shortfalls.join("; ")
                    }
                );
            }
            None => out.push_str("  no current decision model is calibrated under the policy\n"),
        }
        match &o.released {
            Some(release) => {
                let _ = writeln!(
                    out,
                    "released as policy {}'s decision model",
                    release.policy.name
                );
            }
            None => {
                out.push_str("not released:\n");
                for reason in &o.comparison.reasons {
                    let _ = writeln!(out, "  {reason}");
                }
            }
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Releases(Vec<DecisionModelRelease>);

/// `curation decision-models`.
pub fn list(config: &Config, format: Format, policy: &str) -> Result<Exit, Error> {
    let (found, _) = curation::curation_policy(&config.working_dir, policy)
        .map_err(|e| Error::Refused(e.to_string()))?;
    let releases = curation::decision_models(&config.working_dir, &found.name)
        .map_err(|e| Error::Refused(e.to_string()))?;
    emit(format, &Releases(releases));
    Ok(Exit::Ok)
}

impl Report for Releases {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no decision model released\n".to_owned();
        }
        self.0
            .iter()
            .map(|r| {
                format!(
                    "{} {} from {} by {}\n",
                    r.at,
                    r.model,
                    r.run.display(),
                    r.author
                )
            })
            .collect()
    }
}
