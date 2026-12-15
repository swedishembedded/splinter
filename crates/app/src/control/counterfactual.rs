// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A trial's counterfactuals changed through the SDK, each request the
//! operation its `splinter trajectories` verb performs: a counterfactual
//! made at the selected message and its run started as a detached job
//! (`branch`, `transform`, `correct`), one set beside its source
//! (`compare`), which side trains (`choose`), a model asked for proposals
//! (`propose`, a batch of one started detached) and a proposal accepted and
//! run (`accept`). The author is the machine configuration's owner name.

use std::path::Path;

use splinter_sdk::counterfactuals::{
    self, AcceptRequest, BatchMode, BatchRequest, Comparison, CounterfactualRequest, RunSettings,
    Side, Trains, Transformation, TransformationKind, DEFAULT_CONCURRENCY,
};
use splinter_sdk::jobs::Jobs;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::trajectories::TrialName;
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::Config;

use super::Outcome;
use crate::model::TrialKey;
use crate::sanitize::clean_line;

/// The model role that writes a generated correction's guidance unless a
/// command names another.
pub const TEACHER_ROLE: &str = "teacher";

/// What a counterfactual batch does to each trajectory it is asked over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchHow {
    /// A model proposes transformations, kept until a person accepts them.
    Propose {
        /// The model reference the proposing role is bound to.
        model: String,
    },
    /// A transformation that names no message is applied to each.
    Apply {
        /// The transformation.
        transformation: TransformationKind,
        /// Why, recorded with each counterfactual.
        reason: String,
    },
}

/// A counterfactual batch over the trajectories marked in the Trajectories
/// view (`splinter trajectories batch`), started as a detached job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CounterfactualBatchAsk {
    /// The trials, each resolved to the slot its own pass recorded it in.
    pub trials: Vec<TrialKey>,
    /// What is done to each.
    pub how: BatchHow,
}

/// What is asked of a trial's counterfactuals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CounterfactualAct {
    /// A counterfactual made and its run started as a detached job.
    Make {
        /// The trial.
        trial: TrialKey,
        /// What is done to its trajectory.
        transformation: Transformation,
        /// Why.
        reason: String,
        /// The role that writes a generated correction's guidance.
        teacher: Option<String>,
    },
    /// A counterfactual beside its source; the trial's latest when none is
    /// named.
    Compare {
        /// The trial.
        trial: TrialKey,
        /// The counterfactual, by its digest or a prefix of its hex.
        id: Option<String>,
    },
    /// Which side of a counterfactual trains; the trial's latest when none
    /// is named.
    Choose {
        /// The trial.
        trial: TrialKey,
        /// The counterfactual, by its digest or a prefix of its hex.
        id: Option<String>,
        /// What trains.
        trains: Trains,
        /// Why.
        reason: String,
    },
    /// A model asked for proposals about the trial, as a detached batch.
    Propose {
        /// The trial.
        trial: TrialKey,
        /// The model reference the proposing role is bound to.
        model: String,
    },
    /// A proposal about the trial accepted (its latest when none is named),
    /// one transformation of it or every one, each made and run.
    Accept {
        /// The trial.
        trial: TrialKey,
        /// The proposal, by its digest or a prefix of its hex.
        proposal: Option<String>,
        /// The transformation, by its place.
        index: Option<usize>,
    },
}

impl CounterfactualAct {
    /// The trial it concerns.
    #[must_use]
    pub fn trial(&self) -> &TrialKey {
        match self {
            Self::Make { trial, .. }
            | Self::Compare { trial, .. }
            | Self::Choose { trial, .. }
            | Self::Propose { trial, .. }
            | Self::Accept { trial, .. } => trial,
        }
    }

    /// What is being done, for the status line.
    #[must_use]
    pub fn what(&self) -> String {
        let label = self.trial().label();
        match self {
            Self::Make { transformation, .. } => {
                format!("making a {} of {label}", transformation.kind())
            }
            Self::Compare { .. } => format!("comparing a counterfactual of {label}"),
            Self::Choose { trains, .. } => {
                format!("choosing {} to train for {label}", trains.as_str())
            }
            Self::Propose { .. } => format!("asking for proposals about {label}"),
            Self::Accept { .. } => format!("accepting a proposal about {label}"),
        }
    }
}

fn text(e: impl ToString) -> String {
    clean_line(&e.to_string())
}

fn short(digest: &Digest) -> String {
    digest.hex().chars().take(12).collect()
}

/// The first hex digits of a digest written out, enough to tell it apart.
fn short_text(digest: &str) -> String {
    let hex = digest.split_once(':').map_or(digest, |(_, hex)| hex);
    hex.chars().take(12).collect()
}

/// The SDK's name of `trial` in the project `root`.
pub(super) fn name(root: &Path, trial: &TrialKey) -> Result<TrialName, String> {
    let run = root.join(&trial.run.0);
    let slot = crate::slots::slot_of(&run, trial)?;
    Ok(TrialName {
        run,
        stage: trial.stage.clone(),
        slot,
    })
}

/// The SDK's batch `ask` makes, each trial named by the slot its run
/// recorded it in.
///
/// # Errors
/// A trial is not in the slot index of its run.
pub fn batch_request(
    config: &Config,
    ask: &CounterfactualBatchAsk,
) -> Result<BatchRequest, String> {
    let selection = ask
        .trials
        .iter()
        .map(|trial| name(&config.working_dir, trial))
        .collect::<Result<Vec<_>, _>>()?;
    let mode = match &ask.how {
        BatchHow::Propose { model } => BatchMode::Propose {
            model: model.clone(),
        },
        BatchHow::Apply {
            transformation,
            reason,
        } => BatchMode::Apply {
            transformation: *transformation,
            reason: reason.clone(),
        },
    };
    Ok(BatchRequest {
        mode,
        selection,
        concurrency: DEFAULT_CONCURRENCY,
        author: config.jobs.owner.clone(),
        out: None,
    })
}

/// Starts the batch `ask` makes as a detached job of `controller`; what
/// was started, for the status line. Its progress is read from its run.
pub(super) fn start_batch(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    ask: &CounterfactualBatchAsk,
) -> Result<Outcome, String> {
    let request = batch_request(config, ask)?;
    let (plan, _) = counterfactuals::start_batch(
        config,
        &request,
        splinter_sdk::authoring::Launch::Detached { jobs, controller },
    )
    .map_err(text)?;
    let run = plan
        .run
        .strip_prefix(&config.working_dir)
        .unwrap_or(&plan.run);
    let mut said = format!(
        "counterfactual batch over {} trajectories started as a detached job into {}; its progress shows in the Trajectories view",
        plan.pending.len(),
        run.display()
    );
    if !plan.done.is_empty() {
        said.push_str(&format!("; {} done before", plan.done.len()));
    }
    if let Some((_, why)) = plan.refused.first() {
        said.push_str(&format!(
            "; {} refused, the first: {why}",
            plan.refused.len()
        ));
    }
    Ok(Outcome::Done(clean_line(&said)))
}

/// The counterfactual of `trial` that `id` names (its digest or a prefix of
/// its hex), else the trial's latest.
fn pick(config: &Config, trial: &TrialName, id: Option<&str>) -> Result<Digest, String> {
    let made = counterfactuals::counterfactuals(&config.working_dir, trial).map_err(text)?;
    let found = match id {
        Some(id) => made.iter().find(|s| {
            let id = id.trim_start_matches("sha256:");
            s.id.hex().starts_with(id)
        }),
        None => made.last(),
    };
    found.map(|s| s.id.clone()).ok_or_else(|| match id {
        Some(id) => format!("{id} is no counterfactual of this trial"),
        None => "this trial has no counterfactual: make one first (> branches, ! corrects)".into(),
    })
}

/// Performs `act` in the project of `config`; `controller` starts the runs
/// of what it makes, and why none can when there is none.
pub(super) fn perform(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: Result<&ControllerCommand, String>,
    act: &CounterfactualAct,
) -> Result<Outcome, String> {
    let root = &config.working_dir;
    let starts = matches!(
        act,
        CounterfactualAct::Make { .. }
            | CounterfactualAct::Propose { .. }
            | CounterfactualAct::Accept { .. }
    );
    let controller = match controller {
        Ok(controller) => Some(controller),
        Err(why) if starts => return Err(why),
        Err(_) => None,
    };
    let trial = name(root, act.trial())?;
    let controller = || controller.ok_or_else(|| "no controller can be started".to_owned());
    let author = config.jobs.owner.clone();
    match act {
        CounterfactualAct::Make {
            transformation,
            reason,
            teacher,
            ..
        } => {
            let request = CounterfactualRequest {
                trial,
                transformation: transformation.clone(),
                reason: reason.clone(),
                author,
                proposal: None,
            };
            start(config, jobs, controller()?, &request, teacher.clone()).map(Outcome::Done)
        }
        CounterfactualAct::Compare { id, .. } => {
            let id = pick(config, &trial, id.as_deref())?;
            let compared = counterfactuals::compare(root, &id).map_err(text)?;
            Ok(Outcome::Report {
                title: format!("{} beside its source", short(&id)),
                lines: comparison_lines(&compared),
                failed: false,
            })
        }
        CounterfactualAct::Choose {
            id, trains, reason, ..
        } => {
            let id = pick(config, &trial, id.as_deref())?;
            let chosen =
                counterfactuals::choose(root, &id, *trains, reason, &author).map_err(text)?;
            Ok(Outcome::Done(clean_line(&format!(
                "{} trains for {}: {} decisions appended to the review file",
                chosen.trains.as_str(),
                short(&id),
                chosen.lines.len()
            ))))
        }
        CounterfactualAct::Propose { model, .. } => {
            let request = BatchRequest {
                mode: BatchMode::Propose {
                    model: model.clone(),
                },
                selection: vec![trial],
                concurrency: 1,
                author,
                out: None,
            };
            let (plan, _) = counterfactuals::start_batch(
                config,
                &request,
                splinter_sdk::authoring::Launch::Detached {
                    jobs,
                    controller: controller()?,
                },
            )
            .map_err(text)?;
            Ok(Outcome::Done(clean_line(&format!(
                "proposals asked of {model} as a detached batch into {}; they show in the projected record (P) when it ends",
                plan.run
                    .strip_prefix(root)
                    .unwrap_or(&plan.run)
                    .display()
            ))))
        }
        CounterfactualAct::Accept {
            proposal, index, ..
        } => accept(
            config,
            jobs,
            controller()?,
            &trial,
            proposal.as_deref(),
            *index,
        ),
    }
}

/// Makes `request`'s counterfactual and starts its run, the seed drawn;
/// what was done, for the status line.
pub(super) fn start(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    request: &CounterfactualRequest,
    teacher: Option<String>,
) -> Result<String, String> {
    let seed = splinter_sdk::model::seed::draw().value();
    let settings = RunSettings {
        out: None,
        model: None,
        teacher,
        seed,
    };
    let started =
        counterfactuals::start(config, jobs, controller, request, &settings).map_err(text)?;
    let out = started
        .out
        .strip_prefix(&config.working_dir)
        .unwrap_or(&started.out)
        .display()
        .to_string();
    Ok(clean_line(&format!(
        "{} made as {}; its run started as job {} into {out}; drew the run's seed = {seed}; the original is unchanged",
        request.transformation.kind(),
        short(&started.committed.id),
        short_text(&started.job.job.spec.to_string())
    )))
}

fn accept(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    trial: &TrialName,
    proposal: Option<&str>,
    index: Option<usize>,
) -> Result<Outcome, String> {
    let root = &config.working_dir;
    let listed = counterfactuals::proposals(root, Some(trial)).map_err(text)?;
    let chosen = match proposal {
        Some(id) => {
            let id = id.trim_start_matches("sha256:");
            listed.iter().find(|s| s.proposal.id.hex().starts_with(id))
        }
        None => listed
            .iter()
            .rev()
            .find(|s| !s.proposal.transformations.is_empty()),
    }
    .ok_or("no proposal of this trial to accept: ask for some first (:propose-transforms MODEL)")?;
    let made = counterfactuals::accept(
        root,
        &AcceptRequest {
            proposal: chosen.proposal.id.clone(),
            index,
            author: config.jobs.owner.clone(),
        },
    )
    .map_err(text)?;
    let mut started = Vec::new();
    for committed in &made {
        let teacher = committed
            .derived
            .counterfactual
            .as_ref()
            .is_some_and(|c| c.transformation.kind() == TransformationKind::GenerateCorrection)
            .then(|| TEACHER_ROLE.to_owned());
        let settings = RunSettings {
            out: None,
            model: None,
            teacher,
            seed: splinter_sdk::model::seed::draw().value(),
        };
        let replay = counterfactuals::run_request(config, committed, &settings, &config.jobs.owner);
        splinter_sdk::trajectories::start_replay(config, jobs, controller, &replay)
            .map_err(text)?;
        started.push(short(&committed.id));
    }
    Ok(Outcome::Done(clean_line(&format!(
        "accepted proposal {}: made and started {}",
        short(&chosen.proposal.id),
        started.join(", ")
    ))))
}

fn side_lines(name: &str, side: &Side) -> Vec<String> {
    let tokens = side.tokens.map_or_else(
        || "tokens not recorded".to_owned(),
        |t| format!("{t} tokens"),
    );
    let mut lines = vec![format!(
        "{name}: {} {}: {} actions, {} messages, {tokens}, {}",
        side.trial.stage, side.trial.slot, side.actions, side.messages, side.verification
    )];
    lines.extend(side.steps.iter().map(|m| {
        let calls = if m.calls.is_empty() {
            String::new()
        } else {
            format!(" -> {}", m.calls.join(", "))
        };
        let pinned = if m.pinned {
            " (injected fault: its result is pinned, the call was not run)"
        } else {
            ""
        };
        format!("  {:>3} {:<6} {}{calls}{pinned}", m.step, m.role, m.text)
    }));
    lines
}

/// `compared` as lines: the original, then the derived execution.
fn comparison_lines(compared: &Comparison) -> Vec<String> {
    let at = compared
        .branch_point
        .map(|s| format!(" at step {s}"))
        .unwrap_or_default();
    let mut lines = vec![format!(
        "{}{at}; evidence {}; trains {}",
        compared.transformation,
        compared.evidence,
        compared.trains.map_or("not chosen", Trains::as_str)
    )];
    lines.push(String::new());
    lines.extend(side_lines("original", &compared.original));
    lines.push(String::new());
    match &compared.derived {
        Some(side) => lines.extend(side_lines("derived", side)),
        None => lines.push("derived: not run yet".into()),
    }
    lines.iter().map(|l| clean_line(l)).collect()
}
