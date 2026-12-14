// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data curation in which every
// derived trajectory leads back to the trial it came from, for its clients.
// If your team needs expertise in curating agent trajectories for training,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter derive`: what is derived from a run's trials, through the
//! SDK's `factory::derive`, printed as the value with `--json` or `--yaml`.

use splinter_sdk::factory::derive::{
    self, CorrectionRequest, Corrections, Counterfactual, Exclusion,
};
use splinter_sdk::project::{self, ControllerCommand, Detached};
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{DeriveCommand, DeriveCorrectionsArgs};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// Runs one `derive` verb in the working directory's task repository.
pub fn derive(config: &Config, format: Format, command: DeriveCommand) -> Result<Exit, Error> {
    match command {
        DeriveCommand::Exclude {
            run,
            stage,
            slot,
            reason,
            reviewer,
        } => {
            let reviewer = reviewer.unwrap_or_else(|| config.jobs.owner.clone());
            let exclusion =
                derive::exclude(&config.working_dir, &run, &stage, &slot, &reason, &reviewer)
                    .map_err(refused)?;
            emit(format, &Excluded(exclusion));
        }
        DeriveCommand::Corrections(args) => return corrections(config, format, *args),
    }
    Ok(Exit::Ok)
}

/// `derive corrections`: the fork made, its stages carried out.
fn corrections(
    config: &Config,
    format: Format,
    args: DeriveCorrectionsArgs,
) -> Result<Exit, Error> {
    let request = correction_request(&args)?;
    let made = derive::corrections(
        &args.run,
        &args.out,
        &request,
        |repository, text, bound| {
            splinter_sdk::factory::resolve_text(config, repository, text, bound)
                .map_err(|e| e.to_string())
        },
        |resolved, out| match splinter_sdk::factory::carry_out(config, resolved, out) {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(e)) => Err(format!(
                "the derived run stopped: {e}; `splinter resume {}` continues it",
                out.display()
            )),
            Err(e) => Err(e.to_string()),
        },
    )
    .map_err(refused)?;
    emit(format, &Corrected(made));
    Ok(Exit::Ok)
}

/// `derive corrections --detach`: the fork made, its controller started as a
/// detached job of `controller`.
pub(crate) fn corrections_detached(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: &ControllerCommand,
    args: DeriveCorrectionsArgs,
) -> Result<Exit, Error> {
    let request = correction_request(&args)?;
    let jobs = splinter.jobs();
    let mut job = None;
    let made = derive::corrections(
        &args.run,
        &args.out,
        &request,
        |repository, text, bound| {
            splinter_sdk::factory::resolve_text(config, repository, text, bound)
                .map_err(|e| e.to_string())
        },
        |resolved, out| {
            job = Some(
                project::detach(config, &jobs, controller, resolved, out, None)
                    .map_err(|e| e.to_string())?,
            );
            Ok(())
        },
    )
    .map_err(refused)?;
    let job = job.ok_or_else(|| refused("the derived run was not carried out"))?;
    emit(
        format,
        &CorrectedDetached {
            corrections: made,
            job,
        },
    );
    Ok(Exit::Ok)
}

/// The request `args` make, a continuation seed drawn (and printed) when none
/// is given.
fn correction_request(args: &DeriveCorrectionsArgs) -> Result<CorrectionRequest, Error> {
    let seed = splinter_sdk::seed::resolve("seed", args.seed);
    let counterfactual = if args.solved_alone.is_empty() {
        None
    } else {
        let target = match args.target.clone().or_else(|| args.model.clone()) {
            Some(role) => role,
            None => stage_model(&args.run, &args.stage)?,
        };
        Some(Counterfactual {
            target,
            solved_alone: args.solved_alone.clone(),
            seed: splinter_sdk::seed::resolve("counterfactual-seed", None),
        })
    };
    Ok(CorrectionRequest {
        stage: args.stage.clone(),
        slots: args.slots.clone(),
        teacher: args.teacher.clone(),
        instruction: args.instruction.clone(),
        output_schema: args.output_schema.clone(),
        model: args.model.clone(),
        seed,
        counterfactual,
    })
}

/// The model role the attempt stage `stage` of `run` names.
fn stage_model(run: &std::path::Path, stage: &str) -> Result<String, Error> {
    let text = std::fs::read_to_string(run.join("recipe.yaml")).map_err(refused)?;
    let recipe = splinter_sdk::factory::graph::parse(&text).map_err(|e| refused(e.0.join("; ")))?;
    recipe
        .stages
        .iter()
        .find(|s| s.id == stage)
        .and_then(|s| s.params.get("model"))
        .and_then(|m| m.as_str())
        .map(str::to_owned)
        .ok_or_else(|| refused(format!("{stage} names no model; give --target")))
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct Corrected(Corrections);

impl Report for Corrected {
    fn human(&self) -> String {
        let mut out = format!(
            "{} continued {} trial(s) of {} in stage {}\n",
            self.0.run.display(),
            self.0.trials.len(),
            self.0.source.display(),
            self.0.stage
        );
        if let Some(dataset) = &self.0.dataset {
            out.push_str(&format!("counterfactual records in stage {dataset}\n"));
        }
        out
    }
}

/// The corrections made and the job that carries the derived run out.
#[derive(serde::Serialize)]
struct CorrectedDetached {
    corrections: Corrections,
    job: Detached,
}

impl Report for CorrectedDetached {
    fn human(&self) -> String {
        let mut out = Corrected(self.corrections.clone()).human();
        out.push_str(&self.job.human());
        out
    }
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct Excluded(Exclusion);

impl Report for Excluded {
    fn human(&self) -> String {
        format!(
            "excluded {} from datasets that read {} (exclusion {})\n",
            self.0.target,
            self.0.review.display(),
            self.0.id
        )
    }
}
