// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in curating
// agent tasks for training and evaluation, you can procure our services by
// sending an email to info@swedishembedded.com.

//! `tasks import`, `tasks proposals`, `tasks admit`, `tasks reject` and
//! `tasks vary`, and `dataset train`: argument handling and output only; the
//! work is `splinter_sdk::authoring::proposals`' and
//! `splinter_sdk::training_form`'s.

use serde::Serialize;
use splinter_sdk::authoring::proposals::{
    self, short, Admitted, Decision, ImportSource, Listed, Origin, Proposed, Standing,
    VariantsPlan, VariantsRequest,
};
use splinter_sdk::authoring::{Launch, Started};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{AdmitArgs, ImportTasksArgs, ProposalsArgs, RejectArgs, VaryArgs};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// `tasks import`.
pub fn import(config: &Config, format: Format, args: ImportTasksArgs) -> Result<Exit, Error> {
    let source = match (args.run, args.stage) {
        (Some(run), Some(stage)) => ImportSource::Stage {
            run: config.working_dir.join(run),
            stage,
        },
        _ => ImportSource::Directories(
            args.dirs
                .iter()
                .map(|d| config.working_dir.join(d))
                .collect(),
        ),
    };
    let proposed = proposals::import_tasks(&config.working_dir, &source)?;
    emit(format, &proposed);
    Ok(Exit::Ok)
}

impl Report for Proposed {
    fn human(&self) -> String {
        let mut out = format!(
            "{} task{} proposed, {} proposed before, {} refused\n",
            self.proposed.len(),
            if self.proposed.len() == 1 { "" } else { "s" },
            self.known.len(),
            self.refused.len()
        );
        for p in self.proposed.iter().chain(&self.known) {
            out.push_str(&format!("  {}  {}\n", short(&p.proposal), p.id));
        }
        for r in &self.refused {
            out.push_str(&format!("  refused {}: {}\n", r.path.display(), r.reason));
        }
        if !self.proposed.is_empty() {
            out.push_str(
                "inspect each (`splinter tasks proposals`), then `splinter tasks admit PROPOSAL` \
                 or `splinter tasks reject PROPOSAL --reason TEXT`\n",
            );
        }
        out
    }
}

/// What `tasks proposals` lists.
#[derive(Serialize)]
struct ProposalList {
    proposals: Vec<Listed>,
}

/// `tasks proposals`.
pub fn list(config: &Config, format: Format, args: &ProposalsArgs) -> Result<Exit, Error> {
    let proposals = proposals::proposals(&config.working_dir)?
        .into_iter()
        .filter(|l| args.all || l.standing == Standing::Proposed)
        .collect();
    emit(format, &ProposalList { proposals });
    Ok(Exit::Ok)
}

impl Report for ProposalList {
    fn human(&self) -> String {
        if self.proposals.is_empty() {
            return "no task is proposed\n".into();
        }
        let mut out = String::new();
        for l in &self.proposals {
            let standing = match &l.standing {
                Standing::Proposed => "proposed".to_owned(),
                Standing::Admitted { collection, task } => {
                    format!("admitted as {collection}:{task}")
                }
                Standing::Rejected { reason } => format!("rejected: {reason}"),
            };
            let origin = match &l.proposal.origin {
                Origin::Directory { path } => path.clone(),
                Origin::Stage { run, stage } => format!("{run} stage {stage}"),
            };
            out.push_str(&format!(
                "{}  {}  {standing}\n  family {}, from {origin}\n  {}\n",
                short(&l.proposal.proposal),
                l.proposal.id,
                l.proposal.family.as_deref().unwrap_or("none"),
                l.path.display()
            ));
        }
        out
    }
}

/// `tasks admit`.
pub fn admit(config: &Config, format: Format, args: &AdmitArgs) -> Result<Exit, Error> {
    let admitted =
        proposals::admit_task(&config.working_dir, &args.proposal, args.task.as_deref())?;
    emit(format, &admitted);
    Ok(Exit::Ok)
}

impl Report for Admitted {
    fn human(&self) -> String {
        format!(
            "admitted as {}:{} at {}\n  revision {}\n  {} now holds {} task{} (snapshot {})\n",
            self.snapshot.collection,
            self.decision.task.as_deref().unwrap_or_default(),
            self.path.display(),
            self.revision.revision,
            self.snapshot.collection,
            self.snapshot.tasks,
            if self.snapshot.tasks == 1 { "" } else { "s" },
            self.snapshot.snapshot,
        )
    }
}

/// `tasks reject`.
pub fn reject(config: &Config, format: Format, args: &RejectArgs) -> Result<Exit, Error> {
    let decision = proposals::reject_task(&config.working_dir, &args.proposal, &args.reason)?;
    emit(format, &decision);
    Ok(Exit::Ok)
}

impl Report for Decision {
    fn human(&self) -> String {
        format!(
            "rejected {}: {}\n",
            short(&self.proposal),
            self.reason.as_deref().unwrap_or_default()
        )
    }
}

/// What `tasks vary` printed: the plan, how the run started, and the
/// variants proposed once it ended in this process.
#[derive(Serialize)]
struct VaryReport {
    plan: VariantsPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<Started>,
    #[serde(skip_serializing_if = "Option::is_none")]
    proposed: Option<Proposed>,
}

/// `tasks vary`.
pub fn vary(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    args: VaryArgs,
) -> Result<Exit, Error> {
    let planned = proposals::plan_variants(
        config,
        &VariantsRequest {
            task: args.task,
            author: args.author,
            environment: args.environment,
            prompt: args.prompt,
            out: args.out,
        },
    )?;
    let mut report = VaryReport {
        plan: planned.plan.clone(),
        started: None,
        proposed: None,
    };
    if args.plan {
        emit(format, &report);
        return Ok(Exit::Ok);
    }
    let jobs = splinter.jobs();
    let launch = if args.wait {
        Launch::InProcess
    } else {
        Launch::Detached {
            jobs: &jobs,
            controller: controller.ok_or_else(|| {
                Error::Refused(
                    "this executable cannot name itself, so no controller can be started as a \
                     job; run with --wait"
                        .into(),
                )
            })?,
        }
    };
    let started = proposals::start_variants(config, &planned, launch)?;
    let exit = match &started {
        Started::Stopped { .. } => Exit::Failed,
        Started::Finished { .. } => {
            report.proposed = Some(proposals::import_tasks(
                &config.working_dir,
                &ImportSource::Stage {
                    run: planned.plan.run.clone(),
                    stage: planned.plan.stage.clone(),
                },
            )?);
            Exit::Ok
        }
        Started::Detached(_) => Exit::Ok,
    };
    report.started = Some(started);
    emit(format, &report);
    Ok(exit)
}

impl Report for VaryReport {
    fn human(&self) -> String {
        let plan = &self.plan;
        let mut out = format!("variants of {} in run {}\n", plan.task, plan.run.display());
        for stage in &plan.stages {
            out.push_str(&format!("  {}\n      {}\n", stage.key, stage.work));
        }
        match &self.started {
            None => {
                out.push_str("the recipe it runs:\n");
                for line in plan.recipe.lines() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
            Some(Started::Detached(detached)) => out.push_str(&format!(
                "launched as job {}; once it ends, `splinter tasks import --run {} --stage {}` \
                 proposes its variants\n",
                detached.job.spec.as_str(),
                plan.run.display(),
                plan.stage
            )),
            Some(Started::Finished { .. }) => {}
            Some(Started::Stopped { why, .. }) => out.push_str(&format!(
                "stopped: {why}\n  what is committed stays; `splinter resume {}` continues it\n",
                plan.run.display()
            )),
        }
        if let Some(proposed) = &self.proposed {
            out.push_str(&proposed.human());
        }
        out
    }
}

/// What `dataset train` printed: the plan, and the fork once started.
#[derive(Serialize)]
struct TrainReport {
    plan: splinter_sdk::training_form::TrainingPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed_drawn: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<splinter_sdk::project::ForkedRun>,
}

/// `dataset train`.
pub fn train(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    args: crate::cli::TrainOnDatasetArgs,
) -> Result<Exit, Error> {
    use splinter_sdk::training_form::{
        plan_training, start_training, TrainingForm, TrainingRequest,
    };
    let (seed, seed_drawn) = match args.seed {
        Some(seed) => (seed, None),
        None => {
            let seed = splinter_sdk::model::seed::draw().value();
            (seed, Some(seed))
        }
    };
    let planned = plan_training(
        config,
        &TrainingRequest {
            run: args.run,
            form: TrainingForm {
                dataset: args.dataset,
                replay: args.replay,
                replay_share: args.replay_share,
                base: args.base,
                method: args.method,
                rank: args.rank,
                learning_rate: args.learning_rate,
                steps: args.steps,
                epochs: args.epochs,
                precision: args.precision,
                max_block: args.max_block,
                grad_accum: args.grad_accum,
                eval_every: args.eval_every,
                seed,
            },
            out: args.out,
        },
    )?;
    let mut report = TrainReport {
        plan: planned.plan.clone(),
        seed_drawn,
        started: None,
    };
    if !args.plan {
        let controller = controller.ok_or_else(|| {
            Error::Refused(
                "this executable cannot name itself, so no controller can be started as a job"
                    .into(),
            )
        })?;
        report.started = Some(start_training(
            config,
            &splinter.jobs(),
            controller,
            &planned,
        )?);
    }
    emit(format, &report);
    Ok(Exit::Ok)
}

impl Report for TrainReport {
    fn human(&self) -> String {
        let plan = &self.plan;
        let mut out = format!(
            "fork {} of {} with one more training stage ({})\n",
            plan.run.display(),
            plan.from.display(),
            plan.action
        );
        if let Some(seed) = self.seed_drawn {
            out.push_str(&format!(
                "training seed {seed} (drawn; --seed {seed} repeats it)\n"
            ));
        }
        for line in &plan.brain {
            out.push_str(&format!("  brain: {line}\n"));
        }
        match &self.started {
            None => {
                out.push_str("the recipe it runs:\n");
                for line in plan.recipe.lines() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
            Some(started) => out.push_str(&format!(
                "launched as job {}; its recipe is kept as {}\n",
                started.detached.job.spec.as_str(),
                plan.recipe_file.display()
            )),
        }
        out
    }
}
