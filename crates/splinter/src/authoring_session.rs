// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs from one command line, for its clients. If your team
// needs expertise in authoring tasks for agent training and evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `tasks new`, `tasks validate` and `tasks run`: argument handling and
//! output only; the work is `splinter_sdk::authoring`'s.

use serde::Serialize;
use splinter_sdk::authoring::{
    self, Authored, Launch, RunPlan, RunRequest, Started, TaskDraft, ValidateRequest, Validated,
};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{Command, NewTaskArgs, RunTasksArgs, TasksCommand, ValidateTasksArgs};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// Run `command` when it authors the project's tasks; hand it back
/// otherwise.
pub fn route(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    command: Command,
) -> Result<Result<Exit, Error>, Box<Command>> {
    Ok(match command {
        Command::Tasks(TasksCommand::Run(args)) => run(splinter, config, format, controller, *args),
        Command::Tasks(TasksCommand::New(args)) => new_task(config, format, &args),
        Command::Tasks(TasksCommand::Validate(args)) => validate(config, format, args),
        other => return Err(Box::new(other)),
    })
}

fn new_task(config: &Config, format: Format, args: &NewTaskArgs) -> Result<Exit, Error> {
    let project = &config.working_dir;
    let manifest = match &args.spec {
        Some(file) => authoring::read_spec(&project.join(file))?,
        None => TaskDraft {
            instruction: args.instruction.clone().unwrap_or_default(),
            name: args.name.clone(),
            family: args.family.clone(),
            environment: args.environment.clone(),
            files: args.file.clone(),
            expected: args.expect.clone(),
            verify_command: args.verify.clone(),
            verify_files: args.verify_file.clone(),
            solution: args.solution.clone(),
            tools: args.tool.clone(),
            agent_seconds: args.agent_timeout,
            verifier_seconds: args.verifier_timeout,
        }
        .manifest(project)?,
    };
    let authored = authoring::create_task(project, Some(&args.collection), &args.id, &manifest)?;
    emit(format, &authored);
    Ok(Exit::Ok)
}

impl Report for Authored {
    fn human(&self) -> String {
        format!(
            "task {} written to {}\n  revision {}\n  {} now holds {} task{} (snapshot {})\n",
            self.task,
            self.path.display(),
            self.revision.revision,
            self.snapshot.collection,
            self.snapshot.tasks,
            if self.snapshot.tasks == 1 { "" } else { "s" },
            self.snapshot.snapshot,
        )
    }
}

fn validate(config: &Config, format: Format, args: ValidateTasksArgs) -> Result<Exit, Error> {
    let validated = authoring::validate_tasks(
        config,
        &ValidateRequest {
            tasks: args.tasks,
            environment: args.environment,
            seed: args.seed,
            out: args.out,
        },
    )?;
    emit(format, &validated);
    Ok(if validated.all_valid() {
        Exit::Ok
    } else {
        Exit::Failed
    })
}

impl Report for Validated {
    fn human(&self) -> String {
        splinter_sdk::report::validated(self)
    }
}

/// What `tasks run` printed: the plan, and how the run started unless only
/// the plan was asked for.
#[derive(Serialize)]
struct RunReport {
    plan: RunPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<Started>,
}

fn run(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    args: RunTasksArgs,
) -> Result<Exit, Error> {
    let planned = authoring::plan_tasks_run(
        config,
        &RunRequest {
            tasks: args.tasks,
            model: args.model,
            agent: args.agent,
            environment: args.environment,
            attempts: args.attempts,
            seed: args.seed,
            out: args.out,
        },
    )?;
    if args.plan {
        emit(
            format,
            &RunReport {
                plan: planned.plan,
                started: None,
            },
        );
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
    let started = authoring::start_tasks_run(config, &planned, launch)?;
    let exit = match &started {
        Started::Stopped { .. } => Exit::Failed,
        Started::Detached(_) | Started::Finished { .. } => Exit::Ok,
    };
    emit(
        format,
        &RunReport {
            plan: planned.plan,
            started: Some(started),
        },
    );
    Ok(exit)
}

impl Report for RunReport {
    fn human(&self) -> String {
        let plan = &self.plan;
        let seed = if plan.seed_drawn {
            format!(
                "seed {} (drawn; --seed {} reproduces it)",
                plan.seed, plan.seed
            )
        } else {
            format!("seed {}", plan.seed)
        };
        let mut out = format!(
            "run {} of {} task{} of {}, {seed}\n",
            plan.run.display(),
            plan.tasks.len(),
            if plan.tasks.len() == 1 { "" } else { "s" },
            plan.collection
        );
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
            Some(Started::Detached(detached)) => {
                out.push_str(&format!(
                    "launched as job {}; its recipe is kept as {}\n  \
                     `splinter project status` follows it\n",
                    detached.job.spec.as_str(),
                    plan.recipe_file.display()
                ));
            }
            Some(Started::Finished { manifest, .. }) => {
                out.push_str(&format!(
                    "finished: {} stages; its recipe is kept as {}\n",
                    manifest.stages.len(),
                    plan.recipe_file.display()
                ));
            }
            Some(Started::Stopped { why, .. }) => {
                out.push_str(&format!(
                    "stopped: {why}\n  what is committed stays; `splinter resume {}` continues it\n",
                    plan.run.display()
                ));
            }
        }
        out
    }
}
