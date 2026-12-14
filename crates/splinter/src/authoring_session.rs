// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs from one command line, for its clients. If your team
// needs expertise in authoring tasks for agent training and evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `tasks new` and `tasks validate`: argument handling and output only;
//! the work is `splinter_sdk::authoring`'s.

use splinter_sdk::authoring::{
    self, Authored, CheckOutcome, TaskDraft, ValidateRequest, Validated,
};
use splinter_sdk::{Config, Error};

use crate::cli::{Command, NewTaskArgs, TasksCommand, ValidateTasksArgs};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// Run `command` when it authors the project's tasks; hand it back
/// otherwise.
pub fn route(
    config: &Config,
    format: Format,
    command: Command,
) -> Result<Result<Exit, Error>, Box<Command>> {
    Ok(match command {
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
        let mut out = String::new();
        for v in &self.validations {
            let revision = v
                .revision
                .as_ref()
                .map_or_else(|| "no revision".to_owned(), |r| r.to_string());
            out.push_str(&format!(
                "{} {} ({revision})\n",
                if v.valid { "valid  " } else { "INVALID" },
                v.task
            ));
            for check in &v.checks {
                let how = match check.outcome {
                    CheckOutcome::Passed => "passed ",
                    CheckOutcome::Failed => "FAILED ",
                    CheckOutcome::NotRun => "not run",
                };
                out.push_str(&format!("  {how} {:<17} {}\n", check.name, check.detail));
            }
        }
        for run in &self.runs {
            out.push_str(&format!("attempts: {}\n", run.display()));
        }
        if let Some(seed) = self.seed {
            out.push_str(&format!(
                "seed {seed} (--seed {seed} reproduces the attempts)\n"
            ));
        }
        out
    }
}
