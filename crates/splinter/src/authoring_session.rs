// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verifiable agent tasks a person writes,
// checks and runs from one command line, for its clients. If your team
// needs expertise in authoring tasks for agent training and evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `tasks new`, `tasks validate`, `tasks run` and `capability` (and the
//! proposal verbs of [`crate::proposals_session`]): argument handling and
//! output only; the work is `splinter_sdk::authoring`'s and
//! `splinter_sdk::capabilities`'.

use serde::Serialize;
use splinter_sdk::authoring::{
    self, Authored, Launch, RunPlan, RunRequest, Started, TaskDraft, ValidateRequest, Validated,
};
use splinter_sdk::capabilities;
use splinter_sdk::project::{ControllerCommand, Project};
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{
    CapabilityCommand, Command, NewTaskArgs, RunTasksArgs, TasksCommand, ValidateTasksArgs,
};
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
        Command::Capability(command) => capability(splinter, config, format, controller, command),
        Command::Tasks(TasksCommand::Run(args)) => run(splinter, config, format, controller, *args),
        Command::Tasks(TasksCommand::New(args)) => new_task(config, format, &args),
        Command::Tasks(TasksCommand::Validate(args)) => validate(config, format, args),
        Command::Tasks(TasksCommand::Import(args)) => {
            crate::proposals_session::import(splinter, config, format, controller, *args)
        }
        Command::Tasks(TasksCommand::Proposals(args)) => {
            crate::proposals_session::list(config, format, &args)
        }
        Command::Tasks(TasksCommand::Admit(args)) => {
            crate::proposals_session::admit(config, format, &args)
        }
        Command::Tasks(TasksCommand::Reject(args)) => {
            crate::proposals_session::reject(config, format, &args)
        }
        Command::Dataset(crate::cli::DatasetCommand::Train(args)) => {
            crate::proposals_session::train(splinter, config, format, controller, *args)
        }
        Command::Dataset(crate::cli::DatasetCommand::Snapshot(
            crate::cli::SnapshotCommand::Train(args),
        )) => crate::dataset_spec_session::train(splinter, config, format, controller, *args),
        Command::Tasks(TasksCommand::Vary(args)) => {
            crate::proposals_session::vary(splinter, config, format, controller, *args)
        }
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

fn evaluate(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    args: crate::cli::EvaluateArgs,
) -> Result<Exit, Error> {
    use capabilities::evaluate::{plan_evaluation, start_evaluation, EvaluationRequest, RunBudget};
    let budget = match (args.max_turns, args.max_completion_tokens) {
        (Some(turns), Some(completion_tokens)) => Some(RunBudget {
            completion_tokens,
            turns,
        }),
        _ => None,
    };
    let planned = plan_evaluation(
        config,
        &EvaluationRequest {
            capability: args.capability,
            candidate: args.candidate,
            agent: Some(args.agent),
            environment: Some(args.environment),
            attempts: args.attempts,
            seed: args.seed,
            budget,
            final_collection: args.final_collection,
            promote: args.promote.then_some(args.requires),
            out: args.out,
        },
    )?;
    let mut report = EvaluateReport {
        plan: planned.plan.clone(),
        started: None,
    };
    if !args.plan {
        let controller = controller.ok_or_else(|| {
            Error::Refused(
                "this executable cannot name itself, so no controller can be started as a job"
                    .into(),
            )
        })?;
        report.started = Some(start_evaluation(
            config,
            &splinter.jobs(),
            controller,
            &planned,
        )?);
    }
    emit(format, &report);
    Ok(Exit::Ok)
}

/// What `capability evaluate` shows: the generated evaluation, and the job
/// that carries it out once started.
#[derive(Serialize)]
struct EvaluateReport {
    #[serde(flatten)]
    plan: capabilities::evaluate::EvaluationPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<splinter_sdk::project::ForkedRun>,
}

impl Report for EvaluateReport {
    fn human(&self) -> String {
        let plan = &self.plan;
        let mut out = format!(
            "fork {} of {} evaluating {} on capability {} against {}\n",
            plan.run.display(),
            plan.from.display(),
            plan.candidate,
            plan.capability,
            plan.baseline
        );
        if plan.seed_drawn {
            out.push_str(&format!(
                "plans' seed {} (drawn; --seed {} repeats them)\n",
                plan.seed, plan.seed
            ));
        }
        for e in &plan.evaluations {
            out.push_str(&format!(
                "  {}: the {} collection {} ({}{}), under {}\n",
                e.stage,
                e.kind.name(),
                e.collection,
                e.purpose.name(),
                if e.gates { "" } else { ", measured only" },
                e.plan
            ));
        }
        match &plan.promotion {
            Some(stage) => out.push_str(&format!(
                "  {stage}: promotes it when every requirement of {} is met\n",
                plan.capability
            )),
            None => out.push_str("  no promotion (--promote adds one)\n"),
        }
        match &self.started {
            None => {
                out.push_str("the recipe it runs:\n");
                for line in plan.recipe.lines() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
            Some(started) => out.push_str(&format!(
                "launched as job {}; its recipe is kept as {}\n  `splinter project status` follows it\n",
                started.detached.job.spec.as_str(),
                plan.recipe_file.display()
            )),
        }
        out
    }
}

fn capability(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    command: CapabilityCommand,
) -> Result<Exit, Error> {
    let project = &config.working_dir;
    match command {
        CapabilityCommand::List => emit(format, &Capabilities(capabilities::list(project))),
        CapabilityCommand::Show { name } => {
            emit(format, &Shown(capabilities::show(project, &name)?))
        }
        CapabilityCommand::Evaluate(args) => {
            return evaluate(splinter, config, format, controller, *args)
        }
        CapabilityCommand::Status { names, seed } => {
            let loaded = Project::load(project).map_err(|e| Error::Refused(e.to_string()))?;
            let names = if names.is_empty() {
                capabilities::list(project)
                    .into_iter()
                    .map(|c| c.name)
                    .collect()
            } else {
                names
            };
            if names.is_empty() {
                return Err(Error::Refused(format!(
                    "the project has no capability (write one as {}/NAME.yaml)",
                    capabilities::CAPABILITIES_DIR
                )));
            }
            let seed = seed.unwrap_or_else(|| splinter_sdk::model::seed::draw().value());
            let statuses = names
                .iter()
                .map(|name| capabilities::status(config, &loaded, name, seed))
                .collect::<Result<Vec<_>, _>>()?;
            emit(format, &Statuses(statuses));
        }
    }
    Ok(Exit::Ok)
}

/// What `capability list` shows.
#[derive(Serialize)]
#[serde(transparent)]
struct Capabilities(Vec<capabilities::Listed>);

impl Report for Capabilities {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return format!(
                "no capability; write one as {}/NAME.yaml\n",
                capabilities::CAPABILITIES_DIR
            );
        }
        self.0
            .iter()
            .map(|c| match (&c.capability, &c.error) {
                (Some(capability), _) => {
                    format!("{:<24} {}\n", c.name, capability.file.description.trim())
                }
                (None, Some(error)) => format!("{:<24} INVALID: {error}\n", c.name),
                (None, None) => format!("{}\n", c.name),
            })
            .collect()
    }
}

/// What `capability show` shows.
#[derive(Serialize)]
#[serde(transparent)]
struct Shown(capabilities::Capability);

impl Report for Shown {
    fn human(&self) -> String {
        let c = &self.0;
        let list = |items: &[String]| {
            if items.is_empty() {
                "(none)".to_owned()
            } else {
                items.join(", ")
            }
        };
        let mut out = format!(
            "{} ({})\n  {}\n  tasks        {}\n  objectives   {}\n  evaluations  {}\n",
            c.name,
            c.path.display(),
            c.file.description.trim(),
            list(&c.file.tasks),
            list(&c.file.objectives),
            list(&c.file.evaluations)
        );
        for (kind, collection) in c.file.kinds() {
            out.push_str(&format!("  {:<17}{collection}\n", kind.name()));
        }
        let acceptance = &c.file.acceptance;
        let mut criteria = vec!["the evaluation's decision is improved".to_owned()];
        criteria.extend(
            acceptance
                .min_pass_rate
                .map(|r| format!("the candidate's pass rate is at least {r}")),
        );
        criteria.extend(
            acceptance
                .min_difference
                .map(|d| format!("it beats the baseline by at least {d}")),
        );
        out.push_str(&format!("  acceptance   {}\n", criteria.join("; ")));
        if let Some(retention) = &c.file.retention {
            out.push_str(&format!(
                "  retention    {} (the pass rate falls by at most {})\n",
                list(&retention.collections),
                retention.max_drop
            ));
        }
        if !c.file.experiments.is_empty() {
            out.push_str(&format!("  experiments  {}\n", list(&c.file.experiments)));
        }
        if !c.file.datasets.is_empty() {
            out.push_str(&format!("  datasets     {}\n", list(&c.file.datasets)));
        }
        if !c.file.releases.is_empty() {
            out.push_str(&format!("  releases     {}\n", list(&c.file.releases)));
        }
        out
    }
}

/// What `capability status` shows.
#[derive(Serialize)]
#[serde(transparent)]
struct Statuses(Vec<capabilities::CapabilityStatus>);

impl Report for Statuses {
    fn human(&self) -> String {
        let rate = |r: Option<f64>| r.map_or_else(|| "-".to_owned(), |r| format!("{r:.3}"));
        let mut out = String::new();
        for s in &self.0 {
            let status = serde_json::to_value(s.status)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            out.push_str(&format!("{}: {status}\n  {}\n", s.capability, s.reason));
            for c in &s.candidates {
                out.push_str(&format!(
                    "  candidate {} of {}: {}\n",
                    c.candidate,
                    c.run.display(),
                    c.why
                ));
                for e in &c.evaluations {
                    out.push_str(&format!(
                        "    {} ({}, {} tasks): {} baseline {} candidate {} difference {}\n",
                        e.stage,
                        e.purpose,
                        e.tasks,
                        e.decision.as_deref().unwrap_or("undecided"),
                        rate(e.baseline_pass_rate),
                        rate(e.candidate_pass_rate),
                        rate(e.difference)
                    ));
                }
                if let Some(check) = &c.baseline_configuration {
                    let against = check.baseline.as_deref().unwrap_or("no baseline");
                    if check.matches {
                        out.push_str(&format!(
                            "    baseline {against} ran under {}'s configuration\n",
                            check.evaluation
                        ));
                    } else {
                        out.push_str(&format!(
                            "    no baseline ran under {}'s configuration ({against}: {})\n",
                            check.evaluation,
                            check.differences.join("; ")
                        ));
                    }
                }
                for r in &c.requirements {
                    let state = serde_json::to_value(r.state)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default();
                    out.push_str(&format!("    {} {state}: {}\n", r.requirement, r.why));
                    if let Some(next) = r.next {
                        out.push_str(&format!("      next: {}\n", next.describe()));
                    }
                }
            }
            for t in &s.in_development {
                out.push_str(&format!(
                    "  trained, not evaluated: {} of {}\n",
                    t.candidate,
                    t.run.display()
                ));
            }
            for b in &s.baselines {
                out.push_str(&format!(
                    "  baseline {} of {}: {} of {} counted attempts passed ({})\n",
                    b.stage,
                    b.run.display(),
                    b.passed,
                    b.counted,
                    b.models.join(", ")
                ));
            }
            for r in &s.releases {
                let verdict = r
                    .verdict
                    .and_then(|v| serde_json::to_value(v).ok())
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_else(|| "not measured".to_owned());
                out.push_str(&format!(
                    "  release {} of {} ({}): {verdict}, {}\n",
                    r.release,
                    r.run.display(),
                    r.promoted
                        .as_deref()
                        .map_or_else(|| "promoted none".to_owned(), |p| format!("promoted {p}")),
                    r.why
                ));
            }
            for unread in &s.unread {
                out.push_str(&format!("  not read: {unread}\n"));
            }
        }
        if let Some(first) = self.0.first() {
            out.push_str(&format!("bootstrap seed {}\n", first.seed));
        }
        out
    }
}
