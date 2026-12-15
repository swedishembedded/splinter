// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The counterfactual verbs of `splinter trajectories`: argument handling
//! and output only; the work is `splinter_sdk::counterfactuals`'.

use std::fmt::Write as _;

use serde::Serialize;
use splinter_sdk::counterfactuals::{
    self, AcceptRequest, BatchMode, BatchReport, Choice, Comparison, CounterfactualRequest,
    CounterfactualStatus, ProposalStatus, RunSettings, Side, Trains, Transformation,
    TransformationKind, DEFAULT_FAILURE,
};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::trajectories::{self, NewCall, NewMessage, Replayed, TrialName};
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::counterfactual::{BatchArgs, CounterfactualCommand, RunArgs, TrainsArg};
use crate::cli::trajectories::TrialArgs;
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

fn trial(args: &TrialArgs) -> TrialName {
    TrialName {
        run: args.run.clone(),
        stage: args.stage.clone(),
        slot: args.slot.clone(),
    }
}

fn digest(text: &str) -> Result<Digest, Error> {
    Digest::parse(text).map_err(refused)
}

/// Who runs the counterfactual verbs, with what.
pub struct Session<'a> {
    /// The embedding.
    pub splinter: &'a Splinter,
    /// The configuration.
    pub config: &'a Config,
    /// How output is printed.
    pub format: Format,
    /// How this program starts a controller, for a detached run.
    pub controller: Option<&'a ControllerCommand>,
}

/// The transformation `kind` at `steps`, its message, calls or failure read
/// from what the command gives.
fn transformation(
    kind: &str,
    steps: &[u64],
    message: Option<&std::path::Path>,
    failure: Option<String>,
) -> Result<Transformation, Error> {
    let kind: TransformationKind = kind.parse().map_err(refused)?;
    let read = |file: &std::path::Path| -> Result<String, Error> {
        std::fs::read_to_string(file).map_err(|e| refused(format!("{}: {e}", file.display())))
    };
    let one = || match steps {
        [at] => Ok(*at),
        _ => Err(refused(format!("{kind} names one step (--step N)"))),
    };
    Ok(match kind {
        TransformationKind::CorrectAction => {
            let file = message.ok_or_else(|| refused("correct-action takes --message FILE"))?;
            let message: NewMessage = serde_yaml::from_str(&read(file)?)
                .map_err(|e| refused(format!("{}: {e}", file.display())))?;
            Transformation::CorrectAction {
                at: one()?,
                message,
            }
        }
        TransformationKind::ReplaceToolCall => {
            let file = message.ok_or_else(|| refused("replace-tool-call takes --message FILE"))?;
            let calls: Vec<NewCall> = serde_yaml::from_str(&read(file)?)
                .map_err(|e| refused(format!("{}: {e}", file.display())))?;
            Transformation::ReplaceToolCall { at: one()?, calls }
        }
        TransformationKind::InjectFault => Transformation::InjectFault {
            at: one()?,
            failure: failure.unwrap_or_else(|| DEFAULT_FAILURE.to_owned()),
        },
        other => other.at(steps).map_err(refused)?,
    })
}

impl Session<'_> {
    fn author(&self, given: Option<String>) -> String {
        given.unwrap_or_else(|| self.config.jobs.owner.clone())
    }

    /// Makes `request`'s counterfactual and runs it as `run` says.
    fn make(
        &self,
        request: &CounterfactualRequest,
        teacher: Option<String>,
        run: RunArgs,
    ) -> Result<Exit, Error> {
        let settings = |seed: u64| RunSettings {
            out: run.out.clone(),
            model: run.model.clone(),
            teacher: teacher.clone(),
            seed,
        };
        if run.no_run {
            let committed =
                counterfactuals::derive(&self.config.working_dir, request).map_err(refused)?;
            let status = counterfactuals::counterfactual(&self.config.working_dir, &committed.id)
                .map_err(refused)?;
            emit(self.format, &Made(status));
            return Ok(Exit::Ok);
        }
        let seed = splinter_sdk::seed::resolve("seed", run.seed);
        if run.detach {
            let controller = self.controller.ok_or_else(|| {
                refused(
                    "this executable cannot name itself, so no controller can be started as a job",
                )
            })?;
            let jobs = self.splinter.jobs();
            let started =
                counterfactuals::start(self.config, &jobs, controller, request, &settings(seed))?;
            emit(
                self.format,
                &Detached {
                    id: started.committed.id,
                    out: started.out,
                    job: started.job.job.spec.to_string(),
                },
            );
            return Ok(Exit::Ok);
        }
        let committed =
            counterfactuals::derive(&self.config.working_dir, request).map_err(refused)?;
        let replay =
            counterfactuals::run_request(self.config, &committed, &settings(seed), &request.author);
        let replayed = trajectories::replay(self.config, &replay)?;
        let passed = replayed.passed;
        emit(self.format, &RunReport(replayed));
        Ok(if passed { Exit::Ok } else { Exit::Failed })
    }

    /// Runs one counterfactual verb in the working directory's project.
    pub fn run(&self, command: CounterfactualCommand) -> Result<Exit, Error> {
        let project = self.config.working_dir.as_path();
        match command {
            CounterfactualCommand::Branch {
                trial: args,
                step,
                reason,
                run,
            } => {
                let request = CounterfactualRequest {
                    trial: trial(&args),
                    transformation: Transformation::Branch { at: step },
                    reason,
                    author: self.author(run.author.clone()),
                    proposal: None,
                };
                self.make(&request, None, run)
            }
            CounterfactualCommand::Transform {
                trial: args,
                kind,
                steps,
                message,
                failure,
                teacher,
                reason,
                run,
            } => {
                let request = CounterfactualRequest {
                    trial: trial(&args),
                    transformation: transformation(&kind, &steps, message.as_deref(), failure)?,
                    reason,
                    author: self.author(run.author.clone()),
                    proposal: None,
                };
                self.make(&request, teacher, run)
            }
            CounterfactualCommand::Correct {
                trial: args,
                step,
                teacher,
                reason,
                run,
            } => {
                let request = CounterfactualRequest {
                    trial: trial(&args),
                    transformation: Transformation::GenerateCorrection { at: step },
                    reason,
                    author: self.author(run.author.clone()),
                    proposal: None,
                };
                self.make(&request, Some(teacher), run)
            }
            CounterfactualCommand::Counterfactuals { trial: args } => {
                let listed =
                    counterfactuals::counterfactuals(project, &trial(&args)).map_err(refused)?;
                emit(self.format, &Listed(listed));
                Ok(Exit::Ok)
            }
            CounterfactualCommand::Compare { id } => {
                let compared = counterfactuals::compare(project, &digest(&id)?).map_err(refused)?;
                emit(self.format, &Compared(compared));
                Ok(Exit::Ok)
            }
            CounterfactualCommand::Choose {
                id,
                train,
                reason,
                author,
            } => {
                let trains = match train {
                    TrainsArg::Original => Trains::Original,
                    TrainsArg::Derived => Trains::Derived,
                    TrainsArg::Both => Trains::Both,
                };
                let chosen = counterfactuals::choose(
                    project,
                    &digest(&id)?,
                    trains,
                    &reason,
                    &self.author(author),
                )
                .map_err(refused)?;
                emit(self.format, &Chosen(chosen));
                Ok(Exit::Ok)
            }
            CounterfactualCommand::Propose {
                trial: args,
                model,
                author,
            } => {
                let report = counterfactuals::run_batch(
                    self.config,
                    &counterfactuals::BatchRequest {
                        mode: BatchMode::Propose { model },
                        selection: vec![trial(&args)],
                        concurrency: 1,
                        author: self.author(author),
                        out: None,
                    },
                )?;
                let listed =
                    counterfactuals::proposals(project, Some(&trial(&args))).map_err(refused)?;
                emit(
                    self.format,
                    &Batched {
                        report,
                        proposals: listed,
                    },
                );
                Ok(Exit::Ok)
            }
            CounterfactualCommand::Proposals { run, stage, slot } => {
                let named = run.map(|run| TrialName {
                    run,
                    stage: stage.unwrap_or_default(),
                    slot: slot.unwrap_or_default(),
                });
                let listed =
                    counterfactuals::proposals(project, named.as_ref()).map_err(refused)?;
                emit(self.format, &ProposalsReport(listed));
                Ok(Exit::Ok)
            }
            CounterfactualCommand::Accept {
                proposal,
                index,
                author,
            } => {
                let made = counterfactuals::accept(
                    project,
                    &AcceptRequest {
                        proposal: digest(&proposal)?,
                        index,
                        author: self.author(author),
                    },
                )
                .map_err(refused)?;
                let made: Result<Vec<_>, _> = made
                    .iter()
                    .map(|c| counterfactuals::counterfactual(project, &c.id))
                    .collect();
                emit(self.format, &Listed(made.map_err(refused)?));
                Ok(Exit::Ok)
            }
            CounterfactualCommand::Batch(args) => self.batch(args),
        }
    }

    fn batch(&self, args: BatchArgs) -> Result<Exit, Error> {
        let project = self.config.working_dir.as_path();
        let mode = match (args.propose, args.apply) {
            (Some(model), _) => BatchMode::Propose { model },
            (None, Some(kind)) => BatchMode::Apply {
                transformation: kind.parse().map_err(refused)?,
                reason: args.reason.unwrap_or_default(),
            },
            (None, None) => return Err(refused("name --propose MODEL or --apply KIND")),
        };
        let loaded = splinter_sdk::project::Project::load(project).map_err(refused)?;
        let filter: trajectories::TrajectoryFilter = args.filter.parse().map_err(refused)?;
        let mut selection = Vec::new();
        let mut offset = 0;
        loop {
            let page = trajectories::Page::new(offset, splinter_sdk::query::MAX_PAGE_SIZE)
                .map_err(refused)?;
            let listed = trajectories::list(self.config, &loaded, &filter, page)?;
            selection.extend(listed.items.into_iter().map(|row| TrialName {
                slot: row.slot(),
                run: project.join(&row.run),
                stage: row.stage,
            }));
            match listed.next {
                Some(next) => offset = next,
                None => break,
            }
        }
        let request = counterfactuals::BatchRequest {
            mode,
            selection,
            concurrency: args.concurrency,
            author: self.author(args.author),
            out: None,
        };
        if args.detach {
            let controller = self.controller.ok_or_else(|| {
                refused(
                    "this executable cannot name itself, so no controller can be started as a job",
                )
            })?;
            let jobs = self.splinter.jobs();
            let (plan, _) = counterfactuals::start_batch(
                self.config,
                &request,
                splinter_sdk::authoring::Launch::Detached {
                    jobs: &jobs,
                    controller,
                },
            )?;
            emit(
                self.format,
                &Batched {
                    report: BatchReport { plan, stored: 0 },
                    proposals: Vec::new(),
                },
            );
            return Ok(Exit::Ok);
        }
        let report = counterfactuals::run_batch(self.config, &request)?;
        emit(
            self.format,
            &Batched {
                report,
                proposals: Vec::new(),
            },
        );
        Ok(Exit::Ok)
    }
}

fn kind_of(status: &CounterfactualStatus) -> String {
    status
        .derived
        .counterfactual
        .as_ref()
        .map(|c| {
            let at = c
                .branch_point
                .map(|s| format!(" at step {s}"))
                .unwrap_or_default();
            format!("{}{at}", c.transformation.kind())
        })
        .unwrap_or_default()
}

fn status_line(s: &CounterfactualStatus) -> String {
    let run = match s.execution() {
        Some(e) if e.verified => format!("ran in {}: passed", e.run),
        Some(e) => format!("ran in {}: not passed ({})", e.run, e.detail),
        None => "not run".to_owned(),
    };
    let trains = s
        .trains
        .map(|t| format!(", trains {}", t.as_str()))
        .unwrap_or_default();
    format!(
        "{} {} by {}: {run}; evidence {}{trains}\n",
        s.id,
        kind_of(s),
        s.author,
        s.evidence
    )
}

#[derive(Serialize)]
#[serde(transparent)]
struct Made(CounterfactualStatus);

impl Report for Made {
    fn human(&self) -> String {
        format!("made {}", status_line(&self.0))
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Listed(Vec<CounterfactualStatus>);

impl Report for Listed {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no counterfactual\n".into();
        }
        self.0.iter().map(status_line).collect()
    }
}

#[derive(Serialize)]
struct Detached {
    id: Digest,
    out: std::path::PathBuf,
    job: String,
}

impl Report for Detached {
    fn human(&self) -> String {
        format!(
            "made {}; its run started as job {} into {}\n",
            self.id,
            self.job,
            self.out.display()
        )
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct RunReport(Replayed);

impl Report for RunReport {
    fn human(&self) -> String {
        let r = &self.0;
        format!(
            "made {} and ran it in {} (stage {}): {} ({})\n",
            r.derived,
            r.run.display(),
            r.stage,
            if r.passed { "passed" } else { "not passed" },
            r.detail
        )
    }
}

fn side_text(name: &str, side: &Side) -> String {
    let tokens = side.tokens.map_or_else(
        || "tokens not recorded".to_owned(),
        |t| format!("{t} tokens"),
    );
    let mut out = format!(
        "{name}: {} {} {}: {} actions, {} messages, {tokens}, {}\n",
        side.trial.run.display(),
        side.trial.stage,
        side.trial.slot,
        side.actions,
        side.messages,
        side.verification
    );
    for m in &side.steps {
        let calls = if m.calls.is_empty() {
            String::new()
        } else {
            format!(" -> {}", m.calls.join(", "))
        };
        let _ = writeln!(out, "  {:>4} {:<6} {}{calls}", m.step, m.role, m.text);
    }
    out
}

#[derive(Serialize)]
#[serde(transparent)]
struct Compared(Comparison);

impl Report for Compared {
    fn human(&self) -> String {
        let c = &self.0;
        let at = c
            .branch_point
            .map(|s| format!(" at step {s}"))
            .unwrap_or_default();
        let mut out = format!(
            "{} ({}{at}), evidence {}{}\n",
            c.id,
            c.transformation,
            c.evidence,
            c.trains
                .map(|t| format!(", trains {}", t.as_str()))
                .unwrap_or_default()
        );
        out.push_str(&side_text("original", &c.original));
        match &c.derived {
            Some(side) => out.push_str(&side_text("derived", side)),
            None => out.push_str("derived: not run yet\n"),
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Chosen(Choice);

impl Report for Chosen {
    fn human(&self) -> String {
        format!(
            "{} trains {}; {} decisions appended to {}\n",
            self.0.id,
            self.0.trains.as_str(),
            self.0.lines.len(),
            self.0.review.display()
        )
    }
}

fn proposals_text(listed: &[ProposalStatus]) -> String {
    if listed.is_empty() {
        return "no proposal\n".into();
    }
    let mut out = String::new();
    for status in listed {
        let p = &status.proposal;
        let _ = writeln!(
            out,
            "{} {} {} by {} ({})",
            p.id, p.trial.stage, p.trial.slot, p.role, p.model
        );
        for problem in &p.problems {
            let _ = writeln!(out, "  refused: {problem}");
        }
        for (index, (t, made)) in p.transformations.iter().zip(&status.accepted).enumerate() {
            let steps: Vec<String> = t.messages.iter().map(|m| m.step.to_string()).collect();
            let accepted = made
                .as_ref()
                .map(|id| format!(" (accepted as {id})"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "  {index}: {} at [{}]: {}{accepted}",
                t.kind,
                steps.join(", "),
                t.reason
            );
        }
    }
    out
}

#[derive(Serialize)]
#[serde(transparent)]
struct ProposalsReport(Vec<ProposalStatus>);

impl Report for ProposalsReport {
    fn human(&self) -> String {
        proposals_text(&self.0)
    }
}

#[derive(Serialize)]
struct Batched {
    report: BatchReport,
    proposals: Vec<ProposalStatus>,
}

impl Report for Batched {
    fn human(&self) -> String {
        let plan = &self.report.plan;
        let mut out = format!(
            "batch {} in {}: {} to do, {} done before, {} stored\n",
            &plan.id.hex()[..16],
            plan.run.display(),
            plan.pending.len(),
            plan.done.len(),
            self.report.stored
        );
        for (trial, why) in &plan.refused {
            let _ = writeln!(out, "  refused {} {}: {why}", trial.stage, trial.slot);
        }
        if !self.proposals.is_empty() {
            out.push_str(&proposals_text(&self.proposals));
        }
        out
    }
}
