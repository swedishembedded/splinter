// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! One invocation's work: a command run against the controller, a sentence
//! through the front door, or a REPL of sentences - each line handled
//! exactly like `splinter "<line>"`, on one context, so the policy loads
//! once.

use std::io::{BufRead, IsTerminal, Write};
use std::sync::Arc;

use clap::Parser;
use serde_json::json;
use splinter_sdk::critique::{critique_set, CritiqueRequest};
use splinter_sdk::doctor::doctor;
use splinter_sdk::exam::{examine, ExamineRequest};
use splinter_sdk::experiences::{self, resolve_set};
use splinter_sdk::experiment;
use splinter_sdk::judge::{calibrate_judge, measure_judge};
use splinter_sdk::lineage::{self as lineages, lineage, LineageRequest};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::release;
use splinter_sdk::retrieval::{candidates_for, library_of, Rerank, Retrieval};
use splinter_sdk::router::{interpret, Routed};
use splinter_sdk::runs::{self, record};
use splinter_sdk::sources::{self, SourceTarget};
use splinter_sdk::state;
use splinter_sdk::status::status;
use splinter_sdk::tasks::resolve_set as resolve_task_set;
use splinter_sdk::verify::Judging;
use splinter_sdk::vocabulary::build::BuildInfo;
use splinter_sdk::vocabulary::model_ref::ModelRef;
use splinter_sdk::{Config, Context, Error, Splinter};

use crate::absorb_session;
use crate::baseline_report;
use crate::cli::{
    Cli, Command, EvalArgs, EvalCommand, ExperiencesCommand, ExperimentCommand, Global,
    JudgeCommand, ReleaseCommand, RunsCommand, SourceCommand, StateCommand,
};
use crate::compare_session;
use crate::conversation_dataset;
use crate::exam_session;
use crate::exit::Exit;
use crate::output::{self, emit, shell_words};
use crate::tasks_session;

/// See the module documentation.
pub struct Session {
    splinter: Arc<Splinter>,
    global: Global,
    /// What this binary was built from, for `baseline`.
    build: BuildInfo,
    /// How a run's controller is started as a detached job, when this
    /// executable can be named.
    controller: Option<ControllerCommand>,
}

impl Session {
    /// A session over `config` with the command line's global flags,
    /// starting a detached controller as `controller` says.
    pub fn new(
        config: Config,
        global: Global,
        controller: Option<ControllerCommand>,
    ) -> Result<Self, Error> {
        let verbose = global.verbose > 0;
        let build = config.build.clone();
        let splinter = Splinter::builder(config)
            .allow_remote(global.allow_remote)
            .progress(Arc::new(move |stage, summary| {
                if verbose {
                    eprintln!("[{stage}] {summary}");
                } else {
                    eprintln!(
                        "[{stage}] {}",
                        crate::stage_output::stage_line(stage, summary)
                    );
                }
            }))
            .build()?;
        Ok(Self {
            splinter: Arc::new(splinter),
            global,
            build,
            controller,
        })
    }

    /// The context of one command: its own pins on the shared runtime, so
    /// each sentence of a REPL resolves `policy:<alias>` afresh.
    fn context(&self) -> Context {
        self.splinter.context()
    }

    /// Runs `command`, prints its report, and says how it ended.
    pub fn command(&self, command: Command) -> Exit {
        match self.dispatch(command) {
            Ok(exit) => exit,
            Err(e) => {
                output::error(self.global.format(), &e);
                if e.is_refusal() {
                    Exit::Refused
                } else {
                    Exit::Failed
                }
            }
        }
    }

    /// Handles `sentence` through the front door, never asking back
    /// interactively.
    pub fn sentence(&self, sentence: &str) -> Exit {
        self.front_door(sentence, None)
    }

    /// What bare `splinter` opens: the workbench on a terminal inside a task
    /// repository, the REPL otherwise.
    pub fn bare(&self) -> Exit {
        let dir = &self.splinter.runtime().config().working_dir;
        let terminals = (
            std::io::stdin().is_terminal(),
            std::io::stdout().is_terminal(),
        );
        match crate::entry::bare(terminals.0, terminals.1, dir) {
            crate::entry::Bare::Workbench => {
                self.command(Command::Tui(crate::cli::TuiArgs::default()))
            }
            crate::entry::Bare::Repl => self.repl(),
        }
    }

    /// Reads sentences until the input ends, each handled like
    /// `splinter "<line>"`; at a terminal, a question back is answered
    /// there. Ends with the worst exit of any line.
    pub fn repl(&self) -> Exit {
        let stdin = std::io::stdin();
        let interactive = stdin.is_terminal() && !self.global.format().machine();
        let mut worst = Exit::Ok;
        let mut lines = stdin.lock().lines();
        loop {
            if interactive {
                print!("splinter> ");
                let _ = std::io::stdout().flush();
            }
            let Some(Ok(line)) = lines.next() else {
                break;
            };
            if line.trim().is_empty() {
                continue;
            }
            let answer = interactive.then_some(&mut lines);
            worst = worst.max(self.front_door(line.trim(), answer));
        }
        worst
    }

    /// One sentence: classified, then run, asked back or refused. With
    /// `answers`, a question back is answered from them.
    fn front_door(
        &self,
        sentence: &str,
        answers: Option<&mut std::io::Lines<std::io::StdinLock<'_>>>,
    ) -> Exit {
        let routed = match interpret(&self.context(), sentence) {
            Ok(routed) => routed,
            Err(e) => {
                output::error(self.global.format(), &e);
                return if e.is_refusal() {
                    Exit::Refused
                } else {
                    Exit::Failed
                };
            }
        };
        match &routed {
            Routed::Execute(intent) => self.run_words(&intent.command_line()),
            Routed::Refuse(_) => {
                output::routed(self.global.format(), &routed);
                Exit::Refused
            }
            Routed::Clarify(question) => {
                output::routed(self.global.format(), &routed);
                let Some(answers) = answers else {
                    return Exit::Asked;
                };
                if question.candidates.is_empty() {
                    return Exit::Asked;
                }
                print!(
                    "run which? [1-{}, empty for none] ",
                    question.candidates.len()
                );
                let _ = std::io::stdout().flush();
                let choice = answers
                    .next()
                    .and_then(Result::ok)
                    .and_then(|a| a.trim().parse::<usize>().ok())
                    .and_then(|n| n.checked_sub(1))
                    .and_then(|n| question.candidates.get(n));
                match choice {
                    Some(chosen) => self.run_words(&chosen.command),
                    None => Exit::Asked,
                }
            }
        }
    }

    /// Runs the command `words` names (the arguments after `splinter`).
    fn run_words(&self, words: &[String]) -> Exit {
        eprintln!("splinter {}", shell_words(words));
        let argv = std::iter::once("splinter".to_string()).chain(words.iter().cloned());
        match Cli::try_parse_from(argv) {
            Ok(Cli {
                command: Some(command),
                ..
            }) => self.command(command),
            Ok(_) => {
                eprintln!("splinter: the sentence did not map to a command");
                Exit::Refused
            }
            Err(e) => {
                eprintln!("splinter: the sentence mapped to an invalid command: {e}");
                Exit::Refused
            }
        }
    }

    fn dispatch(&self, command: Command) -> Result<Exit, Error> {
        let context = self.context();
        let ctx = &context;
        let format = self.global.format();
        if let Command::Tui(args) = &command {
            return crate::tui_session::tui(
                Arc::clone(&self.splinter),
                self.controller.clone(),
                args,
            );
        }
        let command = match crate::project_session::route(
            &self.splinter,
            ctx.config(),
            format,
            self.controller.as_ref(),
            command,
        ) {
            Ok(done) => return done,
            Err(other) => *other,
        };
        let command = match crate::attempts_session::route(ctx.config(), format, command) {
            Ok(done) => return done,
            Err(other) => *other,
        };
        let command = match crate::authoring_session::route(
            &self.splinter,
            ctx.config(),
            format,
            self.controller.as_ref(),
            command,
        ) {
            Ok(done) => return done,
            Err(other) => *other,
        };
        let command = match crate::factory_session::route(
            &self.splinter,
            ctx.config(),
            format,
            self.controller.as_ref(),
            command,
        ) {
            Ok(done) => return done,
            Err(other) => *other,
        };
        match command {
            Command::Improve(args) => {
                return crate::improve_session::improve_command(ctx, format, args);
            }
            Command::Corrections(args) => {
                return crate::corrections_session::corrections_command(ctx, format, *args);
            }
            Command::Objects(command) => crate::objects_output::run(ctx, format, command)?,
            Command::Env(command) => crate::env_output::run(ctx, format, command)?,
            Command::Ask(args) => return crate::ask_session::ask_command(ctx, format, &args),
            Command::Baseline(args) => {
                return baseline_report::run(&self.build, &args, format).map_err(Error::Refused);
            }
            Command::Status(_) => emit(format, &status(ctx)?),
            Command::Index(args) => {
                let indexed = splinter_sdk::factory_index::index_run(ctx, &args.run)?;
                emit(format, &crate::factory_session::Indexed(indexed));
            }
            Command::Init(_)
            | Command::Templates
            | Command::Capability(_)
            | Command::Workflows(_)
            | Command::OperatorSdk(_)
            | Command::Study(_)
            | Command::Loop(_)
            | Command::Validate(_)
            | Command::Plan(_)
            | Command::Generate(_)
            | Command::Run(_)
            | Command::Resume(_)
            | Command::Cancel(_)
            | Command::Inspect(_)
            | Command::View(_)
            | Command::Tui(_)
            | Command::Repl
            | Command::Fork(_)
            | Command::Observe(_)
            | Command::Probe(_)
            | Command::Derive(_)
            | Command::Trajectories(_)
            | Command::Curation(_)
            | Command::Query(_)
            | Command::Report(_)
            | Command::Export(_)
            | Command::Verify(_)
            | Command::Play(_)
            | Command::Attempts(_) => {
                unreachable!("the factory's commands and `repl` are routed before this match")
            }
            Command::Serve => {
                let serving = splinter_sdk::serving::start(ctx)?;
                emit(format, &serving);
                use std::io::Write as _;
                let _ = std::io::stdout().flush();
                splinter_sdk::serving::hold_until_interrupted();
            }
            Command::Doctor => {
                let report = doctor(ctx);
                emit(format, &report);
                if !report.ready() {
                    return Ok(Exit::Failed);
                }
            }
            Command::Source(SourceCommand::Add {
                target,
                usage_policy,
            }) => {
                let target = SourceTarget::from_args(&target)?;
                let terms = usage_policy.map(|policy| policy.terms(policy.as_str()));
                emit(
                    format,
                    &record(ctx, "source add", &target, |_| {
                        sources::add_with_terms(ctx, &target, terms)
                    })?,
                );
            }
            Command::Experiment(ExperimentCommand::Check { plan, catalog }) => {
                let plan = experiment::ExperimentPlan::load(&plan, catalog.as_deref())?;
                // A validated plan seals its final exam in the state root, so
                // a run that is not given the plan cannot read it later.
                splinter_sdk::sealed::record(ctx, &plan)?;
                emit(format, &plan);
            }
            Command::Source(SourceCommand::List) => emit(format, &sources::list(ctx)?),
            Command::Source(SourceCommand::Show { id }) => emit(format, &sources::show(ctx, &id)?),
            Command::Absorb(args) => {
                return absorb_session::absorb(ctx, self.splinter.trainer(), format, *args);
            }
            Command::Consolidate(args) => {
                return absorb_session::consolidate(ctx, self.splinter.trainer(), format, *args);
            }
            Command::Session(command) => return absorb_session::session(ctx, format, command),
            Command::Tenancy(command) => {
                return crate::tenancy_session::tenancy(ctx, format, command)
            }
            Command::Withdraw(command) => {
                return crate::withdraw_session::withdraw(ctx, format, command)
            }
            Command::Claims(command) => return absorb_session::claims(ctx, format, command),
            Command::Tasks(command) => return tasks_session::tasks(ctx, format, command),
            Command::Critique(args) => {
                let set = resolve_set(ctx, &args.experience_set)?;
                let solver = ModelRef::policy_default();
                let arguments =
                    json!({ "experience_set": set, "critic": args.critic, "retry": args.retry });
                let critiqued = record(ctx, "critique", &arguments, |run| {
                    critique_set(
                        ctx,
                        &CritiqueRequest {
                            set: &set,
                            critic: &args.critic,
                            solver: &solver,
                            retries: args.retry,
                            deadline: None,
                            cancel: run.cancel_token(),
                        },
                    )
                })?;
                emit(format, &critiqued);
            }
            Command::Judge(JudgeCommand::Calibrate { labelled, judge }) => {
                let arguments = json!({ "labelled": labelled, "judge": judge });
                let calibrated = record(ctx, "judge calibrate", &arguments, |_| {
                    calibrate_judge(ctx, &labelled, &judge)
                })?;
                emit(format, &calibrated);
            }
            Command::Judge(JudgeCommand::Measure { tasks, judge, fit }) => {
                let set = resolve_task_set(ctx, &tasks)?;
                let judging = if fit {
                    Judging::Fit
                } else {
                    Judging::Reference
                };
                let arguments = json!({ "tasks": tasks, "judge": judge, "fit": fit });
                let measured = record(ctx, "judge measure", &arguments, |_| {
                    measure_judge(ctx, &set, &judge, judging)
                })?;
                emit(format, &measured);
            }
            Command::Experiences(ExperiencesCommand::List) => {
                emit(format, &experiences::list(ctx)?)
            }
            Command::Experiences(ExperiencesCommand::Show { id, graph }) => {
                emit(format, &experiences::show(ctx, &id, graph)?);
            }
            Command::Experiences(ExperiencesCommand::Replay { id }) => {
                emit(format, &experiences::replay(ctx, &id)?);
            }
            Command::Experiences(ExperiencesCommand::IngestHarbor { task_set, trials }) => {
                let set = resolve_task_set(ctx, &task_set)?;
                let arguments = json!({ "task_set": set, "trials": trials });
                let ingested = record(ctx, "experiences ingest-harbor", &arguments, |_| {
                    splinter_sdk::harbor::ingest_harbor_trials(ctx, &set, &trials)
                })?;
                emit(format, &ingested);
            }
            Command::Experiences(ExperiencesCommand::IngestSessions {
                paths,
                seed,
                development_percent,
                exam_percent,
                development_from,
                exam_from,
                max_bytes,
                redact,
                usage_policy,
            }) => {
                if u16::from(development_percent) + u16::from(exam_percent) > 100 {
                    return Err(Error::Refused(
                        "--development-percent and --exam-percent add up to more than 100".into(),
                    ));
                }
                // seed: drawn when not given, and reported, so the sides can be rebuilt.
                let seed = seed.unwrap_or_else(|| {
                    std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), 0_u8)
                });
                let intake = splinter_sdk::observed::ObservedIntake {
                    sides: splinter_sdk::data::observed::SidePolicy {
                        seed,
                        development_percent,
                        exam_percent,
                        development_from,
                        exam_from,
                    },
                    max_bytes,
                    redact,
                    usage_policy,
                };
                let arguments = json!({
                    "paths": paths, "sides": intake.sides, "max_bytes": max_bytes,
                    "redact": redact, "usage_policy": usage_policy
                });
                let ingested = record(ctx, "experiences ingest-sessions", &arguments, |_| {
                    splinter_sdk::observed::ingest_observed_sessions(ctx, &paths, &intake)
                })?;
                emit(format, &ingested);
                if !ingested.report.refused.is_empty() {
                    return Ok(Exit::Failed);
                }
            }
            Command::Experiences(ExperiencesCommand::IngestBench {
                exports,
                assume_set,
            }) => {
                let options = splinter_sdk::bench::IngestOptions {
                    assume_set: assume_set.map(Into::into),
                };
                let arguments = json!({ "exports": exports, "assume_set": assume_set.map(|s| format!("{s:?}")) });
                let ingested = record(ctx, "experiences ingest-bench", &arguments, |_| {
                    splinter_sdk::bench::ingest_bench_trials(ctx, &exports, options)
                })?;
                emit(format, &ingested);
                // A refused trial did not become an experience.
                if !ingested.report.refused.is_empty() {
                    return Ok(Exit::Failed);
                }
            }
            Command::Experiences(ExperiencesCommand::Diagnose(args)) => {
                let report = splinter_sdk::bench::diagnose::diagnose_dirs(&args.dirs);
                emit(format, &report);
                if !report.refused.is_empty() {
                    return Ok(Exit::Failed);
                }
            }
            Command::Experiences(ExperiencesCommand::Capabilities(args)) => {
                use splinter_sdk::bench::capabilities::{
                    capability_report, CapabilityRequest, StoredCapabilities,
                };
                let report = capability_report(&CapabilityRequest {
                    dirs: &args.dirs,
                    labels: &args.labels,
                    policy: args.policy.as_deref(),
                });
                let stored = StoredCapabilities::keep(ctx, report)?;
                emit(format, &stored);
                if !stored.report.refused.is_empty() {
                    return Ok(Exit::Failed);
                }
            }
            Command::Experiences(ExperiencesCommand::CompareArms(args)) => {
                crate::compare_session::compare_arms(ctx, format, *args)?;
            }
            Command::Experiences(ExperiencesCommand::Import(args)) => {
                let source = splinter_sdk::store::StateRoot::new(args.from.clone());
                let arguments = json!({ "from": args.from, "sets": args.sets });
                let imported = record(ctx, "experiences import", &arguments, |_| {
                    splinter_sdk::set_import::import_sets(ctx, &source, &args.sets)
                })?;
                emit(format, &imported);
            }
            Command::Experiences(ExperiencesCommand::IngestHf(args)) => {
                crate::hub_session::ingest_bundle(ctx, format, args)?;
            }
            Command::Experiences(ExperiencesCommand::Compare {
                candidate,
                baseline,
                interval_seed,
                strata,
            }) => compare_session::compare_sets(
                ctx,
                format,
                &candidate,
                &baseline,
                interval_seed,
                strata.cutoffs(),
            )?,
            Command::Dataset(command) => {
                if !conversation_dataset::dispatch(ctx, format, command)? {
                    return Ok(Exit::Failed);
                }
            }
            Command::Goal(command) => {
                if !crate::goal_session::run(format, command)? {
                    return Ok(Exit::Refused);
                }
            }
            Command::Release(ReleaseCommand::List { lineage: false, .. }) => {
                emit(format, &release::list(ctx)?)
            }
            Command::Release(ReleaseCommand::List {
                lineage: true,
                depth,
            }) => emit(format, &lineages::releases(ctx, depth)?),
            Command::Release(ReleaseCommand::Export {
                release,
                out,
                gguf: None,
            }) => {
                emit(
                    format,
                    &release::standalone::export_release(ctx, &release, &out)?,
                );
            }
            Command::Release(ReleaseCommand::Export {
                release,
                out,
                gguf: Some(tier),
            }) => {
                return crate::release_session::export_gguf(
                    ctx,
                    self.splinter.trainer(),
                    format,
                    (&release, &tier),
                    &out,
                );
            }
            Command::Release(ReleaseCommand::Merge { release, out }) => {
                return crate::release_session::merge(
                    ctx,
                    self.splinter.trainer(),
                    format,
                    &release,
                    &out,
                );
            }
            Command::Release(ReleaseCommand::DeleteArtifact { release, apply }) => {
                crate::release_session::delete_artifact(ctx, format, &release, apply)?;
            }
            Command::Release(ReleaseCommand::Admit {
                run,
                alias,
                unrestricted,
            }) => crate::release_session::admit(ctx, format, run, alias, unrestricted)?,
            Command::Rollback { alias, to, yes } => {
                return crate::release_session::rollback(ctx, format, alias, to, yes);
            }
            Command::Eval(EvalArgs {
                command: Some(EvalCommand::Matrix { alias }),
                ..
            }) => emit(format, &release::continual::matrix(ctx, &alias)?),
            Command::Eval(args) => crate::eval_session::eval(ctx, format, &args)?,
            Command::ExamReport(command) => exam_session::report(ctx, format, command)?,
            Command::ExamSet(command) => exam_session::set(ctx, format, command)?,
            Command::Select(args) => emit(format, &exam_session::select(ctx, &args)?),
            Command::Exam(args) if args.exam_set.is_some() => {
                emit(format, &exam_session::powered(ctx, &args)?);
            }
            Command::Exam(args) => {
                let retrieve = &args.retrieval;
                let arguments = json!({
                    "candidate": args.candidate,
                    "judge": args.judge,
                    "prompt": args.prompt,
                    "retrieve": retrieve.sources,
                    "passages": retrieve.passages,
                    "reranker": retrieve.reranker,
                    "interval_seed": args.interval_seed,
                });
                // The library is made (or read back) before the exam starts:
                // it needs the embedding model, which the exam's queries use
                // too.
                let embedder;
                let library;
                let reader;
                let retrieval = if retrieve.sources.is_empty() {
                    None
                } else {
                    embedder = ctx.embedder()?;
                    library = library_of(ctx, &retrieve.sources, &*embedder)?.1;
                    reader = crate::ask_session::reader_of(ctx, retrieve)?;
                    Some(Retrieval {
                        library: &library,
                        embedder: &*embedder,
                        passages: retrieve.passages,
                        rerank: reader.as_ref().map(|reader| Rerank {
                            reranker: reader,
                            candidates: candidates_for(retrieve.passages),
                        }),
                    })
                };
                emit(
                    format,
                    &record(ctx, "exam", &arguments, |run| {
                        examine(
                            ctx,
                            &ExamineRequest {
                                candidate: &args.candidate,
                                base: None,
                                judge: args.judge.as_ref(),
                                prompted: args.prompt.as_deref(),
                                retrieval: retrieval.as_ref(),
                                interval_seed: run.seed("interval-seed", args.interval_seed)?,
                            },
                            &run.cancel_token(),
                        )
                    })?,
                );
            }
            Command::State(StateCommand::Status) => emit(format, &state::storage(ctx)?),
            Command::State(StateCommand::Maintain { collect }) => {
                emit(format, &state::maintain(ctx, collect)?);
            }
            Command::State(StateCommand::Unpin { holder }) => {
                emit(format, &state::unpin(ctx, &holder)?);
            }
            Command::State(StateCommand::Verify { deep }) => {
                let verified = state::verify(ctx, deep)?;
                emit(format, &verified);
                return Ok(if verified.is_sound() {
                    Exit::Ok
                } else {
                    Exit::Failed
                });
            }
            Command::State(StateCommand::Repair { from, accept_loss }) => {
                let repaired = state::repair(ctx, from, accept_loss)?;
                emit(format, &repaired);
                return Ok(if repaired.unresolved == 0 {
                    Exit::Ok
                } else {
                    Exit::Failed
                });
            }
            Command::State(StateCommand::Archive {
                file,
                no_artifacts,
                since,
            }) => emit(format, &state::archive(ctx, &file, no_artifacts, since)?),
            Command::State(StateCommand::Pack) => emit(format, &state::pack(ctx)?),
            Command::State(StateCommand::Restore { files }) => {
                emit(format, &state::restore(ctx, &files)?);
            }
            Command::Runs(RunsCommand::List) => emit(format, &runs::list(ctx)?),
            Command::Runs(RunsCommand::Show { id }) => emit(format, &runs::show(ctx, &id)?),
            Command::Runs(RunsCommand::Cancel { id }) => emit(format, &runs::cancel(ctx, &id)?),
            Command::Jobs(crate::cli::JobsArgs {
                command: Some(crate::cli::JobsCommand::RunServed(args)),
            }) => return crate::jobs_session::run_served(ctx, format, *args),
            Command::Jobs(args) => return crate::jobs_session::jobs(&self.splinter, format, args),
            Command::Project(_) => unreachable!("`splinter project` is routed before this match"),
            // Runs in `main` before a session is built: it needs none.
            Command::Config(_) => unreachable!("`splinter config` runs before a session"),
            Command::CliReference(args) => return Ok(crate::cli::reference::run(&args)),
            Command::Publish(args) => return crate::hub_session::publish(ctx, format, args),
            Command::Lineage(args) => {
                let request = LineageRequest {
                    direction: args.direction(),
                    id: args.id,
                    depth: args.depth,
                };
                emit(format, &lineage(ctx, &request)?);
            }
        }
        Ok(Exit::Ok)
    }
}
