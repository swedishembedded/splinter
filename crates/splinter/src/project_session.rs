// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! `run --detach`, `resume --detach`, `fork --detach`, `derive corrections --detach` and
//! `project ...`: argument handling and
//! output only; the work is `splinter_sdk::project`'s.

use splinter_sdk::factory::resolve_run;
use splinter_sdk::factory::run::ReadFrom;
use splinter_sdk::project::{
    self, ControllerCommand, Detached, ProjectStatus, Recovery, RunSummary, Verdict,
};
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{Command, DeriveCommand, ProjectCommand};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// Run `command` when it starts a detached controller or is `project`;
/// hand it back otherwise.
pub fn route(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    command: Command,
) -> Result<Result<Exit, Error>, Box<Command>> {
    let controller = || {
        controller.ok_or_else(|| {
            Error::Refused(
                "this executable cannot name itself, so no controller can be started as a job"
                    .into(),
            )
        })
    };
    Ok(match command {
        Command::Run(args) if args.detach => (|| {
            let bindings = crate::factory_session::bound(config, &args.bindings)?;
            let resolved = crate::factory_session::resolve_seeded(config, &args.recipe, &bindings)?;
            let jobs = splinter.jobs();
            let detached = project::detach(
                config,
                &jobs,
                controller()?,
                &resolved,
                &args.out,
                args.status.bind(),
            )?;
            emit(format, &detached);
            Ok(Exit::Ok)
        })(),
        Command::Fork(args) if args.detach => (|| {
            let resolved = crate::factory_session::forked_recipe(config, &args)?;
            let sources: Vec<&std::path::Path> = args.runs.iter().map(|r| r.as_path()).collect();
            let jobs = splinter.jobs();
            let forked =
                project::fork(config, &jobs, controller()?, &resolved, &sources, &args.out)?;
            crate::factory_session::report_fork(&forked.reused, &sources);
            emit(format, &forked.detached);
            Ok(Exit::Ok)
        })(),
        Command::Resume(args) if args.detach => (|| {
            let resolved =
                resolve_run(config, &args.run).map_err(|e| Error::Refused(e.to_string()))?;
            if args.no_serve_status {
                splinter_sdk::endpoint::forget(&args.run)?;
            }
            let jobs = splinter.jobs();
            let detached = project::detach(
                config,
                &jobs,
                controller()?,
                &resolved,
                &args.run,
                args.status.bind(),
            )?;
            emit(format, &detached);
            Ok(Exit::Ok)
        })(),
        Command::Derive(DeriveCommand::Corrections(args)) if args.detach => (|| {
            crate::derive_session::corrections_detached(
                splinter,
                config,
                format,
                controller()?,
                *args,
            )
        })(),
        Command::Project(ProjectCommand::Status) => (|| {
            let project = project::Project::load(&config.working_dir)
                .map_err(|e| Error::Refused(e.to_string()))?;
            emit(
                format,
                &project::status(config, &splinter.jobs(), &project)?,
            );
            Ok(Exit::Ok)
        })(),
        Command::Project(ProjectCommand::Serve {
            listen,
            allow_plaintext,
        }) => serve(splinter, config, listen, allow_plaintext),
        Command::Project(ProjectCommand::Recover { apply }) => (|| {
            let project = project::Project::load(&config.working_dir)
                .map_err(|e| Error::Refused(e.to_string()))?;
            let recovery =
                project::recover(config, &splinter.jobs(), &project, controller()?, apply)?;
            emit(format, &recovery);
            Ok(Exit::Ok)
        })(),
        other => return Err(Box::new(other)),
    })
}

impl Report for Detached {
    fn human(&self) -> String {
        let what = if self.launched {
            format!("launched as job {}", self.job.spec.as_str())
        } else {
            format!(
                "its controller job {} is {} already; nothing was launched",
                self.job.spec.as_str(),
                self.job.state.as_str()
            )
        };
        let mut out = format!("run {}: {what}\n", self.run.display());
        if let Some(launch) = &self.job.launch {
            out.push_str(&format!("  output: {launch}\n"));
        }
        out.push_str("  `splinter project status` follows it\n");
        out
    }
}

/// One run as lines: its verdict and path, why, and what a person can do.
fn run_lines(run: &RunSummary) -> String {
    let mut out = format!("{:<10} {}\n", run.verdict.as_str(), run.run.display());
    out.push_str(&format!("           {}\n", run.reason));
    let committed = run
        .stages
        .iter()
        .filter(|stage| stage.state == "completed")
        .count();
    if !run.stages.is_empty() {
        let from = match run.read_from {
            Some(ReadFrom::Files) => " (read from its files)",
            _ => "",
        };
        out.push_str(&format!(
            "           {committed} of {} recorded stages committed{from}\n",
            run.stages.len()
        ));
    }
    if let Some(action) = &run.action {
        out.push_str(&format!("           {action}\n"));
    }
    out
}

impl Report for ProjectStatus {
    fn human(&self) -> String {
        let mut out = format!("project {}", self.project.display());
        if let Some(file) = &self.file {
            out.push_str(&format!(" ({})", file.display()));
        }
        out.push_str(&format!("\nstate   {}\n", self.state.display()));
        if self.runs.is_empty() {
            out.push_str("no runs found\n");
        }
        for run in &self.runs {
            out.push_str(&run_lines(run));
        }
        out
    }
}

impl Report for Recovery {
    fn human(&self) -> String {
        let mut out = String::new();
        if !self.applied {
            out.push_str("dry run: nothing was changed (--apply acts)\n");
        }
        for job in &self.reconciled {
            out.push_str(&format!(
                "reconciled job {}: {}\n",
                job.spec.as_str(),
                job.state.as_str()
            ));
        }
        for restart in &self.restarted {
            let what = match (self.applied, restart.launched) {
                (false, _) => "would restart its controller",
                (true, true) => "restarted its controller",
                (true, false) => "a controller was started by another process first",
            };
            out.push_str(&format!("{what}: {}", restart.run.display()));
            if let Some(job) = &restart.job {
                out.push_str(&format!(" (job {})", job.spec.as_str()));
            }
            out.push('\n');
        }
        let needs: Vec<&RunSummary> = self
            .runs
            .iter()
            .filter(|run| {
                matches!(
                    run.verdict,
                    Verdict::Changed | Verdict::Cancelled | Verdict::Attention
                )
            })
            .collect();
        if !needs.is_empty() {
            out.push_str("needs a person:\n");
            for run in needs {
                out.push_str(&run_lines(run));
            }
        }
        if out.is_empty() {
            out.push_str("nothing to recover\n");
        }
        out
    }
}

/// `project serve`: the project read-only over HTTP until interrupted.
fn serve(
    splinter: &Splinter,
    config: &Config,
    listen: std::net::SocketAddr,
    allow_plaintext: bool,
) -> Result<Exit, Error> {
    use splinter_sdk::endpoint::{
        self, Bind, Routes, ServerTls, Token, PROJECT_AUTHORITY_FILE, PROJECT_TOKEN_FILE,
    };
    let project =
        project::Project::load(&config.working_dir).map_err(|e| Error::Refused(e.to_string()))?;
    let bind = Bind {
        address: listen,
        allow_plaintext,
    };
    let tls = ServerTls::for_bind(&bind, &config.jobs.owner).map_err(Error::Refused)?;
    let authority_path = config.state_root.path().join(PROJECT_AUTHORITY_FILE);
    endpoint::publish_authority(tls.as_ref(), &authority_path).map_err(Error::Refused)?;
    let token = Token::generate().map_err(|e| Error::Refused(format!("a token: {e}")))?;
    let token_path = config.state_root.path().join(PROJECT_TOKEN_FILE);
    token
        .write(&token_path)
        .map_err(|e| Error::Refused(format!("{}: {e}", token_path.display())))?;
    let listener = std::net::TcpListener::bind(listen)
        .map_err(|e| Error::Refused(format!("cannot listen on {listen}: {e}")))?;
    let address = listener
        .local_addr()
        .map_err(|e| Error::Refused(e.to_string()))?;
    let snapshot = || -> Result<serde_json::Value, String> {
        let snapshot =
            project::snapshot(config, &splinter.jobs(), &project).map_err(|e| e.to_string())?;
        serde_json::to_value(&snapshot).map_err(|e| e.to_string())
    };
    // A recipe that does not resolve here lists its unbegun stages by id.
    let plan_of = |run: &std::path::Path| {
        splinter_sdk::factory::resolve_run(config, run)
            .ok()
            .map(|resolved| resolved.plan)
    };
    let runs = || project::discover(&project);
    let routes = Routes::project(&project.dir, &runs, &config.jobs.owner, &snapshot, &plan_of)
        .reaching_sessions_with(splinter_sdk::attempts::sven_of(config));
    let trust = if tls.is_some() {
        format!(", its authority {}", authority_path.display())
    } else {
        String::new()
    };
    println!(
        "splinter project serve: {}://{address}/v1 (its token is {}{trust}; interrupt to stop)",
        if tls.is_some() { "https" } else { "http" },
        token_path.display()
    );
    endpoint::serve_until(
        &listener,
        &token,
        &routes,
        endpoint::Limits::default(),
        tls.as_ref(),
        &std::sync::atomic::AtomicBool::new(false),
    );
    Ok(Exit::Ok)
}
