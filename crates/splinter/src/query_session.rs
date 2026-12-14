// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements command-line tools that a script or an agent
// drives as surely as a person, for its clients. If your team needs
// expertise in machine-readable interfaces to learning systems, you can
// procure our services by sending an email to info@swedishembedded.com.

//! `splinter query`: each read of the SDK's `query`, printed as the value
//! itself with `--json` or `--yaml`, or as text for a person. Text read from
//! a run (task ids, trace content, tool output) is untrusted: the text form
//! prints it with control characters replaced, so it cannot drive the
//! terminal.

use std::fmt::Write as _;
use std::path::PathBuf;

use serde::Serialize;
use splinter_sdk::factory::run::ReadFrom;
use splinter_sdk::project::{self, Project, ProjectSnapshot};
use splinter_sdk::query::{
    self, ArmSide, Events, Page, Paged, QueryError, Record, RunSummary, Split, StageOrigin,
    StageRow, TrialDetail, TrialFilter, TrialRow,
};
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{ArmArg, PageArgs, QueryCommand};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

fn page(args: PageArgs) -> Result<Page, Error> {
    Page::numbered(args.page, args.page_size).map_err(refused)
}

fn queried(e: QueryError) -> Error {
    refused(e)
}

fn side(arm: ArmArg) -> ArmSide {
    match arm {
        ArmArg::Baseline => ArmSide::Baseline,
        ArmArg::Candidate => ArmSide::Candidate,
    }
}

/// The project `dir` names (default: the working directory), as a snapshot.
/// Job records are read from the state root in effect, so the project of
/// another directory cannot pin a different one.
fn project_snapshot(
    splinter: &Splinter,
    config: &Config,
    dir: Option<PathBuf>,
) -> Result<ProjectSnapshot, Error> {
    let dir = dir.unwrap_or_else(|| config.working_dir.clone());
    let project = Project::load(&dir).map_err(refused)?;
    let elsewhere =
        std::fs::canonicalize(&dir).ok() != std::fs::canonicalize(&config.working_dir).ok();
    if let Some(state) = project.state.as_ref().filter(|_| elsewhere) {
        if state != config.state_root.path() {
            return Err(refused(format!(
                "{} pins the state root {}, which is not the one in effect; run from that directory",
                dir.display(),
                state.display()
            )));
        }
    }
    project::snapshot(config, &splinter.jobs(), &project)
}

/// Runs one `query` verb.
pub fn query(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    command: QueryCommand,
) -> Result<Exit, Error> {
    match command {
        QueryCommand::Project { dir } => {
            emit(format, &project_snapshot(splinter, config, dir)?);
        }
        QueryCommand::Runs { roots } => {
            let roots = if roots.is_empty() {
                vec![std::env::current_dir().map_err(refused)?]
            } else {
                roots
            };
            emit(
                format,
                &Runs(query::runs(&roots, &config.jobs.owner).map_err(queried)?),
            );
        }
        QueryCommand::Stages { run } => {
            // A recipe that does not resolve here lists its unbegun stages by id.
            let plan = splinter_sdk::factory::resolve_run(config, &run)
                .ok()
                .map(|resolved| resolved.plan);
            emit(
                format,
                &Stages(query::stages(&run, &config.jobs.owner, plan.as_ref()).map_err(queried)?),
            );
        }
        QueryCommand::Trials {
            run,
            stage,
            arm,
            filter,
            page: at,
        } => {
            let filter: TrialFilter = filter
                .as_deref()
                .unwrap_or_default()
                .parse()
                .map_err(refused)?;
            let trials = match arm {
                None => query::trials(&run, &stage, page(at)?, &filter),
                Some(arm) => query::arm_trials(&run, &stage, side(arm), page(at)?, &filter)
                    .map(|arm| arm.trials),
            }
            .map_err(queried)?;
            emit(format, &Trials(trials));
        }
        QueryCommand::Trial {
            run,
            stage,
            arm,
            slot,
            attempt,
            page: at,
        } => {
            let trial = match arm {
                None => query::trial(&run, &stage, &slot, attempt, page(at)?),
                Some(arm) => query::arm_trial(&run, &stage, side(arm), &slot, attempt, page(at)?),
            }
            .map_err(queried)?;
            emit(format, &Trial(trial));
        }
        QueryCommand::Records {
            run,
            dataset,
            validation,
            page: at,
        } => {
            let split = if validation {
                Split::Validation
            } else {
                Split::Train
            };
            let records = query::records(&run, &dataset, split, page(at)?).map_err(queried)?;
            emit(format, &Records(records));
        }
        QueryCommand::Progress {
            run,
            stage,
            page: at,
        } => {
            let progress = query::progress(&run, &stage, page(at)?).map_err(queried)?;
            emit(format, &Progress(progress));
        }
        QueryCommand::Evaluations { run, seed } => {
            let seed = splinter_sdk::seed::resolve("seed", seed);
            let evaluations = query::evaluations(&run, seed).map_err(queried)?;
            emit(format, &Evaluations { seed, evaluations });
        }
        QueryCommand::Compute { run } => {
            return crate::compute_query_session::compute(splinter, config, format, &run);
        }
        QueryCommand::Loop { dir, seed } => {
            return crate::campaign_query_session::generations(format, &dir, seed);
        }
        QueryCommand::Study { study, out, seed } => {
            return crate::campaign_query_session::arms(config, format, &study, &out, seed);
        }
        QueryCommand::Probe { run, seed } => {
            return crate::campaign_query_session::probe(format, &run, seed);
        }
        QueryCommand::View { command } => {
            return crate::saved_view_session::view(config, format, command);
        }
        QueryCommand::Compare { runs, seed } => {
            let seed = splinter_sdk::seed::resolve("seed", seed);
            emit(
                format,
                &Compared(query::compare::runs(&runs, seed).map_err(refused)?),
            );
        }
        QueryCommand::Events { run, since, limit } => {
            let events = query::events(&run, since, Page::new(0, limit).map_err(refused)?)
                .map_err(queried)?;
            emit(format, &EventsReport(events));
        }
    }
    Ok(Exit::Ok)
}

/// `text` safe to print: every control character but a newline or a tab
/// shown as a space.
fn clean(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_control() && c != '\n' && c != '\t' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// `text` on one line, cut to `chars`.
fn line(text: &str, chars: usize) -> String {
    let flat: String = clean(text).split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > chars {
        format!("{}...", flat.chars().take(chars).collect::<String>())
    } else {
        flat
    }
}

fn or_dash<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "-".to_owned(), |v| v.to_string())
}

fn footer<T>(paged: &Paged<T>) -> String {
    let shown = paged.items.len() as u64;
    let first = if shown == 0 { 0 } else { paged.offset + 1 };
    let mut out = format!("{first}-{} of {}", paged.offset + shown, paged.total);
    if let Some(next) = paged.next {
        let _ = write!(out, " (next page from {})", next + 1);
    }
    out.push('\n');
    out
}

#[derive(Serialize)]
#[serde(transparent)]
struct Runs(Vec<RunSummary>);

impl Report for Runs {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no run directories found\n".into();
        }
        let mut out = String::new();
        for run in &self.0 {
            let s = &run.stages;
            let _ = writeln!(
                out,
                "{}  {}  {} stages: {} completed, {} running, {} pending, {} failed{}{}",
                run.path.display(),
                clean(run.recipe.as_deref().unwrap_or("?")),
                s.total,
                s.completed,
                s.running,
                s.pending,
                s.failed,
                if run.finished { ", finished" } else { "" },
                match run.read_from {
                    ReadFrom::Files => " (read from its files)",
                    ReadFrom::Database => "",
                }
            );
        }
        out
    }
}

fn origin(row: &StageRow) -> String {
    match &row.origin {
        StageOrigin::Ran => "ran".into(),
        StageOrigin::Reused => "reused".into(),
        StageOrigin::ImportedByFork { source } => format!("forked from {}", source.display()),
        StageOrigin::Halted { reason } => format!("halted: {}", line(reason, 80)),
        StageOrigin::Waiting => "waiting".into(),
        StageOrigin::Running => "running".into(),
        StageOrigin::Failed => format!("failed: {}", line(row.error.as_deref().unwrap_or("?"), 80)),
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Stages(Vec<StageRow>);

impl Report for Stages {
    fn human(&self) -> String {
        let mut out = String::new();
        for row in &self.0 {
            let seconds = row
                .started_at
                .zip(row.finished_at)
                .map(|(start, end)| format!("{}s", end.saturating_sub(start)));
            let product = row
                .product
                .as_deref()
                .map(|p| p.rsplit(':').next().unwrap_or(p));
            let _ = writeln!(
                out,
                "{:<32} {:<20} {:<10} {:>7}  {:<12}  {}",
                clean(&row.key),
                row.operation,
                row.state,
                or_dash(seconds),
                product.map_or_else(|| "-".to_owned(), |p| p.chars().take(12).collect()),
                origin(row)
            );
        }
        out
    }
}

fn grade(row: &TrialRow) -> &'static str {
    match (row.trial.grade.counted, row.trial.grade.passed) {
        (false, _) => "uncounted",
        (true, Some(true)) => "passed",
        (true, _) => "failed",
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Trials(Paged<TrialRow>);

impl Report for Trials {
    fn human(&self) -> String {
        let mut out = String::new();
        for row in &self.0.items {
            let _ = writeln!(
                out,
                "{:<48} a{}  {:<9} {:>8} {:>9}  {}{}",
                line(&row.trial.slot.to_string(), 48),
                row.trial.attempt,
                grade(row),
                or_dash(row.seconds.map(|s| format!("{s:.0}s"))),
                or_dash(row.tokens.map(|t| format!("{t}tok"))),
                line(row.trial.model.as_deref().unwrap_or("-"), 40),
                if row.trial.guided { " guided" } else { "" }
            );
        }
        out + &footer(&self.0)
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Trial(TrialDetail);

impl Report for Trial {
    fn human(&self) -> String {
        let row = &self.0.row;
        let mut out = format!(
            "{} attempt {} (kept: {:?}): {}, {}, {}\n",
            line(&row.trial.slot.to_string(), 80),
            row.trial.attempt,
            self.0.attempts,
            grade(row),
            or_dash(row.seconds.map(|s| format!("{s:.0}s"))),
            line(row.trial.model.as_deref().unwrap_or("no model"), 60),
        );
        if let Some(why) = &self.0.trace_unreadable {
            let _ = writeln!(out, "trace unreadable: {}", line(why, 200));
        }
        let Some(trace) = &self.0.trace else {
            return out + "no trace\n";
        };
        for step in &trace.steps.items {
            let _ = writeln!(
                out,
                "\n[{}] {}{} {}",
                step.step_id,
                step.role,
                if step.copied_context { " (copied)" } else { "" },
                step.timestamp.as_deref().unwrap_or("")
            );
            if !step.content.is_empty() {
                let _ = writeln!(out, "{}", clean(&step.content));
            }
            for call in &step.tool_calls {
                let _ = writeln!(
                    out,
                    "  -> {}({})",
                    clean(&call.name),
                    line(&call.arguments.to_string(), 300)
                );
                if let Some(result) = &call.result {
                    let _ = writeln!(out, "  <- {}", line(result, 300));
                }
            }
            for observation in &step.observations {
                let _ = writeln!(out, "  <- {}", line(observation, 300));
            }
        }
        out + "\nsteps " + &footer(&trace.steps)
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Records(Paged<Record>);

impl Report for Records {
    fn human(&self) -> String {
        let mut out = String::new();
        for record in &self.0.items {
            let from = record.provenance.as_ref().map_or_else(
                || "(no provenance)".to_owned(),
                |p| {
                    format!(
                        "{} supervised {:?}",
                        line(p.slot.as_deref().or(p.task.as_deref()).unwrap_or("?"), 60),
                        p.supervised_messages
                    )
                },
            );
            let _ = writeln!(
                out,
                "{:>6}  {}  {}",
                record.line,
                from,
                line(&record.record.to_string(), 80)
            );
        }
        out + &footer(&self.0)
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Progress(query::ProgressPage);

impl Report for Progress {
    fn human(&self) -> String {
        let page = &self.0;
        let Some(file) = &page.file else {
            return format!("{}: no progress kept\n", clean(&page.stage));
        };
        let mut out = format!(
            "{} ({}): {} frames, {} unreadable\n",
            clean(file),
            crate::output::word(&page.source),
            page.frames,
            page.unreadable
        );
        for point in &page.points.items {
            let _ = writeln!(
                out,
                "  seg {} step {}/{}  loss {}  {}",
                point.segment,
                point.step,
                or_dash(point.steps),
                or_dash(point.loss.map(|l| format!("{l:.4}"))),
                or_dash(point.seconds.map(|s| format!("{s:.0}s")))
            );
        }
        out + &footer(&page.points)
    }
}

#[derive(Serialize)]
struct Evaluations {
    seed: u64,
    evaluations: Vec<query::Evaluation>,
}

impl Report for Evaluations {
    fn human(&self) -> String {
        let mut out = format!("intervals bootstrapped from seed {}\n", self.seed);
        if self.evaluations.is_empty() {
            out.push_str("no evaluations\n");
        }
        for e in &self.evaluations {
            let _ = writeln!(
                out,
                "{:<28} {:<20} {:<14} difference {}  p {}  pairs {}",
                clean(&e.stage),
                clean(&e.candidate),
                e.decision.as_deref().unwrap_or("-"),
                or_dash(e.difference.map(|d| format!("{d:+.4}"))),
                or_dash(e.p.map(|p| format!("{p:.4}"))),
                or_dash(e.pairs)
            );
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Compared(query::compare::RunComparison);

impl Report for Compared {
    fn human(&self) -> String {
        let c = &self.0;
        let mut out = format!("intervals bootstrapped from seed {}\n", c.seed);
        for (i, run) in c.runs.iter().enumerate() {
            let _ = writeln!(out, "  [{i}] {}", run.display());
        }
        if c.evaluations.is_empty() {
            out.push_str("no evaluations\n");
        }
        let rate = |share: Option<splinter_sdk::measure::pilot::Share>| {
            or_dash(share.map(|s| format!("{:.3} [{:.3}, {:.3}]", s.value, s.low, s.high)))
        };
        for e in &c.evaluations {
            let _ = writeln!(out, "{}", clean(&e.stage));
            for (i, side) in e.sides.iter().enumerate() {
                let _ = match &side.evaluation {
                    Some(m) => writeln!(
                        out,
                        "  [{i}] candidate {}  baseline {}  {}",
                        rate(m.candidate_arm.pass_rate),
                        rate(m.baseline.pass_rate),
                        m.decision.as_deref().unwrap_or("-")
                    ),
                    None => writeln!(out, "  [{i}] no such evaluation"),
                };
            }
            for pair in &e.pairs {
                let head = format!("  [{}] vs [{}]", pair.left, pair.right);
                match &pair.paired {
                    Some(p) => {
                        let interval =
                            or_dash(p.interval.map(|i| {
                                format!("{:+.4} [{:+.4}, {:+.4}]", i.mean, i.low, i.high)
                            }));
                        let _ = writeln!(
                            out,
                            "{head}: comparable, difference {interval} over {} tasks",
                            p.tasks
                        );
                    }
                    None => {
                        let aspects: Vec<String> = pair
                            .differences
                            .iter()
                            .map(|d| crate::output::word(&d.aspect))
                            .collect();
                        let _ = writeln!(out, "{head}: incomparable ({})", aspects.join(", "));
                    }
                }
            }
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct EventsReport(Events);

impl Report for EventsReport {
    fn human(&self) -> String {
        let mut out = String::new();
        for event in &self.0.items {
            let _ = writeln!(
                out,
                "{:>6} {} {:<20} {} {}",
                event.line,
                or_dash(event.at),
                event.kind.as_deref().map_or_else(|| "?".to_owned(), clean),
                line(event.subject.as_deref().unwrap_or(""), 30),
                line(&event.detail.to_string(), 120)
            );
        }
        let _ = writeln!(
            out,
            "next line {}{}",
            self.0.next,
            if self.0.more { " (more follow)" } else { "" }
        );
        out
    }
}

impl Report for ProjectSnapshot {
    fn human(&self) -> String {
        let project = &self.project;
        let mut out = format!("project {}\n", project.dir.display());
        let paths = |label: &str, paths: Vec<&std::path::Path>| {
            let shown: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
            format!("{label:<17}{}\n", shown.join(", "))
        };
        out += &paths("file", project.file.as_deref().into_iter().collect());
        out += &paths(
            "run roots",
            project.runs.iter().map(PathBuf::as_path).collect(),
        );
        out += &paths("state root", vec![self.state.as_path()]);
        out += &paths(
            "job attempt root",
            project.job_attempt_root.as_deref().into_iter().collect(),
        );
        out += &paths(
            "bindings",
            project.bindings.as_deref().into_iter().collect(),
        );
        if self.runs.is_empty() {
            out.push_str("no runs found\n");
        }
        for run in &self.runs {
            let job = run.job.as_ref().map_or_else(String::new, |job| {
                format!(
                    "  job {} {}",
                    job.record.spec.as_str(),
                    job.record.state.as_str()
                )
            });
            let _ = writeln!(
                out,
                "{:<10} {}  {}{job}",
                run.verdict.as_str(),
                run.run.display(),
                line(&run.reason, 100)
            );
        }
        out
    }
}
