// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! `splinter curation`: argument handling and output only; the work is
//! `splinter_sdk::curation`'s.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::Serialize;
use splinter_sdk::curation::{
    self, BatchKind, BatchReport, BatchRequest, CalibrateRequest, CalibrationRecord,
    CurationDecision, CurationExample, DatasetRequest, DecisionDataset, DecisionReply,
    Disagreement, ExampleRequest, Grade, Group, ModelComparison, PersonGrade, Queue, Verdict,
};
use splinter_sdk::data::Objective;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::query::TrialFilter;
use splinter_sdk::trajectories::TrialName;
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::curation::{AskArgs, CurationCommand, GroupArg, SelectionArgs};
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

/// The trials `args` select.
fn selection(args: &SelectionArgs) -> Result<Vec<TrialName>, Error> {
    if !args.slots.is_empty() {
        return Ok(args
            .slots
            .iter()
            .map(|slot| TrialName {
                run: args.run.clone(),
                stage: args.stage.clone(),
                slot: slot.clone(),
            })
            .collect());
    }
    let filter: TrialFilter = args.filter.parse().map_err(refused)?;
    curation::select(&args.run, &args.stage, &filter).map_err(refused)
}

fn digest(text: &str) -> Result<Digest, Error> {
    Digest::parse(text).map_err(refused)
}

fn objective(name: &str) -> Result<Objective, Error> {
    serde_json::from_value(serde_json::Value::from(name))
        .map_err(|_| refused(format!("{name} is not an objective")))
}

fn group(arg: GroupArg) -> Group {
    match arg {
        GroupArg::Unreviewed => Group::Unreviewed,
        GroupArg::Approved => Group::Approved,
        GroupArg::Rejected => Group::Rejected,
        GroupArg::NeedsReplay => Group::NeedsReplay,
        GroupArg::NeedsPerson => Group::NeedsPerson,
        GroupArg::Conflicting => Group::Conflicting,
    }
}

fn batch(
    config: &Config,
    kind: BatchKind,
    policy: String,
    selected: &SelectionArgs,
    ask: AskArgs,
) -> Result<BatchReport, Error> {
    let model = match kind {
        BatchKind::Propose => curation::decision_model_of(config, &policy, ask.model)?,
        BatchKind::Grade => ask.model.unwrap_or_default(),
    };
    curation::run_batch(
        config,
        &BatchRequest {
            kind,
            policy,
            selection: selection(selected)?,
            model,
            concurrency: ask.concurrency,
            out: ask.out,
        },
    )
}

/// Runs one `curation` verb in the working directory's project; a
/// decision model's training starts as a detached job of `controller`.
pub fn curation(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    command: CurationCommand,
) -> Result<Exit, Error> {
    let project = config.working_dir.as_path();
    let author = |given: Option<String>| given.unwrap_or_else(|| config.jobs.owner.clone());
    match command {
        CurationCommand::Grade {
            policy,
            selection: selected,
            model,
            concurrency,
            out,
        } => {
            let (graded_by, _) = curation::grading_policy(project, &policy).map_err(refused)?;
            if graded_by.model_criteria().next().is_some() {
                let model = model.ok_or_else(|| {
                    refused(format!(
                        "policy {} grades by its model role: name the model with --model",
                        graded_by.name
                    ))
                })?;
                let ask = AskArgs {
                    model: Some(model),
                    concurrency,
                    out,
                };
                let report = batch(config, BatchKind::Grade, policy, &selected, ask)?;
                emit(format, &Batch(report));
            } else {
                let graded = selection(&selected)?
                    .iter()
                    .map(|t| curation::grade_by_code(project, &policy, t))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(refused)?;
                emit(format, &Grades(graded));
            }
        }
        CurationCommand::PersonGrade {
            policy,
            trial: args,
            scores,
            evidence,
            author: by,
        } => {
            let mut parsed = BTreeMap::new();
            for score in &scores {
                let (name, value) = score
                    .split_once('=')
                    .ok_or_else(|| refused(format!("{score} is not CRITERION=VALUE")))?;
                let value: f64 = value
                    .parse()
                    .map_err(|_| refused(format!("{score}: {value} is not a number")))?;
                parsed.insert(name.to_owned(), (value, evidence.clone()));
            }
            let grade = curation::grade_by_person(
                project,
                &PersonGrade {
                    trial: trial(&args),
                    policy,
                    scores: parsed,
                    author: author(by),
                },
            )
            .map_err(refused)?;
            emit(format, &Grades(vec![grade]));
        }
        CurationCommand::Grades { trace } => {
            let trace = trace.as_deref().map(digest).transpose()?;
            let grades = curation::grades(project, trace.as_ref()).map_err(refused)?;
            emit(format, &Grades(grades));
        }
        CurationCommand::Disagreements { policy } => {
            let found = curation::disagreements(project, &policy).map_err(refused)?;
            emit(format, &Disagreements(found));
        }
        CurationCommand::Example {
            trial: args,
            objectives,
            grading,
            author: by,
        } => {
            let request = ExampleRequest {
                trial: trial(&args),
                objectives: objectives
                    .iter()
                    .map(|o| objective(o))
                    .collect::<Result<_, _>>()?,
                grading,
                author: author(by),
            };
            let example = curation::record_example(project, &request).map_err(refused)?;
            emit(format, &Examples(vec![example]));
        }
        CurationCommand::Examples => {
            emit(
                format,
                &Examples(curation::examples(project).map_err(refused)?),
            );
        }
        CurationCommand::Check { file } => {
            let problems = curation::policy_problems(&file).map_err(refused)?;
            let ok = problems.is_empty();
            emit(
                format,
                &Checked {
                    file: file.display().to_string(),
                    problems,
                },
            );
            return Ok(if ok { Exit::Ok } else { Exit::Failed });
        }
        CurationCommand::Propose {
            policy,
            selection: selected,
            ask,
        } => {
            let report = batch(config, BatchKind::Propose, policy, &selected, ask)?;
            emit(format, &Batch(report));
        }
        CurationCommand::Calibrate {
            policy,
            selection: selected,
            ask,
        } => {
            let model = curation::decision_model_of(config, &policy, ask.model)?;
            let record = curation::calibrate(
                config,
                &CalibrateRequest {
                    policy,
                    labelled: selection(&selected)?,
                    model,
                    concurrency: ask.concurrency,
                    out: ask.out,
                },
            )?;
            let met = record.meets();
            emit(format, &Calibrated(record));
            return Ok(if met { Exit::Ok } else { Exit::Failed });
        }
        CurationCommand::Queue {
            policy,
            group: only,
        } => {
            let mut queue = curation::queue(project, &policy, &[]).map_err(refused)?;
            if let Some(only) = only.map(group) {
                queue.entries.retain(|e| e.group == only);
            }
            emit(format, &QueueReport(queue));
        }
        CurationCommand::Accept {
            proposal,
            routine,
            policy,
            author: by,
        } => {
            let decided = if routine {
                let policy = policy.ok_or_else(|| refused("--routine names its --policy"))?;
                curation::accept_routine(project, &policy, &author(by)).map_err(refused)?
            } else {
                let id = digest(&proposal.ok_or_else(|| refused("name the proposal"))?)?;
                vec![
                    curation::decide(project, &id, &Verdict::Accept, &author(by))
                        .map_err(refused)?,
                ]
            };
            emit(format, &Decided(decided));
        }
        CurationCommand::Reject {
            proposal,
            reason,
            author: by,
        } => {
            let verdict = Verdict::Reject { reason };
            let decided = curation::decide(project, &digest(&proposal)?, &verdict, &author(by))
                .map_err(refused)?;
            emit(format, &Decided(vec![decided]));
        }
        CurationCommand::Change {
            proposal,
            decision,
            author: by,
        } => {
            let text = std::fs::read_to_string(&decision)
                .map_err(|e| refused(format!("{}: {e}", decision.display())))?;
            let decision: DecisionReply = serde_yaml::from_str(&text)
                .map_err(|e| refused(format!("{}: {e}", decision.display())))?;
            let verdict = Verdict::Change { decision };
            let decided = curation::decide(project, &digest(&proposal)?, &verdict, &author(by))
                .map_err(refused)?;
            emit(format, &Decided(vec![decided]));
        }
        CurationCommand::Dataset {
            policy,
            out,
            validation_share,
            seed,
        } => {
            let request = DatasetRequest {
                policy,
                out,
                validation_share,
                seed: splinter_sdk::seed::resolve("seed", seed),
            };
            let made = curation::decision_dataset(project, &request).map_err(refused)?;
            emit(format, &Dataset(made));
        }
        CurationCommand::Compare {
            policy,
            current,
            candidate,
            dataset,
        } => {
            let compared = curation::compare_decision_models(
                project,
                &policy,
                Some(&current),
                &candidate,
                &dataset,
            )
            .map_err(refused)?;
            let release = compared.release;
            emit(format, &Compared(compared));
            return Ok(if release { Exit::Ok } else { Exit::Failed });
        }
        CurationCommand::TrainDecisionModel {
            policy,
            trainer,
            validation_share,
            split_seed,
            plan,
        } => {
            return crate::decision_model_session::train(
                splinter,
                config,
                format,
                controller,
                crate::decision_model_session::Training {
                    policy,
                    trainer,
                    validation_share,
                    split_seed,
                    plan,
                },
            );
        }
        CurationCommand::ReleaseDecisionModel {
            policy,
            model,
            selection: selected,
            current,
            concurrency,
            author: by,
        } => {
            let request = curation::DecisionReleaseRequest {
                policy,
                model,
                labelled: selection(&selected)?,
                current,
                concurrency,
                author: author(by),
            };
            return crate::decision_model_session::release(config, format, &request);
        }
        CurationCommand::DecisionModels { policy } => {
            return crate::decision_model_session::list(config, format, &policy);
        }
    }
    Ok(Exit::Ok)
}

fn value(v: Option<f64>) -> String {
    v.map_or_else(|| "unmeasured".to_owned(), |v| format!("{v}"))
}

#[derive(Serialize)]
#[serde(transparent)]
struct Grades(Vec<Grade>);

impl Report for Grades {
    fn human(&self) -> String {
        let mut out = String::new();
        if self.0.is_empty() {
            out.push_str("no grades\n");
        }
        for g in &self.0 {
            let by = match &g.grader {
                curation::Grader::Code => "code".to_owned(),
                curation::Grader::Model { role, model } => format!("{role} ({model})"),
                curation::Grader::Person { author } => format!("person {author}"),
            };
            let _ = writeln!(
                out,
                "{} {} under {} v{} by {by}",
                g.trial.stage, g.trial.slot, g.policy.name, g.policy.version
            );
            for (name, score) in &g.scores {
                let _ = writeln!(
                    out,
                    "  {name:<24} {:<12} {}",
                    value(score.value),
                    score.evidence
                );
            }
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Disagreements(Vec<Disagreement>);

impl Report for Disagreements {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no disagreement\n".into();
        }
        self.0
            .iter()
            .map(|d| {
                format!(
                    "{} {} {}: {} gave {}, the grade {}\n",
                    d.trial.stage, d.trial.slot, d.criterion, d.author, d.person, d.graded
                )
            })
            .collect()
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Examples(Vec<CurationExample>);

impl Report for Examples {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no curation examples\n".into();
        }
        self.0
            .iter()
            .map(|e| {
                format!(
                    "{} {} {} {:?}, {} messages decided, by {}: {}\n",
                    e.id,
                    e.trial.slot,
                    match e.decision.admission.decision {
                        curation::Admit::Approve => "approved",
                        curation::Admit::Reject => "rejected",
                    },
                    e.decision.admission.objectives,
                    e.decision.messages.len(),
                    e.author,
                    e.decision.reason
                )
            })
            .collect()
    }
}

#[derive(Serialize)]
struct Checked {
    file: String,
    problems: Vec<String>,
}

impl Report for Checked {
    fn human(&self) -> String {
        if self.problems.is_empty() {
            return format!("{}: valid\n", self.file);
        }
        self.problems
            .iter()
            .map(|p| format!("{}: {p}\n", self.file))
            .collect()
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Batch(BatchReport);

impl Report for Batch {
    fn human(&self) -> String {
        let plan = &self.0.plan;
        if plan.pending.is_empty() {
            return format!(
                "nothing to ask: all {} trajectories were decided under this policy, its examples and this input\n",
                plan.decided.len()
            );
        }
        format!(
            "asked about {} trajectories ({} decided before), stored {} records; run {}\n",
            plan.pending.len(),
            plan.decided.len(),
            self.0.stored,
            plan.run.display()
        )
    }
}

fn share(name: &str, s: Option<splinter_sdk::measure::pilot::Share>) -> String {
    match s {
        Some(s) => format!(
            "  {name:<22} {}/{} = {:.3} [{:.3}, {:.3}]\n",
            s.successes, s.total, s.value, s.low, s.high
        ),
        None => format!("  {name:<22} unmeasured\n"),
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Calibrated(CalibrationRecord);

impl Report for Calibrated {
    fn human(&self) -> String {
        let c = &self.0;
        let m = &c.measured;
        let mut out = format!(
            "{} v{} with {}: {} labelled, {} without a decision\n",
            c.policy.name, c.policy.version, c.binding, m.labelled, m.abstained
        );
        out.push_str(&share("false acceptance", m.false_acceptance));
        out.push_str(&share("false rejection", m.false_rejection));
        out.push_str(&share("admission agreement", m.admission_agreement));
        out.push_str(&share("disposition agreement", m.disposition_agreement));
        if c.meets() {
            out.push_str("meets every criterion: proposals stand without a person\n");
        } else {
            out.push_str("falls short, so every proposal goes to a person:\n");
            for s in &c.shortfalls {
                let _ = writeln!(out, "  {s}");
            }
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct QueueReport(Queue);

impl Report for QueueReport {
    fn human(&self) -> String {
        let q = &self.0;
        let mut out = format!("queue of {}:", q.policy);
        for (group, n) in &q.counts {
            let _ = write!(
                out,
                " {} {n}",
                serde_json::to_value(group)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default()
            );
        }
        out.push('\n');
        for e in &q.entries {
            let name = serde_json::to_value(e.group)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            let proposed = e
                .proposal
                .as_ref()
                .map_or_else(String::new, |p| format!("  proposal {}", p.id));
            let _ = writeln!(out, "  {name:<12} {} {}{proposed}", e.trial.slot, e.task);
            for why in &e.routing {
                let _ = writeln!(out, "      {why}");
            }
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Decided(Vec<CurationDecision>);

impl Report for Decided {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return "no proposal accepted\n".into();
        }
        self.0
            .iter()
            .map(|d| {
                format!(
                    "{:?} {} ({}): {}\n",
                    d.verdict,
                    d.proposal,
                    match d.decision.admission.decision {
                        curation::Admit::Approve => "approved",
                        curation::Admit::Reject => "rejected",
                    },
                    d.decision.reason
                )
            })
            .collect()
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Dataset(DecisionDataset);

impl Report for Dataset {
    fn human(&self) -> String {
        let d = &self.0;
        format!(
            "{}: {} training and {} validation records of policy {} (seed {}), {} held out by a calibration\n",
            d.dir.display(),
            d.train,
            d.validation,
            d.policy.name,
            d.seed,
            d.held_out.len()
        )
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Compared(ModelComparison);

impl Report for Compared {
    fn human(&self) -> String {
        let c = &self.0;
        let mut out = String::new();
        if let Some(current) = &c.current {
            let _ = writeln!(out, "current {}:", current.binding);
            out.push_str(&share(
                "false acceptance",
                current.measured.false_acceptance,
            ));
            out.push_str(&share("false rejection", current.measured.false_rejection));
        }
        let _ = writeln!(out, "candidate {}:", c.candidate.binding);
        out.push_str(&share(
            "false acceptance",
            c.candidate.measured.false_acceptance,
        ));
        out.push_str(&share(
            "false rejection",
            c.candidate.measured.false_rejection,
        ));
        if c.release {
            out.push_str("the candidate meets every criterion: it may be released\n");
        } else {
            out.push_str("the candidate is not released:\n");
            for r in &c.reasons {
                let _ = writeln!(out, "  {r}");
            }
        }
        out
    }
}
