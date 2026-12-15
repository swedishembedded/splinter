// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! `splinter trajectories`: argument handling and output only; the work is
//! `splinter_sdk::trajectories`'.

use std::fmt::Write as _;

use serde::Serialize;
use splinter_sdk::trajectories::{
    self, AnnotateRequest, Annotation, CommitRequest, Committed, DerivedTrajectory, Edit, Marking,
    MessageId, Preview, PreviewDataset, ReplayRequest, Replayed, Subject, TrajectoryAnnotations,
    TrialName, Validation,
};
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::Error;

use crate::cli::trajectories::{
    DatasetArgs, DispositionArg, MessagesArgs, SubjectArgs, TrajectoriesCommand, TrialArgs,
};
use crate::exit::Exit;
use crate::output::{emit, Report};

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

/// The messages `args` name of the trial `trial`.
fn messages(trial: &TrialName, args: &MessagesArgs) -> Result<Vec<MessageId>, Error> {
    let mut out: Vec<MessageId> = args
        .messages
        .iter()
        .map(|m| m.parse().map_err(refused))
        .collect::<Result<_, _>>()?;
    if !args.steps.is_empty() {
        out.extend(trajectories::message_ids(trial, &args.steps).map_err(refused)?);
    }
    Ok(out)
}

fn digest(text: &str) -> Result<Digest, Error> {
    Digest::parse(text).map_err(refused)
}

fn subject(args: &SubjectArgs) -> Result<Subject, Error> {
    Ok(match (&args.derived, args.draft) {
        (Some(id), _) => Subject::Derived(digest(id)?),
        (None, true) => Subject::Draft,
        (None, false) => Subject::Original,
    })
}

fn dataset(args: &DatasetArgs) -> PreviewDataset {
    match &args.dataset {
        Some(stage) => PreviewDataset::Stage(stage.clone()),
        None => PreviewDataset::Target {
            target: args.target.clone().unwrap_or_default(),
            projection: args.projection.clone(),
            productive: args.productive,
            thinking: args.thinking,
            max_block: args.max_block,
        },
    }
}

fn marking(disposition: DispositionArg) -> Marking {
    match disposition {
        DispositionArg::Supervise => Marking::Supervise,
        DispositionArg::ContextOnly => Marking::ContextOnly,
        DispositionArg::Omit => Marking::Omit,
        DispositionArg::Restore => Marking::Restore,
    }
}

/// Runs one `trajectories` verb in the working directory's project; a
/// counterfactual verb as `session` runs it.
pub fn trajectories(
    session: crate::counterfactual_session::Session<'_>,
    command: TrajectoriesCommand,
) -> Result<Exit, Error> {
    let (config, format) = (session.config, session.format);
    let project = config.working_dir.as_path();
    let author = |given: Option<String>| given.unwrap_or_else(|| config.jobs.owner.clone());
    match command {
        TrajectoriesCommand::Counterfactual(command) => return session.run(command),
        TrajectoriesCommand::List {
            filter,
            offset,
            limit,
        } => {
            let loaded = splinter_sdk::project::Project::load(project).map_err(refused)?;
            let filter: trajectories::TrajectoryFilter = filter.parse().map_err(refused)?;
            let page = trajectories::Page::new(offset, limit).map_err(refused)?;
            let listed = trajectories::list(config, &loaded, &filter, page)?;
            emit(format, &Listed(listed));
        }
        TrajectoriesCommand::Annotate {
            trial: args,
            messages: named,
            disposition,
            reason,
            author: by,
        } => {
            let trial = trial(&args);
            let request = AnnotateRequest {
                messages: messages(&trial, &named)?,
                trial,
                disposition: marking(disposition),
                reason,
                author: author(by),
            };
            let annotations = trajectories::annotate(project, &request).map_err(refused)?;
            emit(format, &Annotations(annotations));
        }
        TrajectoriesCommand::Note {
            trial: args,
            messages: named,
            text,
            author: by,
        } => {
            let trial = trial(&args);
            let named = messages(&trial, &named)?;
            let annotations =
                trajectories::note(project, &trial, &named, &text, &author(by)).map_err(refused)?;
            emit(format, &Annotations(annotations));
        }
        TrajectoriesCommand::Annotations { trial: args } => {
            let annotations = trajectories::annotations(project, &trial(&args)).map_err(refused)?;
            emit(format, &Annotations(annotations));
        }
        TrajectoriesCommand::Commit {
            trial: args,
            edits,
            author: by,
        } => {
            let edits: Vec<Edit> = match edits {
                None => Vec::new(),
                Some(file) => {
                    let text = std::fs::read_to_string(&file)
                        .map_err(|e| refused(format!("{}: {e}", file.display())))?;
                    parse_edits(&text).map_err(|e| refused(format!("{}: {e}", file.display())))?
                }
            };
            let request = CommitRequest {
                trial: trial(&args),
                edits,
                author: author(by),
            };
            let committed = trajectories::commit(project, &request).map_err(refused)?;
            emit(format, &CommittedReport(committed));
        }
        TrajectoriesCommand::Show { id } => {
            let derived = trajectories::derived(project, &digest(&id)?)?;
            emit(format, &Shown(derived));
        }
        TrajectoriesCommand::Preview {
            trial: args,
            subject: which,
            dataset: settings,
        } => {
            let preview = trajectories::preview(
                config,
                &trial(&args),
                subject(&which)?,
                &dataset(&settings),
            )?;
            emit(format, &Previewed(preview));
        }
        TrajectoriesCommand::Validate {
            trial: args,
            subject: which,
            dataset: settings,
        } => {
            let preview = trajectories::preview(
                config,
                &trial(&args),
                subject(&which)?,
                &dataset(&settings),
            )?;
            let invalid = !preview.validation.structural.is_empty();
            emit(format, &Validated(preview.validation));
            if invalid {
                return Ok(Exit::Failed);
            }
        }
        TrajectoriesCommand::Replay {
            id,
            out,
            model,
            teacher,
            seed,
            author: by,
            project: elsewhere,
        } => {
            let request = ReplayRequest {
                derived: digest(&id)?,
                out,
                model,
                seed: splinter_sdk::seed::resolve("seed", seed),
                author: author(by),
                teacher,
            };
            let replayed = match elsewhere {
                Some(dir) => {
                    let mut config = config.clone();
                    config.working_dir = dir;
                    trajectories::replay(&config, &request)?
                }
                None => trajectories::replay(config, &request)?,
            };
            let passed = replayed.passed;
            emit(format, &ReplayReport(replayed));
            if !passed {
                return Ok(Exit::Failed);
            }
        }
    }
    Ok(Exit::Ok)
}

/// A value's name as its serde form writes it (`context-only`).
fn named(value: impl Serialize) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn steps(messages: &[MessageId]) -> String {
    let steps: Vec<String> = messages.iter().map(|m| m.step.to_string()).collect();
    format!("step {}", steps.join(", "))
}

#[derive(Serialize)]
#[serde(transparent)]
struct Listed(trajectories::Paged<trajectories::TrajectoryRow>);

impl Report for Listed {
    fn human(&self) -> String {
        let page = &self.0;
        let mut out = String::new();
        for row in &page.items {
            let _ = writeln!(
                out,
                "{} {} {} {} {} review={} datasets={} refinement={}{}",
                row.run.display(),
                row.stage,
                row.slot(),
                row.verification,
                row.trial.model.as_deref().unwrap_or("-"),
                row.review.as_deref().unwrap_or("unreviewed"),
                if row.datasets.is_empty() {
                    "none".to_owned()
                } else {
                    row.datasets.join(",")
                },
                row.refinement.name(),
                row.interventions
                    .filter(|n| *n > 0)
                    .map(|n| format!(" interventions={n}"))
                    .unwrap_or_default()
            );
        }
        let _ = writeln!(
            out,
            "{} to {} of {}{}",
            page.offset,
            page.offset + page.items.len() as u64,
            page.total,
            page.next
                .map(|n| format!("; --offset {n} for more"))
                .unwrap_or_default()
        );
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Annotations(TrajectoryAnnotations);

impl Report for Annotations {
    fn human(&self) -> String {
        let a = &self.0;
        let mut out = format!("{} {} (trace {})\n", a.trial.stage, a.trial.slot, a.trace);
        if a.effective.is_empty() {
            out.push_str("no disposition: every message as the projection decides\n");
        }
        for (id, disposition) in &a.effective {
            let _ = writeln!(out, "  step {:>4}  {}", id.step, disposition.as_str());
        }
        for event in &a.history {
            let what = match &event.annotation {
                Annotation::Disposition {
                    messages,
                    disposition,
                    reason,
                } => format!("{} {}: {reason}", named(disposition), steps(messages)),
                Annotation::Note { messages, text } => format!("note {}: {text}", steps(messages)),
                Annotation::Commit { derived, .. } => format!("commit {derived}"),
                Annotation::Replay {
                    derived, passed, ..
                } => format!(
                    "replay of {derived}: {}",
                    if *passed { "passed" } else { "not passed" }
                ),
                Annotation::Counterfactual {
                    derived,
                    transformation,
                    ..
                } => format!("counterfactual {derived} ({transformation})"),
            };
            let _ = writeln!(out, "  {} {}  {what}", event.at, event.author);
        }
        if let Some((derived, _)) = &a.committed {
            let _ = writeln!(out, "committed as {derived}");
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct CommittedReport(Committed);

impl Report for CommittedReport {
    fn human(&self) -> String {
        format!(
            "committed {} as {} ({})\n",
            self.0.derived.source.slot,
            self.0.id,
            self.0.path.display()
        )
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Shown(DerivedTrajectory);

impl Report for Shown {
    fn human(&self) -> String {
        let d = &self.0;
        let mut out = format!(
            "derived from {} {} {} (trace {})\n",
            d.source.run, d.source.stage, d.source.slot, d.source.trace
        );
        for (step, disposition) in &d.refinement.dispositions {
            let _ = writeln!(out, "  step {step:>4}  {}", disposition.as_str());
        }
        for edit in &d.refinement.edits {
            let how = match edit {
                Edit::Replace { .. } => "replaces",
                Edit::Insert { .. } => "adds after",
            };
            let _ = writeln!(
                out,
                "  {how} step {}: a {} message",
                edit.step(),
                edit.message().role
            );
        }
        let _ = writeln!(out, "{} steps", d.trajectory.steps.len());
        out
    }
}

fn validation_text(v: &Validation) -> String {
    let mut out = format!("evidence: {}\n", v.evidence);
    if let Some(replayed) = v.replayed {
        let said = if replayed {
            "verified"
        } else {
            "none verified"
        };
        let _ = writeln!(out, "replay: {said}");
    }
    for problem in &v.structural {
        let at = problem
            .message
            .map(|m| format!("message {m}: "))
            .unwrap_or_default();
        let _ = writeln!(out, "  invalid: {at}{}", problem.problem);
    }
    for finding in &v.causal.findings {
        let later = finding
            .later
            .map(|l| format!(" -> step {l}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "  needs replay: step {}{later}: {} ({})",
            finding.step,
            named(finding.kind),
            finding.detail
        );
    }
    out
}

#[derive(Serialize)]
#[serde(transparent)]
struct Previewed(Preview);

impl Report for Previewed {
    fn human(&self) -> String {
        let p = &self.0;
        let mut out = format!(
            "{} {} for {}\n",
            p.trial.stage, p.trial.slot, p.settings.target
        );
        for m in &p.messages {
            let source = match &m.message_id {
                Some(id) => format!("step {}", id.step),
                None => named(m.origin),
            };
            let decided = m
                .disposition
                .map(|d| format!(" ({})", d.as_str()))
                .unwrap_or_default();
            let loss = if m.supervised {
                "supervised"
            } else {
                "context"
            };
            let _ = writeln!(
                out,
                "  {:>3} {:<9} {:<12} {loss}{decided}",
                m.index, m.role, source
            );
        }
        let _ = writeln!(
            out,
            "messages: {} before, {} omitted, {} supervised, {} context",
            p.original_messages, p.omitted_messages, p.supervised_messages, p.context_messages
        );
        let part = |n: Option<u64>| n.map_or_else(|| "not counted".to_owned(), |n| n.to_string());
        match (&p.tokens, &p.tokens_unavailable) {
            (Some(t), _) => {
                let _ = writeln!(
                    out,
                    "tokens: {} before, {} projected, {} supervised, {} context",
                    t.original,
                    t.projected,
                    part(t.supervised),
                    part(t.context)
                );
            }
            (None, Some(why)) => {
                let _ = writeln!(out, "tokens: not counted ({why})");
            }
            (None, None) => {}
        }
        if let Some(why) = &p.template_unavailable {
            let _ = writeln!(out, "per-token mask: not rendered ({why})");
        }
        for (index, example) in p.rendered.iter().flat_map(|r| &r.examples).enumerate() {
            let mask = example.loss_mask();
            let _ = writeln!(
                out,
                "rendered example {}: {} tokens, {} supervised (s supervised, c context):",
                index + 1,
                mask.len(),
                mask.iter().filter(|t| **t).count()
            );
            for run in &example.segments {
                let mark = if run.trained { "s" } else { "c" };
                let _ = writeln!(out, "  {mark} {:>5}  {:?}", run.tokens, run.text);
            }
        }
        out.push_str(&validation_text(&p.validation));
        for (reason, detail) in &p.exclusions {
            let _ = writeln!(out, "the dataset would exclude it: {reason} ({detail})");
        }
        let _ = writeln!(out, "record:\n{}", p.line);
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Validated(Validation);

impl Report for Validated {
    fn human(&self) -> String {
        validation_text(&self.0)
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct ReplayReport(Replayed);

impl Report for ReplayReport {
    fn human(&self) -> String {
        let r = &self.0;
        format!(
            "replayed {} in {} (stage {}): {} ({})\n",
            r.derived,
            r.run.display(),
            r.stage,
            if r.passed { "passed" } else { "not passed" },
            r.detail
        )
    }
}

/// An edits file: a YAML or JSON list of `{replace: {step, message}}` and
/// `{insert: {after, message}}` maps; YAML's tagged form (`!replace`) is read
/// too. A file that is neither is refused with what the map form found.
fn parse_edits(text: &str) -> Result<Vec<Edit>, String> {
    serde_yaml::from_str::<Vec<Edit>>(text).or_else(|_| {
        let value: serde_json::Value = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
        serde_json::from_value(value).map_err(|e| e.to_string())
    })
}
