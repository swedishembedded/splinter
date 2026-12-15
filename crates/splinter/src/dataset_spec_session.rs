// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! `splinter dataset spec` and `splinter dataset snapshot`: argument
//! handling and output only; the work is `splinter_sdk::dataset_specs`'.

use std::fmt::Write as _;

use serde::Serialize;
use splinter_sdk::authoring::{Launch, Started};
use splinter_sdk::dataset_specs::{
    self, Built, CheckResult, CurationSource, DatasetPreview, DatasetSpec, PlannedSnapshotTraining,
    Snapshot, SnapshotExport, SnapshotTrainingRequest,
};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{SnapshotCommand, SnapshotTrainArgs, SpecCommand};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// Runs one `dataset spec` verb in the working directory's project;
/// `false` when the specification or a check has a problem.
pub fn spec(config: &Config, format: Format, command: SpecCommand) -> Result<bool, Error> {
    match command {
        SpecCommand::Check { spec } => {
            let spec = dataset_specs::load(config, &spec)?;
            let checked = Checked {
                problems: spec.problems(),
                spec,
            };
            emit(format, &checked);
            Ok(checked.problems.is_empty())
        }
        SpecCommand::Preview { spec, samples } => {
            let spec = dataset_specs::load(config, &spec)?;
            let preview = dataset_specs::preview(config, &spec, samples)?;
            emit(format, &preview);
            Ok(preview.problems().is_empty())
        }
        SpecCommand::Build { spec } => {
            let spec = dataset_specs::load(config, &spec)?;
            emit(format, &dataset_specs::build(config, &spec)?);
            Ok(true)
        }
    }
}

/// Runs one `dataset snapshot` verb in the working directory's project.
pub fn snapshot(config: &Config, format: Format, command: SnapshotCommand) -> Result<bool, Error> {
    match command {
        SnapshotCommand::List => emit(format, &Snapshots(dataset_specs::snapshots(config)?)),
        SnapshotCommand::Show { id } => emit(format, &dataset_specs::snapshot(config, &id)?),
        SnapshotCommand::Export { id, out } => {
            emit(format, &dataset_specs::export(config, &id, &out)?);
        }
        SnapshotCommand::Train(_) => {
            unreachable!("training on a snapshot is routed with the project's tasks")
        }
    }
    Ok(true)
}

/// `dataset snapshot train`: the run planned and checked by brain, then,
/// without `--plan`, started as a detached job of `controller`.
pub fn train(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&ControllerCommand>,
    args: SnapshotTrainArgs,
) -> Result<Exit, Error> {
    let seed = splinter_sdk::seed::resolve("seed", args.trainer.seed);
    let request = SnapshotTrainingRequest {
        snapshot: args.id,
        form: args.trainer.form(String::new(), seed),
        out: args.out,
    };
    let planned = dataset_specs::plan_snapshot_training(config, &request)?;
    let started = if args.plan {
        None
    } else {
        let controller = controller.ok_or_else(|| {
            Error::Refused(
                "this executable cannot name itself, so no controller can be started as a job"
                    .into(),
            )
        })?;
        let jobs = splinter.jobs();
        Some(dataset_specs::start_snapshot_training(
            config,
            &planned,
            Launch::Detached {
                jobs: &jobs,
                controller,
            },
        )?)
    };
    emit(
        format,
        &SnapshotTrained {
            planned,
            seed,
            started,
        },
    );
    Ok(Exit::Ok)
}

/// A snapshot's training, planned and maybe started.
#[derive(Serialize)]
struct SnapshotTrained {
    #[serde(flatten)]
    planned: PlannedSnapshotTraining,
    seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<Started>,
}

impl Report for SnapshotTrained {
    fn human(&self) -> String {
        let plan = &self.planned.plan;
        let mut out = format!(
            "train on snapshot {} ({}) in {} (seed {})\n",
            plan.snapshot,
            plan.name,
            plan.run.display(),
            self.seed
        );
        for line in &self.planned.brain {
            let _ = writeln!(out, "  brain: {line}");
        }
        for line in splinter_sdk::training_form::validation_lines(&self.planned.validation) {
            let _ = writeln!(out, "  {line}");
        }
        match &self.started {
            Some(Started::Detached(detached)) => {
                let _ = writeln!(out, "launched as job {}", detached.job.spec.as_str());
                out.push_str("  `splinter project status` follows it\n");
            }
            Some(_) => {
                let _ = writeln!(out, "the run was carried out in this process");
            }
            None => {
                out.push_str("the recipe it runs:\n");
                for line in plan.recipe.lines() {
                    let _ = writeln!(out, "  {line}");
                }
            }
        }
        out
    }
}

/// A specification and its problems.
#[derive(Serialize)]
struct Checked {
    spec: DatasetSpec,
    problems: Vec<String>,
}

impl Report for Checked {
    fn human(&self) -> String {
        let mut out = String::new();
        if self.problems.is_empty() {
            let _ = writeln!(
                out,
                "{}: {} dataset for {} from {} source run(s); no problem",
                self.spec.name,
                self.spec.objective,
                self.spec.target,
                self.spec.sources.len()
            );
        }
        for problem in &self.problems {
            let _ = writeln!(out, "problem: {problem}");
        }
        out
    }
}

fn checks(out: &mut String, checks: &[CheckResult]) {
    for check in checks {
        let _ = writeln!(
            out,
            "  {:<20} {}{}",
            check.check,
            if check.passed { "passed" } else { "FAILED" },
            check
                .note
                .as_deref()
                .map(|n| format!("  ({n})"))
                .unwrap_or_default()
        );
        for problem in &check.problems {
            let _ = writeln!(out, "    {problem}");
        }
    }
}

impl Report for DatasetPreview {
    fn human(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{} ({} by {} for {}), identity {}",
            self.name, self.objective, self.projection, self.target, self.identity
        );
        if let Some(id) = &self.built {
            let _ = writeln!(out, "already built as snapshot {id}");
        }
        for source in &self.sources {
            let _ = writeln!(out, "source {} ({})", source.pass, source.product);
        }
        if let Some(c) = &self.curation {
            curation(&mut out, c);
        }
        let steps: Vec<String> = self
            .waterfall
            .iter()
            .map(|w| format!("{} {}", w.step, w.remaining))
            .collect();
        let _ = writeln!(out, "trials: {}", steps.join(" -> "));
        let _ = writeln!(
            out,
            "records: {} train, {} validation (held out: {})",
            self.train_records,
            self.validation_records,
            if self.held_out.is_empty() {
                "none".to_owned()
            } else {
                self.held_out.join(", ")
            }
        );
        match &self.tokens {
            Some(t) => {
                let part =
                    |v: Option<u64>| v.map_or_else(|| "not counted".to_owned(), |v| v.to_string());
                let _ = writeln!(
                    out,
                    "tokens: {} in {} records, {} context, {} supervised",
                    t.total,
                    t.records,
                    part(t.context),
                    part(t.supervised)
                );
            }
            None => {
                let _ = writeln!(out, "tokens: not counted");
            }
        }
        for (family, n) in &self.families {
            let _ = writeln!(out, "family {family}: {n}");
        }
        for (task, n) in &self.tasks {
            let _ = writeln!(out, "task {task}: {n}");
        }
        for e in &self.excluded {
            let _ = writeln!(
                out,
                "excluded {} {} {}: {}",
                e.pass, e.slot, e.reason, e.detail
            );
        }
        let _ = writeln!(out, "checks:");
        checks(&mut out, &self.checks);
        out
    }
}

fn curation(out: &mut String, c: &CurationSource) {
    let _ = writeln!(
        out,
        "curation {} v{} ({}): {} accepted trajectories",
        c.policy.name,
        c.policy.version,
        c.policy.digest,
        c.accepted.len()
    );
}

fn describe(out: &mut String, snapshot: &Snapshot) {
    let r = &snapshot.record;
    let _ = writeln!(
        out,
        "{} {} ({} by {} for {}), {} train and {} validation records, seed {}, committed {}",
        snapshot.id,
        r.name,
        r.objective,
        r.projection,
        r.target,
        r.train_records,
        r.validation_records,
        r.seed,
        snapshot.created_at
    );
}

impl Report for Built {
    fn human(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{}",
            if self.reused {
                "already built: "
            } else {
                "built: "
            }
        );
        describe(&mut out, &self.snapshot);
        let _ = writeln!(out, "  {}", self.snapshot.dir.display());
        out
    }
}

impl Report for Snapshot {
    fn human(&self) -> String {
        let mut out = String::new();
        describe(&mut out, self);
        let r = &self.record;
        let _ = writeln!(out, "identity {}", self.identity);
        let _ = writeln!(out, "directory {}", self.dir.display());
        for source in &r.sources {
            let _ = writeln!(out, "source {} ({})", source.pass, source.product);
        }
        if let Some(digest) = &r.annotations {
            let _ = writeln!(out, "annotations {digest}");
        }
        if let Some(digest) = &r.reviews {
            let _ = writeln!(out, "reviews {digest}");
        }
        if let Some(c) = &r.curation {
            curation(&mut out, c);
        }
        if !r.held_out.is_empty() {
            let _ = writeln!(out, "held out {}", r.held_out.join(", "));
        }
        let _ = writeln!(out, "checks:");
        checks(&mut out, &r.checks);
        out
    }
}

/// Every snapshot of a project.
#[derive(Serialize)]
#[serde(transparent)]
struct Snapshots(Vec<Snapshot>);

impl Report for Snapshots {
    fn human(&self) -> String {
        let mut out = String::new();
        if self.0.is_empty() {
            let _ = writeln!(out, "no dataset snapshot yet");
        }
        for snapshot in &self.0 {
            describe(&mut out, snapshot);
        }
        out
    }
}

impl Report for SnapshotExport {
    fn human(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "exported {} into {}: {} records read by brain for {}{}",
            self.snapshot,
            self.out.display(),
            self.records,
            self.target,
            self.tokens
                .map(|t| format!(", {} tokens", t.total))
                .unwrap_or_default()
        );
        if !self.portable {
            let _ = writeln!(
                out,
                "no portable format: its records are pairs or judged completions"
            );
        }
        out
    }
}
