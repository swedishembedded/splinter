// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that lead from a
// finding to the records it rests on, for its clients. If your team needs
// expertise in auditable machine-learning tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The project-wide views' tables and details: the overview's runs and
//! findings, a run's evaluations, its candidates and releases, and the
//! state root's jobs. Each detail is lines of text with a tone; nothing is
//! drawn that the read model does not hold.

use super::cells::{self, Cell, Tone, UNKNOWN, UNMEASURED};
use super::tables::Spec;
use super::{col, flex, Column};
use crate::filter::{Field, FieldKind, Unit};
use crate::ids::{Pane, RowId};
use crate::model::{
    EvaluationRow, Finding, JobRow, ModelKind, ModelRow, RunStatus, Severity, Share, StageProgress,
    Verdict,
};

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

const fn number(name: &'static str, unit: Unit) -> Field {
    Field {
        name,
        kind: FieldKind::Number(unit),
    }
}

/// A verdict's cell.
#[must_use]
pub fn verdict(v: Option<Verdict>) -> Cell {
    match v {
        None => Cell::new(UNKNOWN, Tone::Missing),
        Some(v) => Cell::new(
            v.as_str(),
            match v {
                Verdict::Complete => Tone::Good,
                Verdict::Running => Tone::Accent,
                Verdict::Resumable | Verdict::Changed => Tone::Warn,
                Verdict::Cancelled => Tone::Dim,
                Verdict::Attention => Tone::Bad,
            },
        ),
    }
}

/// How far the running stages of a run got, in a line.
#[must_use]
pub fn running(run: &RunStatus) -> String {
    run.running
        .iter()
        .map(|stage| match &stage.progress {
            StageProgress::Steps { at, of: Some(of) } => format!("{} step {at}/{of}", stage.key),
            StageProgress::Steps { at, of: None } => format!("{} step {at}", stage.key),
            StageProgress::Slots(slots) => {
                let parts: Vec<String> = slots.iter().map(|(s, n)| format!("{n} {s}")).collect();
                format!("{} {}", stage.key, parts.join(" "))
            }
            StageProgress::Unknown => format!("{} running", stage.key),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn status_cell(run: &RunStatus, column: &str) -> Cell {
    match column {
        "run" => Cell::new(run.id.0.clone(), Tone::Plain),
        "verdict" => verdict(run.verdict),
        "stages" => Cell::new(format!("{}/{}", run.committed, run.total), Tone::Plain),
        "running" => Cell::new(running(run), Tone::Accent),
        "why" => run.reason.clone().map_or_else(
            || Cell::new(UNKNOWN, Tone::Missing),
            |r| Cell::new(r, Tone::Dim),
        ),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The overview's runs.
pub const STATUS: Spec<RunStatus> = Spec {
    pane: Pane::Verdicts,
    columns: &[
        col("run", "run", 16, 0),
        col("verdict", "verdict", 10, 0),
        col("stages", "stages", 7, 1),
        col("running", "running", 22, 2),
        flex("why", "why", 10),
    ],
    fields: &[text("run"), text("verdict"), text("running"), text("why")],
    id: |r| RowId::Run(r.id.clone()),
    cell: status_cell,
    number: |r, c| match c {
        "stages" => Some(r.committed as f64),
        _ => None,
    },
};

/// A severity's cell.
#[must_use]
pub fn severity(s: Severity) -> Cell {
    Cell::new(
        s.as_str(),
        match s {
            Severity::Problem => Tone::Bad,
            Severity::Warning => Tone::Warn,
            Severity::Note => Tone::Dim,
        },
    )
}

/// A finding's identity: its run, its rule and the stage of its evidence.
#[must_use]
pub fn finding_id(f: &Finding) -> RowId {
    RowId::Finding(f.run.clone(), f.rule.clone(), f.evidence.stage().to_owned())
}

fn finding_cell(f: &Finding, column: &str) -> Cell {
    match column {
        "severity" => severity(f.severity),
        "run" => Cell::new(f.run.0.clone(), Tone::Dim),
        "finding" => Cell::new(f.text.clone(), Tone::Plain),
        "evidence" => Cell::new(
            format!("{} {}", f.evidence.kind(), f.evidence.stage()),
            Tone::Accent,
        ),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The overview's findings.
pub const FINDINGS: Spec<Finding> = Spec {
    pane: Pane::Findings,
    columns: &[
        col("severity", "severity", 8, 0),
        col("run", "run", 14, 2),
        flex("finding", "finding", 20),
        col("evidence", "evidence", 22, 1),
    ],
    fields: &[
        text("severity"),
        text("run"),
        text("finding"),
        text("evidence"),
    ],
    id: finding_id,
    cell: finding_cell,
    number: |f, c| match c {
        "severity" => Some(f.severity as u8 as f64),
        _ => None,
    },
};

fn share(s: Option<&Share>) -> String {
    s.map_or_else(
        || UNMEASURED.to_owned(),
        |s| {
            format!(
                "{:.2} [{:.2}, {:.2}] ({}/{})",
                s.value, s.low, s.high, s.successes, s.total
            )
        },
    )
}

fn optional(v: Option<f64>, show: impl Fn(f64) -> String) -> Cell {
    v.map_or_else(
        || Cell::new(UNMEASURED, Tone::Missing),
        |v| Cell::new(show(v), Tone::Plain),
    )
}

fn evaluation_cell(e: &EvaluationRow, column: &str) -> Cell {
    match column {
        "evaluation" => Cell::new(e.stage.clone(), Tone::Plain),
        "candidate" => Cell::new(e.candidate.clone(), Tone::Accent),
        "purpose" => e.purpose.clone().map_or_else(
            || Cell::new("measurement", Tone::Dim),
            |p| Cell::new(p, Tone::Dim),
        ),
        "decision" => e.decision.clone().map_or_else(
            || Cell::new(UNMEASURED, Tone::Missing),
            |d| {
                let tone = match d.as_str() {
                    "improved" => Tone::Good,
                    "regressed" => Tone::Bad,
                    _ => Tone::Warn,
                };
                Cell::new(d, tone)
            },
        ),
        "difference" => optional(e.difference, |d| format!("{d:+.3}")),
        "interval" => match e.interval {
            Some((lo, hi)) => Cell::new(format!("[{lo:+.3}, {hi:+.3}]"), Tone::Plain),
            None => Cell::new(UNMEASURED, Tone::Missing),
        },
        "pairs" => match (e.wins, e.losses, e.pairs) {
            (Some(w), Some(l), Some(n)) => Cell::new(format!("+{w} -{l} /{n}"), Tone::Plain),
            _ => Cell::new(UNMEASURED, Tone::Missing),
        },
        "p" => optional(e.p, |p| format!("{p:.3}")),
        _ => Cell::new("", Tone::Plain),
    }
}

/// A run's evaluations.
pub const EVALUATIONS: Spec<EvaluationRow> = Spec {
    pane: Pane::Evaluations,
    columns: &[
        flex("evaluation", "evaluation", 12),
        col("candidate", "candidate", 12, 1),
        col("purpose", "purpose", 11, 3),
        col("decision", "decision", 12, 0),
        col("difference", "diff", 7, 0),
        col("interval", "interval", 17, 1),
        col("pairs", "pairs", 12, 2),
        col("p", "p", 6, 2),
    ],
    fields: &[
        text("evaluation"),
        text("candidate"),
        text("purpose"),
        text("decision"),
        number("difference", Unit::Plain),
        number("p", Unit::Plain),
    ],
    id: |e| RowId::Evaluation(e.stage.clone()),
    cell: evaluation_cell,
    number: |e, c| match c {
        "difference" => e.difference,
        "p" => e.p,
        "interval" => e.interval.map(|(lo, _)| lo),
        _ => None,
    },
};

/// An evaluation in detail: its task set, both arms with their intervals,
/// the paired outcome, and the candidate's pass rate per task.
#[must_use]
pub fn evaluation_detail(e: &EvaluationRow, seed: u64) -> Vec<Cell> {
    let mut out = vec![
        Cell::new(
            format!(
                "{} of {} (generation {}), on {} ({} tasks)",
                e.stage, e.candidate, e.generation, e.task_set, e.tasks
            ),
            Tone::Accent,
        ),
        Cell::new(
            format!(
                "baseline  {}  {}",
                e.baseline.model.as_deref().unwrap_or(UNKNOWN),
                share(e.baseline.pass_rate.as_ref())
            ),
            Tone::Plain,
        ),
        Cell::new(
            format!(
                "candidate {}  {}",
                e.candidate_arm.model.as_deref().unwrap_or(UNKNOWN),
                share(e.candidate_arm.pass_rate.as_ref())
            ),
            Tone::Plain,
        ),
    ];
    let interval = e.interval.map_or_else(
        || format!("interval {UNMEASURED}"),
        |(lo, hi)| {
            format!(
                "interval [{lo:+.3}, {hi:+.3}] over {} tasks (bootstrap seed {seed})",
                e.interval_tasks
            )
        },
    );
    out.push(Cell::new(interval, Tone::Plain));
    if let Some(share) = e.uncounted_share {
        out.push(Cell::new(
            format!("{:.0}% of slots not counted by one arm", share * 100.0),
            if share > 0.0 { Tone::Warn } else { Tone::Dim },
        ));
    }
    if e.arms.is_empty() {
        out.push(Cell::new(
            "its arms' trials are kept in its product, not in a view the trials table reads",
            Tone::Dim,
        ));
    } else {
        out.push(Cell::new(
            format!("Enter shows the trials of {}", e.arms.join(", ")),
            Tone::Dim,
        ));
    }
    if !e.task_rates.is_empty() {
        out.push(Cell::new("candidate pass rate by task:", Tone::Accent));
        for (task, rate) in &e.task_rates {
            out.push(Cell::new(format!("  {rate:.2}  {task}"), Tone::Plain));
        }
    }
    out
}

fn model_cell(m: &ModelRow, column: &str) -> Cell {
    match column {
        "kind" => match m.kind {
            ModelKind::Candidate => Cell::new("candidate", Tone::Accent),
            ModelKind::Release => Cell::new("release", Tone::Good),
            ModelKind::Stored => Cell::new("stored", Tone::Good),
        },
        "stage" => Cell::new(m.stage.clone(), Tone::Plain),
        "generation" => Cell::new(m.generation.to_string(), Tone::Dim),
        "summary" => Cell::new(m.summary.clone(), Tone::Plain),
        _ => Cell::new("", Tone::Plain),
    }
}

/// A run's candidates and releases.
pub const MODELS: Spec<ModelRow> = Spec {
    pane: Pane::Models,
    columns: &[
        col("generation", "gen", 3, 1),
        col("kind", "kind", 9, 0),
        col("stage", "stage", 16, 0),
        flex("summary", "summary", 16),
    ],
    fields: &[
        text("kind"),
        text("stage"),
        text("summary"),
        number("generation", Unit::Count),
    ],
    id: |m| RowId::Model(m.stage.clone()),
    cell: model_cell,
    number: |m, c| match c {
        "generation" => Some(m.generation as f64),
        _ => None,
    },
};

fn job_cell(j: &JobRow, column: &str) -> Cell {
    match column {
        "job" => Cell::new(j.id.chars().take(19).collect::<String>(), Tone::Dim),
        "state" => Cell::new(
            j.state.clone(),
            match j.state.as_str() {
                "succeeded" => Tone::Good,
                "failed" | "lost" => Tone::Bad,
                "running" | "starting" => Tone::Accent,
                _ => Tone::Warn,
            },
        ),
        "attempts" => Cell::new(j.attempts.to_string(), Tone::Plain),
        "launcher" => Cell::new(j.launcher.clone(), Tone::Dim),
        "updated" => j.updated.map_or_else(
            || Cell::new(UNMEASURED, Tone::Missing),
            |at| Cell::new(cells::utc(at), Tone::Dim),
        ),
        "command" => Cell::new(j.label.clone(), Tone::Plain),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The state root's jobs.
pub const JOBS: Spec<JobRow> = Spec {
    pane: Pane::Jobs,
    columns: &[
        col("job", "job", 19, 2),
        col("state", "state", 10, 0),
        col("attempts", "tries", 5, 1),
        col("launcher", "launcher", 10, 3),
        col("updated", "updated (UTC)", 19, 4),
        flex("command", "command", 16),
    ],
    fields: &[
        text("job"),
        text("state"),
        text("launcher"),
        text("command"),
        number("attempts", Unit::Count),
    ],
    id: |j| RowId::Job(j.id.clone()),
    cell: job_cell,
    number: |j, c| match c {
        "attempts" => Some(f64::from(j.attempts)),
        "updated" => j.updated.map(|u| u as f64),
        _ => None,
    },
};

/// A job in detail.
#[must_use]
pub fn job_detail(j: &JobRow) -> Vec<Cell> {
    let mut out = vec![
        Cell::new(format!("job {}", j.id), Tone::Accent),
        Cell::new(
            format!(
                "{} after {} attempts on {}",
                j.state, j.attempts, j.launcher
            ),
            Tone::Plain,
        ),
        Cell::new(j.label.clone(), Tone::Plain),
    ];
    out.extend(j.detail.iter().map(|d| Cell::new(d.clone(), Tone::Dim)));
    out
}

/// The columns of the project-wide panes, by pane.
#[must_use]
pub fn columns(pane: Pane) -> Option<&'static [Column]> {
    Some(match pane {
        Pane::Verdicts => STATUS.columns,
        Pane::Findings => FINDINGS.columns,
        Pane::Evaluations => EVALUATIONS.columns,
        Pane::Models => MODELS.columns,
        Pane::Jobs => JOBS.columns,
        Pane::Datasets => super::datasets::DATASETS.columns,
        Pane::Waterfall => super::datasets::WATERFALL.columns,
        Pane::Records => super::datasets::RECORDS.columns,
        Pane::Tasks => super::tasks::TASKS.columns,
        Pane::TaskAttempts => super::tasks::ATTEMPTS.columns,
        Pane::Proposals => super::tasks::PROPOSALS.columns,
        Pane::Next => super::next::NEXT.columns,
        Pane::Capabilities => super::capabilities::CAPABILITIES.columns,
        Pane::Evidence => super::capabilities::EVIDENCE.columns,
        Pane::Policies => super::curation::POLICIES.columns,
        Pane::Queue => super::curation::QUEUE.columns,
        Pane::Curated => super::curation::CURATED.columns,
        Pane::Attempts => super::attempts::ATTEMPTS.columns,
        Pane::Trajectories => super::trajectories::TRAJECTORIES.columns,
        Pane::Live => super::attempts::LIVE.columns,
        _ => return None,
    })
}

/// The fields of the project-wide panes, by pane.
#[must_use]
pub fn fields(pane: Pane) -> Option<&'static [Field]> {
    Some(match pane {
        Pane::Verdicts => STATUS.fields,
        Pane::Findings => FINDINGS.fields,
        Pane::Evaluations => EVALUATIONS.fields,
        Pane::Models => MODELS.fields,
        Pane::Jobs => JOBS.fields,
        Pane::Datasets => super::datasets::DATASETS.fields,
        Pane::Waterfall => super::datasets::WATERFALL.fields,
        Pane::Records => super::datasets::RECORDS.fields,
        Pane::Tasks => super::tasks::TASKS.fields,
        Pane::TaskAttempts => super::tasks::ATTEMPTS.fields,
        Pane::Proposals => super::tasks::PROPOSALS.fields,
        Pane::Next => super::next::NEXT.fields,
        Pane::Capabilities => super::capabilities::CAPABILITIES.fields,
        Pane::Evidence => super::capabilities::EVIDENCE.fields,
        Pane::Policies => super::curation::POLICIES.fields,
        Pane::Queue => super::curation::QUEUE.fields,
        Pane::Curated => super::curation::CURATED.fields,
        Pane::Attempts => super::attempts::ATTEMPTS.fields,
        Pane::Trajectories => super::trajectories::TRAJECTORIES.fields,
        Pane::Live => super::attempts::LIVE.fields,
        _ => return None,
    })
}
