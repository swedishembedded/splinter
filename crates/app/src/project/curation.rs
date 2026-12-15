// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Curation view's tables: the project's policies with their problems
//! and calibration, the selected curation policy's review queue, and below
//! them the selected proposal beside its trajectory (its admission,
//! objectives, each message with its proposed disposition and reason,
//! whether a person must review it, the trajectory's grades), or, while
//! the policies have the focus, the selected policy's problems,
//! calibrations, released decision model and disagreements.

use super::cells::{Cell, Tone};
use super::tables::Spec;
use super::{col, flex};
use crate::filter::{Field, FieldKind, Unit};
use crate::ids::{Pane, RowId};
use splinter_sdk::curation::BatchState;

use crate::model::{
    BatchRow, CalibrationRow, Curation, MeasuredShare, Model, PolicyKind, PolicyRow, QueueRow, Role,
};
use crate::state::State;
use crate::value::Slot;

const fn text(name: &'static str) -> Field {
    Field {
        name,
        kind: FieldKind::Text,
    }
}

/// The groups of a queue, in the order the queue lists them.
pub const GROUPS: [&str; 6] = [
    "needs-person",
    "conflicting",
    "unreviewed",
    "needs-replay",
    "approved",
    "rejected",
];

/// A share with its interval, as a cell shows it: `0.10 [0.02, 0.40]`.
#[must_use]
pub fn share(s: Option<&MeasuredShare>) -> String {
    s.map_or_else(
        || "unmeasured".to_owned(),
        |s| {
            format!(
                "{:.2} [{:.2}, {:.2}] of {}",
                s.value, s.low, s.high, s.total
            )
        },
    )
}

/// What a calibration came to, in words.
#[must_use]
pub fn verdict(c: &CalibrationRow) -> String {
    if c.shortfalls.is_empty() {
        "meets every criterion".to_owned()
    } else {
        format!("falls short: {}", c.shortfalls.join("; "))
    }
}

fn policy_cell(p: &PolicyRow, column: &str) -> Cell {
    match column {
        "policy" => Cell::new(p.name.clone(), Tone::Plain),
        "kind" => Cell::new(p.kind.as_str(), Tone::Dim),
        "version" => p.version.map_or_else(
            || Cell::new("?", Tone::Missing),
            |v| Cell::new(v.to_string(), Tone::Dim),
        ),
        "problems" => match p.problems.len() {
            0 => Cell::new("valid", Tone::Good),
            n => Cell::new(format!("{n} problems"), Tone::Bad),
        },
        "calibration" => match (p.kind, p.calibrations.last()) {
            (PolicyKind::Curation, Some(c)) if c.shortfalls.is_empty() => {
                Cell::new("calibrated", Tone::Good)
            }
            (PolicyKind::Curation, Some(_)) => Cell::new("short", Tone::Warn),
            (PolicyKind::Curation, None) => Cell::new("uncalibrated", Tone::Missing),
            _ => Cell::new("", Tone::Dim),
        },
        _ => Cell::new("", Tone::Plain),
    }
}

/// The project's policy files.
pub const POLICIES: Spec<PolicyRow> = Spec {
    pane: Pane::Policies,
    columns: &[
        flex("policy", "policy", 12),
        col("kind", "kind", 8, 2),
        col("version", "v", 3, 3),
        col("problems", "problems", 11, 0),
        col("calibration", "calibration", 12, 1),
    ],
    fields: &[
        text("policy"),
        text("kind"),
        text("problems"),
        text("calibration"),
    ],
    id: |p| RowId::Policy(p.name.clone()),
    cell: policy_cell,
    number: |p, column| match column {
        "version" => p.version.map(|v| v as f64),
        _ => None,
    },
};

fn group_tone(group: &str) -> Tone {
    match group {
        "needs-person" | "conflicting" => Tone::Warn,
        "needs-replay" => Tone::Accent,
        "approved" => Tone::Good,
        "rejected" => Tone::Bad,
        _ => Tone::Plain,
    }
}

fn queue_cell(q: &QueueRow, column: &str) -> Cell {
    let proposal = q.proposal.as_ref();
    match column {
        "group" => Cell::new(q.group.clone(), group_tone(&q.group)),
        "task" => Cell::new(q.trial.task.clone(), Tone::Plain),
        "slot" => Cell::new(q.slot.clone(), Tone::Dim),
        "proposed" => match proposal.and_then(|p| p.admission.clone()) {
            Some(a) => Cell::new(
                a.clone(),
                if a == "approve" {
                    Tone::Good
                } else {
                    Tone::Bad
                },
            ),
            None if proposal.is_some() => Cell::new("no decision", Tone::Missing),
            None => Cell::new("", Tone::Dim),
        },
        "person" => q
            .person
            .clone()
            .map_or_else(|| Cell::new("", Tone::Dim), |p| Cell::new(p, Tone::Accent)),
        "why" => {
            let why = if q.routing.is_empty() {
                proposal.map_or_else(String::new, |p| p.reason.clone())
            } else {
                q.routing.join("; ")
            };
            Cell::new(why, Tone::Dim)
        }
        _ => Cell::new("", Tone::Plain),
    }
}

/// A curation policy's review queue.
pub const QUEUE: Spec<QueueRow> = Spec {
    pane: Pane::Queue,
    columns: &[
        col("group", "group", 12, 0),
        col("task", "task", 18, 0),
        col("proposed", "proposed", 11, 1),
        col("person", "person", 8, 2),
        flex("why", "why", 16),
        col("slot", "slot", 20, 3),
    ],
    fields: &[
        text("group"),
        text("task"),
        text("proposed"),
        text("person"),
        text("why"),
        text("slot"),
    ],
    id: |q| RowId::Queued(q.policy.clone(), q.trace.clone()),
    cell: queue_cell,
    number: |_, _| None,
};

/// A line of the pane below the queue.
#[derive(Clone, Debug, PartialEq)]
pub struct CuratedLine {
    /// Its position.
    pub index: usize,
    /// What it is: `decision`, `message`, `grade`, `calibration`, ...
    pub kind: &'static str,
    /// What it says.
    pub text: String,
    /// How it is drawn.
    pub tone: Tone,
    /// The step of the trajectory it is about, for a message.
    pub step: Option<usize>,
}

fn curated_cell(l: &CuratedLine, column: &str) -> Cell {
    match column {
        "what" => Cell::new(l.kind, Tone::Dim),
        "detail" => Cell::new(l.text.clone(), l.tone),
        _ => Cell::new("", Tone::Plain),
    }
}

/// The lines below the queue.
pub const CURATED: Spec<CuratedLine> = Spec {
    pane: Pane::Curated,
    columns: &[col("what", "what", 12, 0), flex("detail", "detail", 30)],
    fields: &[
        text("what"),
        text("detail"),
        Field {
            name: "step",
            kind: FieldKind::Number(Unit::Count),
        },
    ],
    id: |l| RowId::Line(l.index),
    cell: curated_cell,
    number: |l, column| match column {
        "step" => l.step.map(|s| s as f64),
        _ => None,
    },
};

/// The project's curation, as delivered.
#[must_use]
pub fn curation(model: &Model) -> Option<&Curation> {
    model.curation.value()
}

/// The project's policy files.
#[must_use]
pub fn policies(model: &Model) -> &[PolicyRow] {
    curation(model).map_or(&[], |c| c.policies.as_slice())
}

/// The policy selected in the policies table.
#[must_use]
pub fn selected_policy<'a>(state: &State, model: &'a Model) -> Option<&'a PolicyRow> {
    super::selected_in(state, Pane::Policies, &POLICIES, policies(model))
}

/// The curation policy whose queue is shown: the selected one, else the
/// first curation policy.
#[must_use]
pub fn shown_policy<'a>(state: &State, model: &'a Model) -> Option<&'a PolicyRow> {
    selected_policy(state, model)
        .filter(|p| p.kind == PolicyKind::Curation)
        .or_else(|| {
            policies(model)
                .iter()
                .find(|p| p.kind == PolicyKind::Curation)
        })
}

/// The shown curation policy's queue.
#[must_use]
pub fn queue<'a>(state: &State, model: &'a Model) -> &'a [QueueRow] {
    let (Some(curation), Some(policy)) = (curation(model), shown_policy(state, model)) else {
        return &[];
    };
    curation.queues.get(&policy.name).map_or(&[], Vec::as_slice)
}

/// The trajectory selected in the queue.
#[must_use]
pub fn selected_entry<'a>(state: &State, model: &'a Model) -> Option<&'a QueueRow> {
    super::selected_in(state, Pane::Queue, &QUEUE, queue(state, model))
}

/// The group counts of `policy`'s queue, in queue order, as one line: every
/// group, or only those that hold a trajectory (`all` false).
#[must_use]
pub fn counts(policy: &PolicyRow, all: bool) -> String {
    let shown: Vec<String> = GROUPS
        .iter()
        .map(|g| (g, policy.counts.get(*g).copied().unwrap_or(0)))
        .filter(|(_, n)| all || *n > 0)
        .map(|(g, n)| format!("{g} {n}"))
        .collect();
    if shown.is_empty() {
        "nothing queued".to_owned()
    } else {
        shown.join("  ")
    }
}

/// The newest batch run, whatever its state: the one the menu opens in the
/// Runs view.
#[must_use]
pub fn newest_batch(model: &Model) -> Option<&BatchRow> {
    curation(model).and_then(|c| c.batches.first())
}

/// Where a batch stands, in a word.
#[must_use]
pub fn state_word(batch: &BatchRow) -> &'static str {
    match batch.state {
        BatchState::Starting => "starting",
        BatchState::Running => "running",
        BatchState::Stalled => "stalled",
        BatchState::Finished => "finished",
        BatchState::Failed => "failed",
    }
}

/// How many failed items of a batch are named under it.
const FAILURES_SHOWN: usize = 3;

/// One line of the batches in progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchLine {
    /// What it says.
    pub text: String,
    /// How it is drawn.
    pub tone: Tone,
}

/// The batches not finished, each as one line of its items done, total and
/// failed and where it stands, then the first of its failed items with why.
/// A finished batch has stored its results and is not listed; a total the
/// batch's inputs do not give is said to be unknown, never `0`.
#[must_use]
pub fn batch_lines(model: &Model) -> Vec<BatchLine> {
    curation(model).map_or_else(Vec::new, |c| lines_of("batch", &c.batches))
}

/// The batches of `batches` not finished, as [`batch_lines`] draws them,
/// each named `label` and its id.
#[must_use]
pub fn lines_of(label: &str, batches: &[BatchRow]) -> Vec<BatchLine> {
    let mut lines = Vec::new();
    for b in batches.iter().filter(|b| b.state != BatchState::Finished) {
        let progress = b.total.map_or_else(
            || format!("{} done, total unknown", b.done),
            |total| format!("{} of {total} done", b.done),
        );
        let (tone, state) = match b.state {
            BatchState::Starting | BatchState::Running => (Tone::Accent, state_word(b).to_owned()),
            BatchState::Stalled => (
                Tone::Bad,
                "stalled: nobody holds its run; start it again to continue".to_owned(),
            ),
            BatchState::Failed => (
                Tone::Bad,
                "failed: start it again to ask about the rest".to_owned(),
            ),
            BatchState::Finished => continue,
        };
        lines.push(BatchLine {
            text: format!(
                "{label} {} ({}): {progress}, {} failed, {state}",
                b.id, b.kind, b.failed
            ),
            tone,
        });
        for why in b.failures.iter().take(FAILURES_SHOWN) {
            lines.push(BatchLine {
                text: format!("  failed {why}"),
                tone: Tone::Bad,
            });
        }
    }
    lines
}

/// The lines below the queue: the selected proposal beside its
/// trajectory, or the selected policy while the policies have the focus.
#[must_use]
pub fn curated(state: &State, model: &Model) -> Vec<CuratedLine> {
    let mut lines = Lines::default();
    if state.focus == Pane::Policies {
        if let Some(policy) = selected_policy(state, model) {
            policy_lines(policy, &mut lines);
        }
        return lines.0;
    }
    if let Some(entry) = selected_entry(state, model) {
        entry_lines(entry, model, &mut lines);
    }
    lines.0
}

#[derive(Default)]
struct Lines(Vec<CuratedLine>);

impl Lines {
    fn push(&mut self, kind: &'static str, text: impl Into<String>, tone: Tone) {
        self.push_step(kind, text, tone, None);
    }

    fn push_step(
        &mut self,
        kind: &'static str,
        text: impl Into<String>,
        tone: Tone,
        step: Option<usize>,
    ) {
        let index = self.0.len();
        self.0.push(CuratedLine {
            index,
            kind,
            text: text.into(),
            tone,
            step,
        });
    }
}

fn policy_lines(p: &PolicyRow, out: &mut Lines) {
    out.push("file", p.file.clone(), Tone::Dim);
    for problem in &p.problems {
        out.push("problem", problem.clone(), Tone::Bad);
    }
    if p.kind == PolicyKind::Curation {
        out.push("queue", counts(p, true), Tone::Plain);
        out.push(
            "decision",
            p.released.clone().map_or_else(
                || "no decision model released".to_owned(),
                |m| format!("released: {m}"),
            ),
            Tone::Accent,
        );
        if p.calibrations.is_empty() {
            out.push(
                "calibration",
                "none: every proposal goes to a person",
                Tone::Missing,
            );
        }
        for c in p.calibrations.iter().rev() {
            out.push(
                "calibration",
                format!("{} on {} labelled: {}", c.binding, c.labelled, verdict(c)),
                if c.shortfalls.is_empty() {
                    Tone::Good
                } else {
                    Tone::Warn
                },
            );
            out.push(
                "",
                format!(
                    "false acceptance {}  false rejection {}",
                    share(c.false_acceptance.as_ref()),
                    share(c.false_rejection.as_ref())
                ),
                Tone::Plain,
            );
            out.push(
                "",
                format!(
                    "admission agreement {}  disposition agreement {}",
                    share(c.admission_agreement.as_ref()),
                    share(c.disposition_agreement.as_ref())
                ),
                Tone::Plain,
            );
        }
    }
    for d in &p.disagreements {
        out.push("disagrees", d.clone(), Tone::Warn);
    }
}

fn role(r: &Role) -> &str {
    match r {
        Role::User => "user",
        Role::Agent => "agent",
        Role::System => "system",
        Role::Other(name) => name,
    }
}

fn entry_lines(q: &QueueRow, model: &Model, out: &mut Lines) {
    out.push(
        "trajectory",
        format!("{} {} ({})", q.trial.run.0, q.slot, q.group),
        Tone::Plain,
    );
    if let Some(person) = &q.person {
        out.push("person", format!("decided: {person}"), Tone::Accent);
    }
    let proposal = q.proposal.as_ref();
    match proposal {
        Some(p) => {
            let admission = p.admission.clone().unwrap_or_else(|| "no decision".into());
            let objectives = if p.objectives.is_empty() {
                String::new()
            } else {
                format!(" for {}", p.objectives.join(", "))
            };
            out.push(
                "proposed",
                format!("{admission}{objectives}: {}", p.reason),
                if p.admission.as_deref() == Some("approve") {
                    Tone::Good
                } else {
                    Tone::Bad
                },
            );
            out.push("model", p.binding.clone(), Tone::Dim);
            for problem in &p.problems {
                out.push("refused", problem.clone(), Tone::Bad);
            }
        }
        None => out.push("proposed", "no proposal", Tone::Missing),
    }
    if q.routing.is_empty() {
        if proposal.is_some_and(|p| p.admission.is_some()) {
            out.push("review", "may be accepted as it stands", Tone::Good);
        }
    } else {
        for why in &q.routing {
            out.push(
                "review",
                format!("a person must review it: {why}"),
                Tone::Warn,
            );
        }
    }
    let messages = proposal.map_or(&[][..], |p| p.messages.as_slice());
    match model.conversations.get(&q.trial) {
        Some(c) if !c.steps.is_empty() => {
            for step in &c.steps {
                let id: Option<u64> = step.id.parse().ok();
                let decided = messages.iter().find(|m| Some(m.step) == id);
                let first = step.text.lines().next().unwrap_or_default();
                let calls = if step.calls.is_empty() {
                    String::new()
                } else {
                    format!(
                        " [{}]",
                        step.calls
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                };
                // The disposition first, so a narrow pane still shows it.
                let disposition = decided.map_or_else(String::new, |m| {
                    format!(" -> {} ({})", m.disposition, m.reason)
                });
                out.push_step(
                    "message",
                    format!(
                        "#{} {}{disposition}: {first}{calls}",
                        step.id,
                        role(&step.role)
                    ),
                    if decided.is_some() {
                        Tone::Accent
                    } else {
                        Tone::Plain
                    },
                    Some(step.index),
                );
            }
        }
        Some(c) if c.error.is_some() => out.push(
            "message",
            format!(
                "the trajectory cannot be read: {}",
                c.error.clone().unwrap_or_default()
            ),
            Tone::Bad,
        ),
        _ => {
            for m in messages {
                out.push(
                    "message",
                    format!("#{} -> {} ({})", m.step, m.disposition, m.reason),
                    Tone::Accent,
                );
            }
        }
    }
    for g in &q.grades {
        let score = g
            .score
            .map_or_else(|| "unmeasured".to_owned(), |s| format!("{s}"));
        out.push(
            "grade",
            format!(
                "{} {} by {}: {score}  {}",
                g.policy, g.criterion, g.grader, g.evidence
            ),
            Tone::Plain,
        );
    }
}

/// Whether the curation was delivered and holds no policy.
#[must_use]
pub fn empty(model: &Model) -> bool {
    matches!(&model.curation, Slot::Ready(c) if c.policies.is_empty())
}
