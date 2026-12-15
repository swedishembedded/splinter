// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The project's curation as the Curation view shows it, read through
//! `splinter_sdk::curation`: every policy file with its problems, each
//! curation policy's calibrations, released decision model and review
//! queue, each grading policy's disagreements, and the latest grades of
//! every queued trajectory. What a detached batch committed is stored
//! first ([`curation::import_batches`]), so its proposals are queued as the
//! batch makes them.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_sdk::curation::{
    self, CalibrationRecord, Grade, Grader, PolicyFile, PolicyKind as Kind, Proposal, QueueEntry,
};

use super::RunDirectories;
use crate::model::{
    BatchRow, CalibrationRow, Curation, GradeLine, MeasuredShare, PolicyKind, PolicyRow,
    ProposalView, ProposedMessage, QueueRow, RunId, TrialKey,
};
use crate::sanitize::{clean, clean_line};

/// What reads the project's curation.
pub trait CurationSource {
    /// The project's policies and their review queues, after storing what
    /// a detached batch committed.
    ///
    /// # Errors
    /// The project's curation records cannot be read.
    fn curation(&self) -> Result<Curation, String>;
}

impl CurationSource for RunDirectories {
    fn curation(&self) -> Result<Curation, String> {
        read(&self.root, &self.host)
    }
}

fn line(e: impl ToString) -> String {
    clean_line(&e.to_string())
}

/// The curation of the project in `root`, its batch runs read as a reader
/// on the host `host` reads a run.
///
/// # Errors
/// A record file cannot be read.
pub fn read(root: &Path, host: &str) -> Result<Curation, String> {
    let imported = curation::import_batches(root).map_err(line)?;
    let mut out = Curation {
        imported,
        batches: curation::batch_progress(root, host)
            .iter()
            .map(|b| batch_row(root, b))
            .collect(),
        ..Curation::default()
    };
    let mut grades: BTreeMap<String, Vec<Grade>> = BTreeMap::new();
    for g in curation::grades(root, None).map_err(line)? {
        grades.entry(g.trace.hex().to_owned()).or_default().push(g);
    }
    for file in curation::policy_files(root) {
        let mut row = policy_row(&file);
        let valid = file.problems.is_empty();
        match file.kind {
            Some(Kind::Curation) if valid => match curation::queue(root, &file.name, &[]) {
                Ok(queue) => {
                    for (group, n) in &queue.counts {
                        row.counts.insert(group_name(*group), *n);
                    }
                    row.routine = queue
                        .of(curation::Group::Unreviewed)
                        .filter(|e| e.proposal.is_some() && e.routing.is_empty())
                        .count();
                    out.queues.insert(
                        clean_line(&file.name),
                        queue
                            .entries
                            .iter()
                            .map(|e| queue_row(&file.name, e, &grades))
                            .collect(),
                    );
                    row.calibrations = curation::calibrations(root, &file.name)
                        .map_err(line)?
                        .iter()
                        .map(calibration_row)
                        .collect();
                    row.released = curation::released_decision_model(root, &file.name)
                        .map_err(line)?
                        .map(|r| clean_line(&r.model));
                }
                Err(e) => out.problems.push(line(format!("{}: {e}", file.name))),
            },
            Some(Kind::Grading) if valid => {
                row.disagreements = curation::disagreements(root, &file.name)
                    .map_err(line)?
                    .iter()
                    .map(|d| {
                        clean_line(&format!(
                            "{} {}: {} by {} against {}",
                            d.trial.slot, d.criterion, d.person, d.author, d.graded
                        ))
                    })
                    .collect();
            }
            _ => {}
        }
        out.policies.push(row);
    }
    Ok(out)
}

fn policy_row(file: &PolicyFile) -> PolicyRow {
    PolicyRow {
        name: clean_line(&file.name),
        file: clean_line(&file.file.display().to_string()),
        kind: match file.kind {
            Some(Kind::Curation) => PolicyKind::Curation,
            Some(Kind::Grading) => PolicyKind::Grading,
            None => PolicyKind::Unknown,
        },
        version: file.version,
        problems: file.problems.iter().map(|p| clean_line(p)).collect(),
        counts: BTreeMap::new(),
        routine: 0,
        calibrations: Vec::new(),
        released: None,
        disagreements: Vec::new(),
    }
}

/// A group's name, as the queue and the command line spell it.
fn group_name(group: curation::Group) -> String {
    serde_json::to_value(group)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn share(s: Option<&splinter_sdk::measure::pilot::Share>) -> Option<MeasuredShare> {
    s.map(|s| MeasuredShare {
        value: s.value,
        low: s.low,
        high: s.high,
        successes: s.successes as u64,
        total: s.total as u64,
    })
}

fn batch_row(root: &Path, b: &curation::BatchProgress) -> BatchRow {
    let kind = match b.kind {
        curation::BatchKind::Propose => "propose",
        curation::BatchKind::Grade => "grade",
    };
    progress_row(root, b, kind)
}

/// The row of the batch run `b`, whatever it asks: `kind` is what it
/// does, in a word.
pub(super) fn progress_row<K>(
    root: &Path,
    b: &splinter_sdk::counterfactuals::BatchProgressOf<K>,
    kind: &'static str,
) -> BatchRow {
    let run = b.run.strip_prefix(root).unwrap_or(&b.run);
    BatchRow {
        id: clean_line(&b.id),
        kind,
        run: RunId(clean_line(&run.display().to_string())),
        state: b.state,
        total: b.total,
        done: b.done,
        running: b.running,
        failed: b.failed,
        failures: b
            .failures
            .iter()
            .map(|f| clean_line(&format!("{}: {}", f.item, f.why)))
            .collect(),
    }
}

fn calibration_row(c: &CalibrationRecord) -> CalibrationRow {
    CalibrationRow {
        binding: clean_line(&c.binding),
        labelled: c.measured.labelled,
        false_acceptance: share(c.measured.false_acceptance.as_ref()),
        false_rejection: share(c.measured.false_rejection.as_ref()),
        admission_agreement: share(c.measured.admission_agreement.as_ref()),
        disposition_agreement: share(c.measured.disposition_agreement.as_ref()),
        shortfalls: c.shortfalls.iter().map(|s| clean_line(s)).collect(),
        at: c.at,
    }
}

fn queue_row(policy: &str, e: &QueueEntry, grades: &BTreeMap<String, Vec<Grade>>) -> QueueRow {
    let index = e
        .trial
        .slot
        .rsplit('/')
        .next()
        .and_then(|i| i.parse().ok())
        .unwrap_or_default();
    let attempt = e.proposal.as_ref().map_or(0, |p| p.attempt);
    let trace = e.trace.hex().to_owned();
    QueueRow {
        policy: clean_line(policy),
        trial: TrialKey {
            run: RunId(clean_line(&e.trial.run.display().to_string())),
            stage: clean_line(&e.trial.stage),
            pass: clean_line(e.trial.slot.split('/').next().unwrap_or_default()),
            task: clean_line(&e.task),
            slot: index,
            attempt,
        },
        slot: clean_line(&e.trial.slot),
        group: group_name(e.group),
        person: e
            .person
            .map(|a| clean_line(&format!("{a:?}").to_lowercase())),
        proposal: e.proposal.as_ref().map(proposal_view),
        routing: e.routing.iter().map(|r| clean_line(r)).collect(),
        grades: grades
            .get(&trace)
            .map_or_else(Vec::new, |g| latest_grades(g)),
        trace,
    }
}

fn proposal_view(p: &Proposal) -> ProposalView {
    let decision = p.decision.as_ref();
    ProposalView {
        id: clean_line(p.id.as_str()),
        admission: decision
            .map(|d| clean_line(&format!("{:?}", d.admission.decision).to_lowercase())),
        objectives: decision.map_or_else(Vec::new, |d| {
            d.admission
                .objectives
                .iter()
                .map(|o| {
                    clean_line(
                        &serde_json::to_value(o)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_owned))
                            .unwrap_or_default(),
                    )
                })
                .collect()
        }),
        reason: decision.map_or_else(String::new, |d| clean_line(&d.reason)),
        needs_person: decision.is_some_and(|d| d.needs_person),
        binding: clean_line(&p.binding),
        problems: p.problems.iter().map(|x| clean_line(x)).collect(),
        messages: decision.map_or_else(Vec::new, |d| {
            d.messages
                .iter()
                .map(|m| ProposedMessage {
                    step: m.message.step,
                    disposition: serde_json::to_value(m.disposition)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default(),
                    reason: clean_line(&m.reason),
                })
                .collect()
        }),
        decision: decision
            .and_then(|d| serde_yaml::to_string(d).ok())
            .map_or_else(String::new, |t| clean(&t)),
    }
}

/// The latest grade of each grading policy and kind of grader (code or a
/// model, and a person, kept apart), each criterion a line.
fn latest_grades(all: &[Grade]) -> Vec<GradeLine> {
    let mut latest: BTreeMap<(String, bool), &Grade> = BTreeMap::new();
    for g in all {
        let person = matches!(g.grader, Grader::Person { .. });
        latest.insert((g.policy.name.clone(), person), g);
    }
    let mut out = Vec::new();
    for g in latest.values() {
        let grader = match &g.grader {
            Grader::Code => "code".to_owned(),
            Grader::Model { model, .. } => format!("model {model}"),
            Grader::Person { author } => format!("person {author}"),
        };
        for (criterion, score) in &g.scores {
            out.push(GradeLine {
                policy: clean_line(&format!("{} v{}", g.policy.name, g.policy.version)),
                grader: clean_line(&grader),
                criterion: clean_line(criterion),
                score: score.value,
                evidence: clean_line(&score.evidence),
            });
        }
    }
    out
}
