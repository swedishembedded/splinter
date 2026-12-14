// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A person's side of curation: a review kept as a curation example, the
//! review queue, and a verdict on a proposal.
//!
//! A decision is written only through the project's existing writers: the
//! admission as a `splinter.review/v1` line naming the trial's trace
//! ([`crate::review::append_trial`]), each disposition as a
//! `splinter.annotation/v1` event ([`crate::refine::annotations::append`]).
//! A rejected or changed proposal becomes a curation example of the
//! person's correction.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_data::Objective;

use super::{curation_policy, in_project, item_of, CurateError};
use crate::curation::calibration::{self, CalibrationRecord};
use crate::curation::examples::{self, CurationExample, ExampleSource};
use crate::curation::grading;
use crate::curation::item::CurationItem;
use crate::curation::proposal::{
    self, AdmissionDecision, Admit, DecisionReply, MessageDecision, Proposal,
};
use crate::curation::queue::{self, CurationDecision, Group, DECISION_SCHEMA};
use crate::curation::{
    file, CALIBRATIONS_FILE, DECISIONS_FILE, EXAMPLES_FILE, GRADES_FILE, PROPOSALS_FILE,
};
use crate::refine::annotations::{self, Annotation, AnnotationEvent, AnnotationLog, Marking};
use crate::refine::{causal, DerivedTrajectory, Disposition, MessageId, TrialName};
use crate::review::{self, Decision, Review, PROJECT_REVIEWS};
use crate::trajectories::annotation_file;

/// The review target of the trial an item is of.
fn target(item: &CurationItem) -> String {
    review::trial_target(&item.trial.stage, &item.task, item.index, item.attempt)
}

/// The latest approval or rejection of each trace in the project's review
/// file, with the reviewer's note.
pub(crate) fn person_decisions(project: &Path) -> BTreeMap<Digest, (Admit, String, String)> {
    let mut out = BTreeMap::new();
    for line in review::decisions(&project.join(PROJECT_REVIEWS)) {
        let (Some(trace), Some(decision)) = (
            line["trace"].as_str().and_then(|t| Digest::parse(t).ok()),
            line["decision"].as_str().and_then(Decision::parse),
        ) else {
            continue;
        };
        let admit = match decision {
            Decision::Approved => Admit::Approve,
            Decision::Rejected => Admit::Reject,
            Decision::Note => continue,
        };
        let text = |key: &str| line[key].as_str().unwrap_or_default().to_owned();
        out.insert(trace, (admit, text("note"), text("target")));
    }
    out
}

/// Each step's effective disposition of `trace`, with the reason of the
/// event that set it.
fn dispositions_with_reasons(log: &AnnotationLog, trace: &Digest) -> Vec<MessageDecision> {
    let effective = log.effective(trace);
    let mut reasons: BTreeMap<u64, String> = BTreeMap::new();
    for event in log.of_trace(trace) {
        if let Annotation::Disposition {
            messages, reason, ..
        } = &event.annotation
        {
            for m in messages {
                reasons.insert(m.step, reason.clone());
            }
        }
    }
    effective
        .into_iter()
        .map(|(step, disposition)| MessageDecision {
            message: MessageId::new(trace.clone(), step),
            disposition,
            reason: reasons.remove(&step).unwrap_or_default(),
        })
        .collect()
}

/// A person's review of a trajectory to keep as a curation example.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExampleRequest {
    /// The trial.
    pub trial: TrialName,
    /// The objectives an approved trajectory suits.
    pub objectives: Vec<Objective>,
    /// The grading policy it was graded under, by name, when it was.
    #[serde(default)]
    pub grading: Option<String>,
    /// Who decided.
    pub author: String,
}

/// Keeps the person's review of `request.trial` (the latest approval or
/// rejection of its trace, and its messages' effective dispositions with
/// their reasons) as a curation example, with its grading policy and the
/// derived trajectory it was last committed as; the example.
///
/// # Errors
/// The trial cannot be read; nobody approved or rejected it; an approval
/// names no objective; the file cannot be written.
pub fn record_example(
    project: &Path,
    request: &ExampleRequest,
) -> Result<CurationExample, CurateError> {
    let item = item_of(project, &request.trial)?;
    let (admit, note, _) = person_decisions(project)
        .remove(&item.trace)
        .ok_or_else(|| {
            CurateError::one(format!(
                "nobody approved or rejected {} (trace {}): review it first",
                target(&item),
                item.trace
            ))
        })?;
    let log = AnnotationLog::read(&annotation_file(project))?;
    let (objectives, messages) = match admit {
        Admit::Approve if request.objectives.is_empty() => {
            return Err(CurateError::one(
                "an approved example names the objectives it suits",
            ))
        }
        Admit::Approve => (
            request.objectives.clone(),
            dispositions_with_reasons(&log, &item.trace),
        ),
        Admit::Reject => (Vec::new(), Vec::new()),
    };
    let decision = DecisionReply {
        admission: AdmissionDecision {
            decision: admit,
            objectives,
        },
        messages,
        reason: if note.trim().is_empty() {
            "reviewed".to_owned()
        } else {
            note
        },
        needs_person: false,
    };
    let mut example = CurationExample::new(
        item.trace.clone(),
        item.trial.clone(),
        item.task.clone(),
        decision,
        ExampleSource::Review,
        &request.author,
    );
    if let Some(name) = &request.grading {
        let (policy, _) = super::grading_policy(project, name)?;
        let grades = grading::read(&file(project, GRADES_FILE))?;
        example.grading = grading::latest(&grades, &item.trace, &policy.name, false)
            .map(|g| g.policy.clone())
            .or_else(|| Some(policy.reference()));
    }
    example.projection = log.latest_commit(&item.trace).map(|(d, _)| d.clone());
    examples::append(&file(project, EXAMPLES_FILE), &example)?;
    Ok(example)
}

/// Every curation example of `project`, in the order written.
///
/// # Errors
/// The example file holds a line that is not an example.
pub fn examples(project: &Path) -> Result<Vec<CurationExample>, CurateError> {
    Ok(examples::read(&file(project, EXAMPLES_FILE))?)
}

/// One trajectory in the queue.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QueueEntry {
    /// The trace.
    pub trace: Digest,
    /// Its trial.
    pub trial: TrialName,
    /// The task.
    pub task: String,
    /// Where it stands.
    pub group: Group,
    /// A person's decision, when there is one.
    pub person: Option<Admit>,
    /// Its latest proposal under the policy.
    pub proposal: Option<Proposal>,
    /// Why its proposal must be reviewed by a person; none when it may be
    /// accepted as it stands.
    pub routing: Vec<String>,
}

/// The review queue of a policy.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Queue {
    /// The policy.
    pub policy: String,
    /// Every trajectory, in group order, then by trace.
    pub entries: Vec<QueueEntry>,
    /// How many are in each group.
    pub counts: BTreeMap<Group, usize>,
}

impl Queue {
    /// The entries of `group`.
    pub fn of(&self, group: Group) -> impl Iterator<Item = &QueueEntry> {
        self.entries.iter().filter(move |e| e.group == group)
    }
}

/// The review queue of the curation policy `policy` of `project`: every
/// trajectory with a proposal under it, and every trial of `selection`.
///
/// # Errors
/// The policy, a trial or a record cannot be read.
pub fn queue(project: &Path, policy: &str, selection: &[TrialName]) -> Result<Queue, CurateError> {
    let (policy, _) = curation_policy(project, policy)?;
    let proposals = proposal::read(&file(project, PROPOSALS_FILE))?;
    let answered: BTreeSet<Digest> = queue::read(&file(project, DECISIONS_FILE))?
        .into_iter()
        .map(|d| d.proposal)
        .collect();
    let calibrations = calibration::read(&file(project, CALIBRATIONS_FILE))?;
    let people = person_decisions(project);
    let log = AnnotationLog::read(&annotation_file(project))?;
    let mut latest: BTreeMap<Digest, &Proposal> = BTreeMap::new();
    for p in proposals.iter().filter(|p| p.policy.name == policy.name) {
        latest.insert(p.trace.clone(), p);
    }
    let mut trials: BTreeMap<Digest, (TrialName, String)> = latest
        .values()
        .map(|p| (p.trace.clone(), (p.trial.clone(), p.task.clone())))
        .collect();
    for trial in selection {
        let item = item_of(project, trial)?;
        trials.entry(item.trace).or_insert((item.trial, item.task));
    }
    let mut entries = Vec::new();
    for (trace, (trial, task)) in trials {
        let proposal = latest.get(&trace).copied();
        let person = people.get(&trace).map(|(a, _, _)| *a);
        let routing = proposal.map_or_else(Vec::new, |p| {
            queue::routing(p, &policy.review, latest_calibration(&calibrations, p))
        });
        let needs_replay =
            person == Some(Admit::Approve) && needs_replay(project, &log, &trial, &trace)?;
        let answered = proposal.is_some_and(|p| answered.contains(&p.id));
        entries.push(QueueEntry {
            group: queue::group(person, proposal, answered, needs_replay, &routing),
            trace,
            trial,
            task,
            person,
            proposal: proposal.cloned(),
            routing,
        });
    }
    entries.sort_by_key(|e| {
        (
            Group::ALL.iter().position(|g| *g == e.group),
            e.trace.clone(),
        )
    });
    let mut counts = BTreeMap::new();
    for e in &entries {
        *counts.entry(e.group).or_insert(0) += 1;
    }
    Ok(Queue {
        policy: policy.name,
        entries,
        counts,
    })
}

fn latest_calibration<'a>(
    records: &'a [CalibrationRecord],
    p: &Proposal,
) -> Option<&'a CalibrationRecord> {
    calibration::latest(records, &p.policy.digest, &p.examples, &p.binding)
}

/// Whether the derived trajectory `trace` was last committed as changed
/// the environment history its kept actions ran in and no replay of it
/// verified it.
fn needs_replay(
    project: &Path,
    log: &AnnotationLog,
    trial: &TrialName,
    trace: &Digest,
) -> Result<bool, CurateError> {
    let Some((derived, _)) = log.latest_commit(trace) else {
        return Ok(false);
    };
    let verified = log
        .replays(derived)
        .any(|e| crate::refine::replay::verified(project, e).is_ok_and(|ok| ok));
    if verified {
        return Ok(false);
    }
    let made = DerivedTrajectory::load(project, derived).map_err(CurateError::one)?;
    let item = item_of(project, &in_project(project, trial))?;
    Ok(causal::analyse(&item.trajectory, &made.refinement).replay_required)
}

/// A person's verdict on a proposal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// Accepted as proposed.
    Accept,
    /// Rejected: the other admission is the person's decision (an approval
    /// for the policy's objectives), with no dispositions.
    Reject {
        /// Why.
        reason: String,
    },
    /// Changed: the person's own decision replaces it.
    Change {
        /// The person's decision.
        decision: DecisionReply,
    },
}

/// Applies a person's `verdict` on the proposal `id` of `project`: the
/// decision written through the review and annotation files, a correction
/// kept as a curation example, the verdict recorded; the verdict.
///
/// # Errors
/// No such proposal; a verdict already answered it; there is nothing to
/// accept or reject (the proposal holds no decision: change it); a changed
/// decision fails the policy's checks; a file cannot be written.
pub fn decide(
    project: &Path,
    id: &Digest,
    verdict: &Verdict,
    author: &str,
) -> Result<CurationDecision, CurateError> {
    if author.trim().is_empty() {
        return Err(CurateError::one("a verdict names who gave it"));
    }
    let proposals = proposal::read(&file(project, PROPOSALS_FILE))?;
    let found = proposals
        .iter()
        .rev()
        .find(|p| &p.id == id)
        .ok_or_else(|| CurateError::one(format!("no proposal {id}")))?;
    if queue::read(&file(project, DECISIONS_FILE))?
        .iter()
        .any(|d| &d.proposal == id)
    {
        return Err(CurateError::one(format!(
            "proposal {id} was already answered"
        )));
    }
    let (policy, _) = curation_policy(project, &found.policy.name)?;
    let item = item_of(project, &in_project(project, &found.trial))?;
    if item.trace != found.trace {
        return Err(CurateError::one(format!(
            "the trial {} now holds another trace than the one proposed about",
            found.trial.slot
        )));
    }
    let nothing = || {
        CurateError::one(format!(
            "proposal {id} holds no decision: change it instead"
        ))
    };
    let (kind, decision) = match verdict {
        Verdict::Accept => (
            queue::Verdict::Accepted,
            found.decision.clone().ok_or_else(nothing)?,
        ),
        Verdict::Reject { reason } => {
            let proposed = found.decision.as_ref().ok_or_else(nothing)?;
            let flipped = proposed.admission.decision.flipped();
            let objectives = match flipped {
                Admit::Approve => policy.objectives.clone(),
                Admit::Reject => Vec::new(),
            };
            let decision = DecisionReply {
                admission: AdmissionDecision {
                    decision: flipped,
                    objectives,
                },
                messages: Vec::new(),
                reason: reason.clone(),
                needs_person: false,
            };
            (queue::Verdict::Rejected, decision)
        }
        Verdict::Change { decision } => (queue::Verdict::Changed, decision.clone()),
    };
    let problems = proposal::check(&decision, &policy, &item);
    if !problems.is_empty() {
        return Err(CurateError::Refused(problems));
    }
    write_decision(project, &item, &decision, author)?;
    let example = match kind {
        queue::Verdict::Accepted => None,
        _ => {
            let example = CurationExample::new(
                item.trace.clone(),
                item.trial.clone(),
                item.task.clone(),
                decision.clone(),
                ExampleSource::Correction {
                    proposal: id.clone(),
                },
                author,
            );
            examples::append(&file(project, EXAMPLES_FILE), &example)?;
            Some(example.id)
        }
    };
    let record = CurationDecision {
        schema: DECISION_SCHEMA.into(),
        proposal: id.clone(),
        trace: item.trace,
        verdict: kind,
        decision,
        example,
        author: author.to_owned(),
        at: crate::curation::now(),
    };
    queue::append(&file(project, DECISIONS_FILE), &record)?;
    Ok(record)
}

/// Every problem the policy's checks find with `decision` as a person's
/// decision on the proposal `id` of `project`; none when it may be
/// written. Nothing is written.
///
/// # Errors
/// No such proposal; its policy or trial cannot be read.
pub fn check_decision(
    project: &Path,
    id: &Digest,
    decision: &DecisionReply,
) -> Result<Vec<String>, CurateError> {
    let proposals = proposal::read(&file(project, PROPOSALS_FILE))?;
    let found = proposals
        .iter()
        .rev()
        .find(|p| &p.id == id)
        .ok_or_else(|| CurateError::one(format!("no proposal {id}")))?;
    let (policy, _) = curation_policy(project, &found.policy.name)?;
    let item = item_of(project, &in_project(project, &found.trial))?;
    Ok(proposal::check(decision, &policy, &item))
}

/// The decision written through the review and annotation writers.
fn write_decision(
    project: &Path,
    item: &CurationItem,
    decision: &DecisionReply,
    author: &str,
) -> Result<(), CurateError> {
    let review = Review {
        run: Some(item.trial.run.to_string_lossy().into_owned()),
        target: target(item),
        decision: match decision.admission.decision {
            Admit::Approve => Decision::Approved,
            Admit::Reject => Decision::Rejected,
        },
        note: decision.reason.clone(),
        reviewer: author.to_owned(),
    };
    review::append_trial(&project.join(PROJECT_REVIEWS), &review, item.trace.as_str())
        .map_err(CurateError::one)?;
    let mut grouped: BTreeMap<(Disposition, String), Vec<MessageId>> = BTreeMap::new();
    for m in &decision.messages {
        grouped
            .entry((m.disposition, m.reason.clone()))
            .or_default()
            .push(m.message.clone());
    }
    for ((disposition, reason), messages) in grouped {
        let marking = match disposition {
            Disposition::Supervise => Marking::Supervise,
            Disposition::ContextOnly => Marking::ContextOnly,
            Disposition::Omit => Marking::Omit,
        };
        let event = AnnotationEvent::now(
            item.trace.clone(),
            Annotation::Disposition {
                messages,
                disposition: marking,
                reason,
            },
            author,
        );
        annotations::append(&annotation_file(project), &event).map_err(CurateError::one)?;
    }
    Ok(())
}

/// Accepts every proposal of the curation policy `policy` of `project`
/// that no person must review and nobody decided; the verdicts.
///
/// # Errors
/// As [`queue`] and [`decide`].
pub fn accept_routine(
    project: &Path,
    policy: &str,
    author: &str,
) -> Result<Vec<CurationDecision>, CurateError> {
    let queue = queue(project, policy, &[])?;
    queue
        .of(Group::Unreviewed)
        .filter_map(|e| e.proposal.as_ref().filter(|_| e.routing.is_empty()))
        .map(|p| decide(project, &p.id, &Verdict::Accept, author))
        .collect()
}
