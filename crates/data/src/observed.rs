// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A developer's recorded session as material to learn from: no task was set
//! and nobody graded it, so what it teaches is read from the session itself.
//!
//! * **Segments.** A compaction (a system step whose context management
//!   replaces or truncates the context) ends what the agent could see: after
//!   it the agent was given a summary, not the turns before. [`segments`]
//!   cuts a session there into conversations of their own, each renumbered
//!   from step 1 and tagged `extra.segment` with its place, the marker itself
//!   left out. An embedded subagent stays with the segment that refers to it.
//! * **Step judgements.** [`judge_steps`] labels every agent step that acted
//!   or answered: bad when one of its tool calls came back as an error
//!   (`extra.is_error` on the result), bad when the next thing a person said
//!   corrects it ([`splinter_core::correction::corrects`]; a harness notice,
//!   `extra.sven.origin` `notice`, is nobody's correction), good otherwise.
//!   These are heuristics of the weakest strength: they say what to leave out
//!   of imitation, not that the rest was right.
//! * **Counterfactuals.** A correction is worth most as what should have
//!   happened. [`counterfactuals`] writes each correction that worked as a
//!   conversation of its own: what came before the request as context, the
//!   request, and what the agent did once corrected, with neither the attempt
//!   the person refused nor their correction. Nobody verified a session, so
//!   "worked" is read from it: the agent acted after the correction, none of
//!   those tool calls failed, and the person did not correct again.
//! * **Sides.** [`side`] puts a session on the training, development or exam
//!   side by its project alone (a seeded hash of the project, so one project
//!   never straddles sides and an import never moves an earlier session), and
//!   by time: work started at or after the policy's exam date is exam
//!   material, work started at or after its development date (and before the
//!   exam date) development material, and work whose start is unknown is held
//!   out on the later side.

use atif::{StepOrigin, TraceStep, Trajectory};
use serde_json::{json, Value};
use sha2::{Digest as _, Sha256};
use splinter_core::annotation::Label;
use splinter_core::correction::corrects;

use crate::markers::is_compaction;

/// The conversations of `session`, one per stretch between compactions.
#[must_use]
pub fn segments(session: &Trajectory) -> Vec<Trajectory> {
    let mut stretches: Vec<Vec<TraceStep>> = vec![Vec::new()];
    for step in &session.steps {
        if is_compaction(step) {
            stretches.push(Vec::new());
        } else if let Some(current) = stretches.last_mut() {
            current.push(step.clone());
        }
    }
    stretches
        .into_iter()
        .filter(|steps| !steps.is_empty())
        .enumerate()
        .map(|(index, steps)| segment(session, index, steps))
        .collect()
}

/// Where the session's step `step_id` is in [`segments`]: the stretch's
/// index and the step's `step_id` there (stretches number their steps from
/// one). `None` for a compaction marker or a step the session does not hold.
#[must_use]
pub fn locate_step(session: &Trajectory, step_id: u64) -> Option<(usize, u64)> {
    let mut stretch = 0;
    let mut position = 0;
    for step in &session.steps {
        if is_compaction(step) {
            if position > 0 {
                stretch += 1;
                position = 0;
            }
            if step.step_id == step_id {
                return None;
            }
            continue;
        }
        position += 1;
        if step.step_id == step_id {
            return Some((stretch, position));
        }
    }
    None
}

fn segment(session: &Trajectory, index: usize, mut steps: Vec<TraceStep>) -> Trajectory {
    for (position, step) in steps.iter_mut().enumerate() {
        step.step_id = position as u64 + 1;
    }
    let referenced: Vec<&str> = steps
        .iter()
        .flat_map(|s| s.observation.iter().flat_map(|o| &o.results))
        .flat_map(|r| r.subagent_trajectory_ref.iter().flatten())
        .filter_map(|r| r.trajectory_id.as_deref())
        .collect();
    let mut part = session.clone();
    part.subagent_trajectories = session.subagent_trajectories.as_ref().and_then(|children| {
        let kept: Vec<Trajectory> = children
            .iter()
            .filter(|c| {
                c.trajectory_id
                    .as_deref()
                    .is_some_and(|id| referenced.contains(&id))
            })
            .cloned()
            .collect();
        (!kept.is_empty()).then_some(kept)
    });
    part.final_metrics = None;
    part.steps = steps;
    let mut extra = match session.extra.clone() {
        Some(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    extra.insert("segment".into(), json!(index));
    part.extra = Some(Value::Object(extra));
    part
}

/// Why a step was labelled as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// Nothing in the session speaks against it.
    Kept,
    /// One of its tool calls came back as an error.
    ToolFailed,
    /// The next thing a person said corrects it.
    Corrected,
}

/// The label of one agent step and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepJudgement {
    /// The ATIF `step_id`.
    pub step: u64,
    /// Good to imitate, or not.
    pub label: Label,
    /// What decided it.
    pub reason: Reason,
}

/// The label of every agent step of `session` that acted or answered.
#[must_use]
pub fn judge_steps(session: &Trajectory) -> Vec<StepJudgement> {
    let steps = &session.steps;
    let mut judged = Vec::new();
    for (position, step) in steps.iter().enumerate() {
        if step.source != StepOrigin::Agent || !acts(step) {
            continue;
        }
        let (label, reason) = if tool_failed(step) {
            (Label::Bad, Reason::ToolFailed)
        } else if next_person_corrects(&steps[position + 1..]) {
            (Label::Bad, Reason::Corrected)
        } else {
            (Label::Good, Reason::Kept)
        };
        judged.push(StepJudgement {
            step: step.step_id,
            label,
            reason,
        });
    }
    judged
}

fn acts(step: &TraceStep) -> bool {
    step.tool_calls.as_ref().is_some_and(|c| !c.is_empty())
        || step.message.as_text().is_some_and(|t| !t.trim().is_empty())
}

/// Whether one of `step`'s tool calls came back as an error (`extra.is_error`
/// on its result).
#[must_use]
pub fn tool_failed(step: &TraceStep) -> bool {
    step.observation.iter().flat_map(|o| &o.results).any(|r| {
        r.extra
            .as_ref()
            .and_then(|e| e.get("is_error"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    })
}

/// Whether the first user step after the agent's turn ends is a person
/// correcting it. Only the step directly after the turn counts: an agent step
/// in between means the agent carried on, and its later step is the one
/// answered.
fn next_person_corrects(after: &[TraceStep]) -> bool {
    let Some(next) = after.iter().find(|s| s.source != StepOrigin::System) else {
        return false;
    };
    next.source == StepOrigin::User
        && origin(next) != Some("notice")
        && next.message.as_text().is_some_and(corrects)
}

fn origin(step: &TraceStep) -> Option<&str> {
    step.extra
        .as_ref()
        .and_then(|e| e.pointer("/sven/origin"))
        .and_then(Value::as_str)
}

/// Whether `step` is a person speaking: a user step that is not a harness
/// notice (`extra.sven.origin` `notice`).
#[must_use]
pub fn is_person(step: &TraceStep) -> bool {
    step.source == StepOrigin::User && origin(step) != Some("notice")
}

fn is_correction(step: &TraceStep) -> bool {
    is_person(step) && step.message.as_text().is_some_and(corrects)
}

/// The corrections of `session` that worked, each as the conversation that
/// should have happened: the steps before the request the person's correction
/// answers, marked as copied context so they are never taught again, the
/// request, and the agent's steps after the correction up to the person's
/// next turn. The attempt the person refused and the correction itself are
/// left out. Each is renumbered from step 1 and tagged `extra.correction`
/// with the request's and the correction's own `step_id` in their stretch.
///
/// A correction counts only when it directly follows an agent step of the
/// same stretch between compactions ([`segments`]), the agent acted after it,
/// none of those tool calls failed, and the next thing the person said does
/// not correct again. Corrections that follow one another answer the same
/// request, so only the last of them is learned.
#[must_use]
pub fn counterfactuals(session: &Trajectory) -> Vec<Trajectory> {
    corrections(session)
        .into_iter()
        .map(|c| c.conversation)
        .collect()
}

/// A correction that worked.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    /// The conversation that should have happened ([`counterfactuals`]).
    pub conversation: Trajectory,
    /// What the person said to correct the agent. It is in no step of the
    /// conversation: it is kept for whoever states the reason of an action
    /// that followed it ([`state_reason`]).
    pub said: String,
}

/// The corrections of `session` that worked ([`counterfactuals`]), each with
/// what the person said.
#[must_use]
pub fn corrections(session: &Trajectory) -> Vec<Correction> {
    segments(session)
        .iter()
        .flat_map(|part| (0..part.steps.len()).filter_map(move |at| correction(part, at)))
        .collect()
}

fn correction(part: &Trajectory, at: usize) -> Option<Correction> {
    Some(Correction {
        conversation: counterfactual(part, at)?,
        said: part.steps[at].message.as_text()?.to_owned(),
    })
}

/// The steps of a counterfactual `conversation` a reason can be stated for:
/// the agent's tool calls that follow a result of an earlier step of the
/// corrected answer. The first action of the answer follows nothing the
/// agent saw there, and a step that only speaks already says what it says.
#[must_use]
pub fn decided_steps(conversation: &Trajectory) -> Vec<u64> {
    let mut saw_a_result = false;
    let mut decided = Vec::new();
    for step in conversation
        .steps
        .iter()
        .filter(|s| !s.is_excluded_from_sft() && s.source == StepOrigin::Agent)
    {
        let calls = step.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
        let silent = step.message.as_text().is_none_or(|t| t.trim().is_empty());
        if calls && silent && saw_a_result {
            decided.push(step.step_id);
        }
        saw_a_result |= step.observation.iter().any(|o| !o.results.is_empty());
    }
    decided
}

/// Why a stated reason was not taken ([`state_reason`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasonRefused {
    /// The step is not one of [`decided_steps`].
    NotADecidedStep,
    /// It says nothing.
    Empty,
    /// It is longer than [`REASON_WORDS`] words.
    TooLong,
    /// It leans on the person or on having been told.
    NamesTheCorrection,
    /// It holds an argument of the action it explains, word for word.
    RepeatsTheAction,
    /// What it says was seen is in no result before the step, word for
    /// word, or the request had already said it.
    NamesNothingSeen,
}

/// The most words a stated reason has.
pub const REASON_WORDS: usize = 60;
/// An argument of the action at least this long, found in a reason, is the
/// action repeated.
const REPEATED_ARGUMENT_CHARS: usize = 16;
/// Words that make a reason lean on the person instead of on what was seen.
const LEANS_ON_THE_PERSON: [&str; 10] = [
    "the user",
    "the person",
    "you said",
    "you told",
    "was told",
    "were told",
    "as instructed",
    "the instruction",
    "the correction",
    "corrected me",
];

/// A reason as it is given: what the agent saw that decides an action, and
/// the rule that then applies. The two are given apart and said in one form
/// ("I see SEEN, so RULE."): reasons that say the same kind of thing in
/// different shapes teach the shape, and a learner shown a few of them ties
/// the rule to the wording instead of to what was seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stated<'a> {
    /// What was seen, word for word as a result before the step shows it.
    pub seen: &'a str,
    /// The rule that then applies, in full.
    pub rule: &'a str,
}

/// Make `stated` the words of step `step` of a counterfactual
/// `conversation`, said before the agent acts. A person's correction often
/// says when a rule applies; the conversation that should have happened
/// leaves the correction out, so without these words the learner is shown
/// which action followed and never why, and learns the action without its
/// condition.
///
/// # Errors
/// The reason is refused and the conversation is unchanged
/// ([`ReasonRefused`]). What is seen is checked against the session; whether
/// the rule is the true one is not decided here.
pub fn state_reason(
    conversation: &mut Trajectory,
    step: u64,
    stated: &Stated<'_>,
) -> Result<(), ReasonRefused> {
    if !decided_steps(conversation).contains(&step) {
        return Err(ReasonRefused::NotADecidedStep);
    }
    let (seen, rule) = (stated.seen.trim(), stated.rule.trim().trim_end_matches('.'));
    if rule.is_empty() {
        return Err(ReasonRefused::Empty);
    }
    if !was_seen_before(conversation, step, seen) {
        return Err(ReasonRefused::NamesNothingSeen);
    }
    let reason = format!("I see {seen}, so {rule}.");
    if reason.split_whitespace().count() > REASON_WORDS {
        return Err(ReasonRefused::TooLong);
    }
    let lowered = rule.to_lowercase();
    if LEANS_ON_THE_PERSON.iter().any(|w| lowered.contains(w)) {
        return Err(ReasonRefused::NamesTheCorrection);
    }
    let Some(target) = conversation.steps.iter_mut().find(|s| s.step_id == step) else {
        return Err(ReasonRefused::NotADecidedStep);
    };
    let repeats = target.tool_calls.iter().flatten().any(|call| {
        let mut texts = Vec::new();
        strings(&call.arguments, &mut texts);
        texts
            .iter()
            .any(|t| t.len() >= REPEATED_ARGUMENT_CHARS && rule.contains(t.as_str()))
    });
    if repeats {
        return Err(ReasonRefused::RepeatsTheAction);
    }
    target.message = reason.into();
    Ok(())
}

/// Whether `seen` is in a result the agent saw before `step` in the
/// corrected answer of `conversation`, word for word, and is not something
/// its request had already said: what an action can be decided by.
fn was_seen_before(conversation: &Trajectory, step: u64, seen: &str) -> bool {
    if seen.is_empty() {
        return false;
    }
    let answer = || {
        conversation
            .steps
            .iter()
            .filter(|s| !s.is_excluded_from_sft())
    };
    let requested = answer()
        .filter(|s| s.source == StepOrigin::User)
        .filter_map(|s| s.message.as_text())
        .any(|text| text.contains(seen));
    let shown = answer()
        .take_while(|s| s.step_id != step)
        .flat_map(|s| s.observation.iter().flat_map(|o| &o.results))
        .filter_map(|r| r.content.as_ref().and_then(|c| c.as_text()))
        .any(|text| text.contains(seen));
    shown && !requested
}

/// Every string in `value`.
fn strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Array(items) => items.iter().for_each(|v| strings(v, out)),
        Value::Object(map) => map.values().for_each(|v| strings(v, out)),
        _ => {}
    }
}

/// The counterfactual of the correction at position `at` of `part`, if it is
/// one that worked.
fn counterfactual(part: &Trajectory, at: usize) -> Option<Trajectory> {
    let steps = &part.steps;
    let correction = &steps[at];
    let follows_agent = steps[..at]
        .iter()
        .rev()
        .find(|s| s.source != StepOrigin::System)
        .is_some_and(|s| s.source == StepOrigin::Agent);
    if !is_correction(correction) || !follows_agent {
        return None;
    }
    // The request is the last thing the person said before it that was not
    // itself a correction of the same work.
    let request = steps[..at]
        .iter()
        .rposition(|s| is_person(s) && !is_correction(s))?;
    let end = steps[at + 1..]
        .iter()
        .position(is_person)
        .map_or(steps.len(), |offset| at + 1 + offset);
    let answer: Vec<&TraceStep> = steps[at + 1..end]
        .iter()
        .filter(|s| s.source == StepOrigin::Agent && acts(s))
        .collect();
    let corrected_again = steps.get(end).is_some_and(is_correction);
    if answer.is_empty() || answer.iter().any(|s| tool_failed(s)) || corrected_again {
        return None;
    }
    let mut kept: Vec<TraceStep> = steps[..request]
        .iter()
        .cloned()
        .map(|mut step| {
            step.is_copied_context = Some(true);
            step
        })
        .collect();
    kept.push(steps[request].clone());
    kept.extend(answer.into_iter().cloned());
    for (position, step) in kept.iter_mut().enumerate() {
        step.step_id = position as u64 + 1;
    }
    let mut out = part.clone();
    out.final_metrics = None;
    out.steps = kept;
    let mut extra = match part.extra.clone() {
        Some(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    extra.remove("segment");
    extra.insert(
        "correction".into(),
        json!({ "request": steps[request].step_id, "corrected_by": correction.step_id }),
    );
    out.extra = Some(Value::Object(extra));
    Some(out)
}

/// The side of the evaluation a session is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Learned from.
    Train,
    /// Measured during development; never learned from.
    Development,
    /// Examined only; never learned from or looked at during development.
    Exam,
}

/// How sessions are put on sides. There is no default seed: the assignment
/// is part of the evidence, so the caller chooses its seed and records it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SidePolicy {
    /// Seed of the project hash.
    pub seed: u64,
    /// Share of projects, in percent, on the development side.
    pub development_percent: u8,
    /// Share of projects, in percent, on the exam side.
    pub exam_percent: u8,
    /// Work started at or after this UTC time (RFC 3339), and before
    /// [`SidePolicy::exam_from`], is development material.
    pub development_from: Option<String>,
    /// Work started at or after this UTC time (RFC 3339) is exam material.
    pub exam_from: Option<String>,
}

/// The side of a session of `project` that started at `started` (RFC 3339).
#[must_use]
pub fn side(project: &str, started: Option<&str>, policy: &SidePolicy) -> Side {
    if !starts_before(started, policy.exam_from.as_deref()) {
        return Side::Exam;
    }
    if !starts_before(started, policy.development_from.as_deref()) {
        return Side::Development;
    }
    let mut hash = Sha256::new();
    hash.update(policy.seed.to_le_bytes());
    hash.update(project.as_bytes());
    let digest = hash.finalize();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    let bucket = u64::from_le_bytes(head) % 100;
    let exam = u64::from(policy.exam_percent);
    let development = u64::from(policy.development_percent);
    if bucket < exam {
        Side::Exam
    } else if bucket < exam + development {
        Side::Development
    } else {
        Side::Train
    }
}

/// Whether work that started at `started` started before `from`: always when
/// there is no `from`, never when either time cannot be read (work that cannot
/// be shown to come first is held out).
fn starts_before(started: Option<&str>, from: Option<&str>) -> bool {
    let Some(from) = from else {
        return true;
    };
    match (started.and_then(utc_key), utc_key(from)) {
        (Some(start), Some(from)) => start < from,
        _ => false,
    }
}

/// A UTC RFC 3339 time as a key that orders like the time: the seconds part
/// and the fraction padded to nanoseconds. A time not in UTC, or not RFC 3339,
/// has no key.
fn utc_key(time: &str) -> Option<String> {
    let body = time
        .strip_suffix('Z')
        .or_else(|| time.strip_suffix("+00:00"))?;
    let (seconds, fraction) = body.split_once('.').unwrap_or((body, ""));
    let shape_ok = seconds.len() == 19
        && seconds.bytes().enumerate().all(|(i, b)| match i {
            4 | 7 => b == b'-',
            10 => b == b'T',
            13 | 16 => b == b':',
            _ => b.is_ascii_digit(),
        });
    if !shape_ok || fraction.len() > 9 || !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(format!("{seconds}.{fraction:0<9}"))
}

/// The task kind of an observed session's experiences.
pub const TASK_KIND: &str = "observed-session";

/// The producer of the step labels an observed experience carries.
pub const LABEL_PRODUCER: &str = "observed-session";

/// The project a session worked in: the working directory its recorder
/// (`extra.sven.working_directory`) or an importer
/// (`extra.import.working_directory`) wrote, or `unknown`, one group for every
/// session that names none.
#[must_use]
pub fn project(session: &Trajectory) -> String {
    let extra = session.extra.as_ref();
    ["/import/working_directory", "/sven/working_directory"]
        .iter()
        .find_map(|pointer| {
            extra
                .and_then(|e| e.pointer(pointer))
                .and_then(Value::as_str)
        })
        .filter(|p| !p.is_empty())
        .unwrap_or("unknown")
        .to_string()
}

/// When a session started: `extra.sven.created_at`, else its first step's time.
#[must_use]
pub fn started(session: &Trajectory) -> Option<String> {
    session
        .extra
        .as_ref()
        .and_then(|e| e.pointer("/sven/created_at"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| session.steps.iter().find_map(|s| s.timestamp.clone()))
}

/// One stretch of a session as an experience, with its step labels.
#[derive(Clone, Debug)]
pub struct ObservedExperience {
    /// The stretch's place among the session's stretches.
    pub segment: usize,
    /// The observed task.
    pub task: splinter_core::experience::Task,
    /// The experience of the observed task.
    pub experience: splinter_core::experience::Experience,
    /// Its step labels, by [`LABEL_PRODUCER`].
    pub labels: Vec<splinter_core::annotation::Annotation>,
}

/// The experiences of `session`: one per stretch between compactions, of an
/// observed task in the session's [`project`] whose instruction is the
/// stretch's first user turn, stamped with the stretch's own start so the
/// same session always gives the same experiences. A stretch with no user
/// turn has no instruction and is left out; how many were is the second value.
///
/// # Errors
///
/// [`splinter_core::experience::ExperienceError`] when a stretch is not a
/// valid experience.
pub fn experiences(
    session: &Trajectory,
) -> Result<(Vec<ObservedExperience>, usize), splinter_core::experience::ExperienceError> {
    use splinter_core::annotation::{Annotation, AnnotationBody, Producer};
    use splinter_core::clock::FixedClock;
    use splinter_core::experience::{Environment, Experience, Provenance, Task};

    let project = project(session);
    let started = started(session);
    let mut found = Vec::new();
    let mut without_instruction = 0;
    for (segment, part) in segments(session).into_iter().enumerate() {
        let Some(instruction) = first_user_text(&part) else {
            without_instruction += 1;
            continue;
        };
        let at = part
            .steps
            .iter()
            .find_map(|s| s.timestamp.clone())
            .or_else(|| started.clone())
            .unwrap_or_default();
        let environment = Environment::new(Environment::OBSERVED, json!({ "project": project }));
        let task = Task::new(TASK_KIND, Vec::new(), environment, instruction, Vec::new())?;
        let solver = part
            .agent
            .model_name
            .clone()
            .unwrap_or_else(|| part.agent.name.clone());
        let judged = judge_steps(&part);
        let experience = Experience::new(
            task.clone(),
            part,
            None,
            Provenance::new(solver, &FixedClock::new(at)),
        )?;
        let id = experience.id()?;
        let labels = judged
            .into_iter()
            .map(|j| Annotation {
                experience: id.clone(),
                producer: Producer {
                    name: LABEL_PRODUCER.into(),
                    version: "1".into(),
                },
                body: AnnotationBody::StepLabel {
                    step: j.step,
                    label: j.label,
                    evidence: json!({ "reason": j.reason }),
                },
            })
            .collect();
        found.push(ObservedExperience {
            segment,
            task,
            experience,
            labels,
        });
    }
    Ok((found, without_instruction))
}

fn first_user_text(part: &Trajectory) -> Option<String> {
    part.steps
        .iter()
        .find(|s| s.source == StepOrigin::User)
        .and_then(|s| s.message.as_text())
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
}
