// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Counterfactual trajectories: a recorded trajectory transformed at a
//! branch point into a derived trajectory that is continued and verified by
//! running it, the original kept as it was.
//!
//! A counterfactual is a [`DerivedTrajectory`] that carries a
//! [`Counterfactual`]: the [`Transformation`] made, the branch point (the
//! last recorded step it keeps, when it cuts the rest), the turn the
//! continuation adds (when it adds one), why, and the proposal it applies
//! (when a model proposed it). Its trajectory is what the continuation is
//! given: the kept steps, changed as the transformation says; whatever
//! follows is the agent's to do again, in the task's environment restored by
//! running the kept steps' tool calls once more.
//!
//! | Transformation | Kept | Changed | Continuation |
//! |---|---|---|---|
//! | `branch` (at) | through `at` | nothing | from `at` |
//! | `correct-action` (at, message) | through `at` | `at` replaced by the message | after the corrected action runs |
//! | `replace-tool-call` (at, calls) | through `at` | `at`'s calls replaced | after the new calls run |
//! | `remove-redundant` (steps) | every step | the actions omitted | after the last kept action |
//! | `remove-instructions` (steps) | every step | the user turns removed (never the request) | after the last kept action |
//! | `alternative-solution` | the request | nothing | the whole solution again |
//! | `inject-fault` (at, failure) | through `at` | `at`'s calls are not run again: each result is the failure | after the failed results |
//! | `shorten` (from, to) | every step | the actions from `from` to `to` omitted | after the last kept action |
//! | `generate-correction` (at) | before `at` | nothing | after a teacher's guidance (a fork correction) |
//!
//! A written call carries no result until it runs: the replay runs it and
//! records what it returned. Every counterfactual needs a run before it is
//! evidence of anything: its continuation exists only there. A successful
//! original says nothing about it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::derived::{holds_message, DerivedTrajectory, SourceTrial};
use super::transformation::Transformation;
pub use super::transformation::DEFAULT_FAILURE;
use super::{Disposition, Edit, NewCall, NewMessage, Refinement};
use splinter_core::factory::execution::PinnedResult;

/// The result a written call carries until the run replays it.
pub const UNRUN_RESULT: &str = "(not run yet: the replay runs this call and records its result)";
/// What makes a derived trajectory a counterfactual.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counterfactual {
    /// The transformation made.
    pub transformation: Transformation,
    /// The last recorded step kept when the rest is cut; none when every
    /// step is kept.
    pub branch_point: Option<u64>,
    /// The user turn the continuation adds after the kept steps.
    pub turn: Option<String>,
    /// The kept calls the continuation does not run again, each given the
    /// result it names (an injected fault is the call's failed result).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned: Vec<PinnedResult>,
    /// Why, in the words of whoever chose it.
    pub reason: String,
    /// The proposal it applies, when a model proposed it.
    pub proposal: Option<Digest>,
}

/// A transformation laid out over a trajectory.
struct Laid {
    refinement: Refinement,
    removed: BTreeSet<u64>,
    branch_point: Option<u64>,
    turn: Option<String>,
    pinned: Vec<PinnedResult>,
}

fn step_of(original: &atif::Trajectory, id: u64) -> Result<&atif::TraceStep, String> {
    original
        .steps
        .iter()
        .find(|s| s.step_id == id)
        .ok_or_else(|| format!("the trajectory has no step {id}"))
}

/// The action of step `id`: an agent step that says or calls something.
fn action_of(original: &atif::Trajectory, id: u64) -> Result<&atif::TraceStep, String> {
    let step = step_of(original, id)?;
    if step.source == atif::StepOrigin::Agent && holds_message(step) {
        Ok(step)
    } else {
        Err(format!(
            "step {id} is not an agent's action (a step that says or calls something)"
        ))
    }
}

/// The step recorded before step `id`.
fn before(original: &atif::Trajectory, id: u64) -> Result<u64, String> {
    let at = original
        .steps
        .iter()
        .position(|s| s.step_id == id)
        .ok_or_else(|| format!("the trajectory has no step {id}"))?;
    at.checked_sub(1)
        .map(|p| original.steps[p].step_id)
        .ok_or_else(|| format!("step {id} is the first: nothing comes before it to keep"))
}

/// The calls a written action makes, each with [`UNRUN_RESULT`] until the
/// replay runs it.
fn unrun(calls: &[NewCall]) -> Vec<NewCall> {
    calls
        .iter()
        .map(|c| NewCall {
            result: Some(UNRUN_RESULT.into()),
            ..c.clone()
        })
        .collect()
}

fn text_of(step: &atif::TraceStep) -> String {
    step.message.as_text().unwrap_or_default().to_owned()
}

fn lay(original: &atif::Trajectory, transformation: &Transformation) -> Result<Laid, String> {
    let mut laid = Laid {
        refinement: Refinement::default(),
        removed: BTreeSet::new(),
        branch_point: None,
        turn: None,
        pinned: Vec::new(),
    };
    let omit = |steps: &[u64]| -> Result<BTreeMap<u64, Disposition>, String> {
        steps
            .iter()
            .map(|s| action_of(original, *s).map(|_| (*s, Disposition::Omit)))
            .collect()
    };
    match transformation {
        Transformation::Branch { at } => {
            step_of(original, *at)?;
            laid.branch_point = Some(*at);
        }
        Transformation::CorrectAction { at, message } => {
            action_of(original, *at)?;
            if message.role != "assistant" || message.tool_calls.is_empty() {
                return Err(
                    "a corrected action is an assistant message that calls a tool: a reply that \
                     calls none ends the attempt, so nothing would run after it"
                        .into(),
                );
            }
            laid.refinement.edits.push(Edit::Replace {
                step: *at,
                message: NewMessage {
                    tool_calls: unrun(&message.tool_calls),
                    ..message.clone()
                },
            });
            laid.branch_point = Some(*at);
        }
        Transformation::ReplaceToolCall { at, calls } => {
            let step = action_of(original, *at)?;
            if step.tool_calls.as_ref().is_none_or(Vec::is_empty) {
                return Err(format!("step {at} calls no tool to replace"));
            }
            if calls.is_empty() {
                return Err("name the calls that take the recorded ones' place".into());
            }
            laid.refinement.edits.push(Edit::Replace {
                step: *at,
                message: NewMessage {
                    role: "assistant".into(),
                    content: text_of(step),
                    tool_calls: unrun(calls),
                },
            });
            laid.branch_point = Some(*at);
        }
        Transformation::RemoveRedundant { steps } => {
            if steps.is_empty() {
                return Err("name the actions to remove".into());
            }
            laid.refinement.dispositions = omit(steps)?;
        }
        Transformation::RemoveInstructions { steps } => {
            let request = original
                .steps
                .iter()
                .find(|s| s.source == atif::StepOrigin::User)
                .map(|s| s.step_id);
            if steps.is_empty() {
                return Err("name the user turns to remove".into());
            }
            for id in steps {
                let step = step_of(original, *id)?;
                if step.source != atif::StepOrigin::User {
                    return Err(format!("step {id} is not a user turn"));
                }
                if Some(*id) == request {
                    return Err(format!(
                        "step {id} is the task's request: without it there is no task"
                    ));
                }
                laid.removed.insert(*id);
            }
        }
        Transformation::AlternativeSolution => {
            let first_action = original
                .steps
                .iter()
                .position(|s| s.source == atif::StepOrigin::Agent && holds_message(s))
                .unwrap_or(original.steps.len());
            let request = original.steps[..first_action]
                .iter()
                .rev()
                .find(|s| s.source == atif::StepOrigin::User)
                .ok_or("the trajectory has no request before its first action")?;
            laid.branch_point = Some(request.step_id);
        }
        Transformation::InjectFault { at, failure } => {
            let step = action_of(original, *at)?;
            let calls = step.tool_calls.as_deref().unwrap_or_default();
            if calls.is_empty() {
                return Err(format!("step {at} calls no tool to fail"));
            }
            if failure.trim().is_empty() {
                return Err("say what the failure says".into());
            }
            // The action is kept with the results it recorded, and its calls
            // are not run again: each is given the fault as its result.
            let recorded: BTreeSet<&str> = original
                .steps
                .iter()
                .filter_map(|s| s.observation.as_ref())
                .flat_map(|o| o.results.iter())
                .filter_map(|r| r.source_call_id.as_deref())
                .collect();
            for call in calls {
                if !recorded.contains(call.tool_call_id.as_str()) {
                    return Err(format!(
                        "the call {} of step {at} recorded no result for the fault to replace",
                        call.tool_call_id
                    ));
                }
                laid.pinned.push(PinnedResult {
                    call_id: call.tool_call_id.clone(),
                    content: failure.trim().to_owned(),
                    is_error: true,
                });
            }
            laid.branch_point = Some(*at);
        }
        Transformation::Shorten { from, to } => {
            let span: Vec<u64> = original
                .steps
                .iter()
                .filter(|s| (*from..=*to).contains(&s.step_id))
                .filter(|s| s.source == atif::StepOrigin::Agent && holds_message(s))
                .map(|s| s.step_id)
                .collect();
            step_of(original, *from)?;
            step_of(original, *to)?;
            if span.is_empty() {
                return Err(format!("steps {from} to {to} hold no action to omit"));
            }
            laid.refinement.dispositions = omit(&span)?;
        }
        Transformation::GenerateCorrection { at } => {
            action_of(original, *at)?;
            laid.branch_point = Some(before(original, *at)?);
        }
    }
    Ok(laid)
}

/// `derived` cut after the recorded step `point`: the steps up to it, and
/// the steps right after that only answer calls of the kept ones (a call
/// is never parted from its result).
fn cut(derived: &mut DerivedTrajectory, point: u64) {
    let steps = &derived.trajectory.steps;
    let mut n = derived
        .steps_from
        .iter()
        .take_while(|from| from.is_none_or(|s| s <= point))
        .count();
    let calls: BTreeSet<&str> = steps[..n]
        .iter()
        .flat_map(|s| s.tool_calls.iter().flatten())
        .map(|c| c.tool_call_id.as_str())
        .collect();
    while let Some(step) = steps.get(n) {
        let answers_kept = step.source == atif::StepOrigin::Agent
            && !holds_message(step)
            && step.observation.as_ref().is_some_and(|o| {
                o.results.iter().all(|r| {
                    r.source_call_id
                        .as_deref()
                        .is_some_and(|id| calls.contains(id))
                })
            });
        if !answers_kept {
            break;
        }
        n += 1;
    }
    derived.trajectory.steps.truncate(n);
    derived.steps_from.truncate(n);
}

/// The results `pinned` names written into `trajectory` as the continuation
/// reads them (an error as `error: TEXT`, as sven renders a failed result),
/// each marked `extra.sven.pinned` as sven's own trace marks one.
fn pin(trajectory: &mut atif::Trajectory, pinned: &[PinnedResult]) {
    for entry in trajectory
        .steps
        .iter_mut()
        .filter_map(|s| s.observation.as_mut())
        .flat_map(|o| o.results.iter_mut())
    {
        let Some(pin) = pinned
            .iter()
            .find(|p| entry.source_call_id.as_deref() == Some(p.call_id.as_str()))
        else {
            continue;
        };
        let text = if pin.is_error {
            format!("error: {}", pin.content)
        } else {
            pin.content.clone()
        };
        entry.content = Some(text.into());
        entry.extra = Some(serde_json::json!({ "sven": { "pinned": true } }));
    }
}

/// What the continuation is given of `trajectory`: its steps through its
/// last one a model turn can follow.
///
/// # Errors
/// No step of it can be continued (it holds no request and no action).
pub fn continued(trajectory: &atif::Trajectory) -> Result<atif::Trajectory, String> {
    let last = trajectory
        .steps
        .iter()
        .map(|s| s.step_id)
        .max()
        .unwrap_or(0);
    (0..=last)
        .rev()
        .find_map(|step| splinter_agent::fork_at::kept_prefix(trajectory, step).ok())
        .ok_or_else(|| "no step of it can be continued".to_owned())
}

impl DerivedTrajectory {
    /// The counterfactual `transformation` makes of `original`, the trace
    /// of `source`, for `reason` (applying `proposal` when a model proposed
    /// it).
    ///
    /// # Errors
    /// Every reason the transformation cannot apply to the trajectory: a
    /// step it does not hold or of the wrong kind, a written action that
    /// calls nothing, a request removed, a branch point after which no turn
    /// can follow (a reply that called no tool ends the attempt there), an
    /// empty reason.
    pub fn counterfactual(
        source: SourceTrial,
        transformation: Transformation,
        reason: &str,
        proposal: Option<Digest>,
        original: &atif::Trajectory,
    ) -> Result<Self, Vec<String>> {
        if reason.trim().is_empty() {
            return Err(vec!["say why: the reason is recorded with it".into()]);
        }
        let laid = lay(original, &transformation).map_err(|e| vec![e])?;
        let mut view = original.clone();
        view.steps.retain(|s| !laid.removed.contains(&s.step_id));
        let mut derived = Self::make(source, None, laid.refinement, &view)?;
        if let Some(point) = laid.branch_point {
            cut(&mut derived, point);
        }
        if let Err(why) = continued(&derived.trajectory) {
            return Err(vec![format!(
                "after the {} nothing can be continued: {why}",
                transformation.kind()
            )]);
        }
        // A step that only answers earlier calls says nothing of its own.
        let kept_last = derived
            .trajectory
            .steps
            .iter()
            .rfind(|s| s.source != atif::StepOrigin::Agent || holds_message(s));
        let ends_in_reply = kept_last.is_some_and(|s| {
            s.source == atif::StepOrigin::Agent && s.tool_calls.as_ref().is_none_or(Vec::is_empty)
        });
        if laid.branch_point.is_some() && ends_in_reply && laid.turn.is_none() {
            return Err(vec![format!(
                "step {} is a reply that called no tool: the attempt ended there, so there is \
                 no turn to continue after it",
                laid.branch_point.unwrap_or_default()
            )]);
        }
        pin(&mut derived.trajectory, &laid.pinned);
        derived.counterfactual = Some(Counterfactual {
            transformation,
            branch_point: laid.branch_point,
            turn: laid.turn,
            pinned: laid.pinned,
            reason: reason.trim().to_owned(),
            proposal,
        });
        Ok(derived)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refine::TransformationKind;

    fn action(id: u64, call: &str, text: &str) -> [atif::TraceStep; 2] {
        let mut step = atif::TraceStep::new(id, atif::StepOrigin::Agent, text);
        step.tool_calls = Some(vec![atif::ToolInvocation::new(call, "shell")
            .with_arguments(serde_json::json!({ "cmd": format!("run {call}") }))]);
        let mut result = atif::TraceStep::new(id + 1, atif::StepOrigin::Agent, "");
        result.observation = Some(atif::StepObservation::single(
            atif::ObservationEntry::for_call(call, "ok"),
        ));
        [step, result]
    }

    /// A request, three actions (steps 2, 4, 6, each answered in the next
    /// step), a user turn (8), a final reply (9).
    fn trajectory() -> atif::Trajectory {
        let mut t = atif::Trajectory::new("ATIF-v1.7", atif::AgentProfile::new("sven", "1"));
        t.steps
            .push(atif::TraceStep::new(1, atif::StepOrigin::User, "Do it."));
        for (id, call) in [(2, "a"), (4, "b"), (6, "c")] {
            t.steps.extend(action(id, call, &format!("step {id}")));
        }
        t.steps
            .push(atif::TraceStep::new(8, atif::StepOrigin::User, "Hurry."));
        t.steps
            .push(atif::TraceStep::new(9, atif::StepOrigin::Agent, "Done."));
        t
    }

    fn source() -> SourceTrial {
        SourceTrial {
            run: "runs/r".into(),
            stage: "local".into(),
            slot: "local/t/0".into(),
            task: "t".into(),
            trace: Digest::of(b"t"),
        }
    }

    fn derive(t: Transformation) -> Result<DerivedTrajectory, Vec<String>> {
        DerivedTrajectory::counterfactual(source(), t, "spec", None, &trajectory())
    }

    fn kept(t: Transformation) -> Vec<Option<u64>> {
        derive(t).unwrap().steps_from
    }

    #[test]
    fn each_transformation_keeps_what_its_table_says() {
        assert_eq!(
            kept(Transformation::Branch { at: 4 }),
            [Some(1), Some(2), Some(3), Some(4), Some(5)],
            "a kept call keeps the step that answers it"
        );
        assert_eq!(kept(Transformation::AlternativeSolution), [Some(1)]);
        let corrected = derive(Transformation::CorrectAction {
            at: 4,
            message: NewMessage {
                role: "assistant".into(),
                content: "the right step".into(),
                tool_calls: vec![NewCall {
                    name: "shell".into(),
                    arguments: serde_json::json!({ "cmd": "fix" }),
                    result: None,
                }],
            },
        })
        .unwrap();
        assert_eq!(corrected.steps_from, [Some(1), Some(2), Some(3), Some(4)]);
        let last = corrected.trajectory.steps.last().unwrap();
        assert_eq!(last.message.as_text(), Some("the right step"));
        let results = &last.observation.as_ref().unwrap().results;
        assert_eq!(
            results[0].content.as_ref().and_then(|c| c.as_text()),
            Some(UNRUN_RESULT),
            "a written call carries no result until it runs"
        );
        assert_eq!(
            kept(Transformation::RemoveRedundant { steps: vec![4] }),
            [
                Some(1),
                Some(2),
                Some(3),
                Some(6),
                Some(7),
                Some(8),
                Some(9)
            ]
        );
        assert_eq!(
            kept(Transformation::Shorten { from: 2, to: 4 }),
            [Some(1), Some(6), Some(7), Some(8), Some(9)]
        );
        assert_eq!(
            kept(Transformation::RemoveInstructions { steps: vec![8] }),
            [
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(7),
                Some(9)
            ]
        );
        let fault = derive(Transformation::InjectFault {
            at: 4,
            failure: "disk full".into(),
        })
        .unwrap();
        // The faulted action is kept with its results, and its calls are
        // pinned: the agent reads the fault as the tool's own result.
        assert_eq!(
            fault.steps_from,
            [Some(1), Some(2), Some(3), Some(4), Some(5)]
        );
        let made = fault.counterfactual.as_ref().unwrap();
        assert_eq!(made.branch_point, Some(4));
        assert_eq!(made.turn, None);
        assert_eq!(
            made.pinned,
            [PinnedResult {
                call_id: "b".into(),
                content: "disk full".into(),
                is_error: true
            }]
        );
        let answered = fault.trajectory.steps[4].observation.as_ref().unwrap();
        assert_eq!(
            answered.results[0].content.as_ref().unwrap().as_text(),
            Some("error: disk full")
        );
        assert_eq!(
            answered.results[0].extra,
            Some(serde_json::json!({ "sven": { "pinned": true } }))
        );
        let generated = derive(Transformation::GenerateCorrection { at: 4 }).unwrap();
        assert_eq!(
            generated.counterfactual.unwrap().branch_point,
            Some(3),
            "the teacher's correction follows the step before the failed one"
        );
    }

    #[test]
    fn what_a_transformation_cannot_do_is_refused() {
        // The request, a reply that ended the attempt, a result-only step,
        // a step that is not there.
        assert!(derive(Transformation::RemoveInstructions { steps: vec![1] }).is_err());
        assert!(derive(Transformation::Branch { at: 9 }).is_err());
        assert!(derive(Transformation::RemoveRedundant { steps: vec![3] }).is_err());
        assert!(derive(Transformation::Branch { at: 99 }).is_err());
        assert!(derive(Transformation::GenerateCorrection { at: 8 }).is_err());
        assert!(DerivedTrajectory::counterfactual(
            source(),
            Transformation::Branch { at: 2 },
            " ",
            None,
            &trajectory()
        )
        .is_err());
        assert!(TransformationKind::CorrectAction.at(&[2]).is_err());
        assert!(TransformationKind::Branch.at(&[]).is_err());
        assert_eq!(
            TransformationKind::Shorten.at(&[6, 2]).unwrap(),
            Transformation::Shorten { from: 2, to: 6 }
        );
    }

    #[test]
    fn a_counterfactual_is_its_own_object_and_names_its_source() {
        let derived = derive(Transformation::Branch { at: 2 }).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let id = derived.store(dir.path()).unwrap();
        let read = DerivedTrajectory::load(dir.path(), &id).unwrap();
        assert_eq!(read.source, source());
        assert_eq!(
            read.counterfactual.unwrap().transformation,
            Transformation::Branch { at: 2 }
        );
        for kind in TransformationKind::ALL {
            assert_eq!(kind.as_str().parse::<TransformationKind>(), Ok(kind));
        }
    }
}
