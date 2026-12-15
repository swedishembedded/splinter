// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! What the conversation viewer does to refine a trajectory: messages
//! marked one at a time, as a range, or by the mouse; the marked messages
//! (else the selected one) set to a disposition or noted, with a reason
//! typed first; the last disposition undone before a commit by appending
//! the reverse marking; a message replaced or added in the editor; the
//! dispositions committed; revisions compared; the committed derived
//! trajectory replayed. Each action leaves as an [`Effect::Control`]
//! request the SDK performs and may refuse with its reason.

use std::time::Instant;

use super::{normal, NOTICE_FOR};
use crate::bindings::RefineCmd;
use crate::control::{AnnotateAsk, NoteAsk, Request, Revisions};
use crate::document::DocumentKind;
use crate::ids::{Pane, RowId};
use crate::model::{Marking, MessageId, Refinement, Role, Step, TrialKey};
use crate::project::refinement::step_id;
use crate::state::{Mode, Reason, ReasonFor, State};
use crate::value::Slot;
use crate::{Effect, Model};

/// The trial on screen and its refinement, once read.
fn current<'m>(state: &State, model: &'m Model) -> Option<(TrialKey, Option<&'m Refinement>)> {
    let trial = state.location.trial.clone()?;
    let refinement = model.refinements.get(&trial).and_then(Slot::value);
    Some((trial, refinement))
}

/// The selected step of the conversation.
fn selected_step<'m>(state: &State, model: &'m Model) -> Option<&'m Step> {
    let Some(RowId::Step(index)) = state.pane(Pane::Conversation).selected else {
        return None;
    };
    let trial = state.location.trial.as_ref()?;
    model.conversations.get(trial)?.steps.get(index)
}

/// The message of the step at `index` of the conversation on screen.
fn message_at(state: &State, model: &Model, index: usize) -> Option<MessageId> {
    let (trial, refinement) = current(state, model)?;
    let step = model.conversations.get(&trial)?.steps.get(index)?;
    refinement?.message(step_id(step)?).ok()
}

fn say(state: &mut State, text: impl Into<String>, now: Instant) {
    state.notify(text, false, now + NOTICE_FOR);
}

/// Marks or unmarks the selected message.
pub(super) fn mark(state: &mut State, model: &Model, now: Instant) {
    let Some(RowId::Step(index)) = state.pane(Pane::Conversation).selected else {
        return;
    };
    match message_at(state, model, index) {
        Some(id) => {
            if !state.marked_messages.remove(&id) {
                state.marked_messages.insert(id);
            }
        }
        None => say(state, "the trajectory's messages are still being read", now),
    }
}

/// Marks every message from the selected one to the step at `index`, and
/// selects it: a range, as shift and a click make it.
pub(super) fn mark_range(state: &mut State, model: &Model, index: usize, now: Instant) {
    let from = match state.pane(Pane::Conversation).selected {
        Some(RowId::Step(at)) => at,
        _ => index,
    };
    let (low, high) = (from.min(index), from.max(index));
    for at in low..=high {
        match message_at(state, model, at) {
            Some(id) => {
                state.marked_messages.insert(id);
            }
            None => return say(state, "the trajectory's messages are still being read", now),
        }
    }
    state.pane_mut(Pane::Conversation).selected = Some(RowId::Step(index));
}

/// Marks or unmarks the message of the step at `index` and selects it, as
/// ctrl and a click do.
pub(super) fn toggle_at(state: &mut State, model: &Model, index: usize, now: Instant) {
    state.pane_mut(Pane::Conversation).selected = Some(RowId::Step(index));
    mark(state, model, now);
}

/// The messages an action applies to: the marked messages of the trial on
/// screen, else the selected one.
fn chosen(state: &State, model: &Model) -> Option<(TrialKey, Vec<MessageId>)> {
    let (trial, refinement) = current(state, model)?;
    let refinement = refinement?;
    let marked: Vec<MessageId> = state
        .marked_messages
        .iter()
        .filter(|m| m.trace.to_string() == refinement.trace)
        .cloned()
        .collect();
    if !marked.is_empty() {
        return Some((trial, marked));
    }
    let step = selected_step(state, model)?;
    Some((trial, vec![refinement.message(step_id(step)?).ok()?]))
}

/// The command line that does what `cmd` does, for a read-only session.
fn command_of(cmd: RefineCmd) -> &'static str {
    match cmd {
        RefineCmd::Note => "splinter trajectories note",
        RefineCmd::Commit | RefineCmd::ReplaceMessage | RefineCmd::AddMessage => {
            "splinter trajectories commit"
        }
        RefineCmd::Replay => "splinter trajectories replay",
        RefineCmd::Branch => "splinter trajectories branch",
        RefineCmd::GenerateCorrection => "splinter trajectories correct",
        _ => "splinter trajectories annotate",
    }
}

/// Performs the refinement command `cmd` on the conversation on screen.
pub(super) fn run(
    state: &mut State,
    model: &Model,
    cmd: RefineCmd,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if state.focus != Pane::Conversation || state.location.trial.is_none() {
        return say(
            state,
            "refining acts on a trial's messages in the conversation viewer (3)",
            now,
        );
    }
    let reads = matches!(
        cmd,
        RefineCmd::ToggleProjection | RefineCmd::CompareRevisions
    );
    if state.read_only && !reads && !matches!(cmd, RefineCmd::ExtendDown | RefineCmd::ExtendUp) {
        return say(
            state,
            format!("read-only session; `{}` does it", command_of(cmd)),
            now,
        );
    }
    match cmd {
        RefineCmd::ExtendDown | RefineCmd::ExtendUp => {
            extend(state, model, cmd == RefineCmd::ExtendDown, now)
        }
        RefineCmd::Supervise => ask_reason(
            state,
            model,
            ReasonFor::Disposition(Marking::Supervise),
            now,
        ),
        RefineCmd::ContextOnly => {
            ask_reason(
                state,
                model,
                ReasonFor::Disposition(Marking::ContextOnly),
                now,
            );
        }
        RefineCmd::Omit => ask_reason(state, model, ReasonFor::Disposition(Marking::Omit), now),
        RefineCmd::Restore => {
            ask_reason(state, model, ReasonFor::Disposition(Marking::Restore), now)
        }
        RefineCmd::Note => ask_reason(state, model, ReasonFor::Note, now),
        RefineCmd::Undo => undo(state, now, effects),
        RefineCmd::ToggleProjection => {
            state.projected = !state.projected;
            if state.projected {
                let ps = state.pane_mut(Pane::Conversation);
                ps.selected = None;
                ps.offset = 0;
            }
            let shown = if state.projected {
                "the projected record, as the dataset writes it"
            } else {
                "the recorded trajectory, omitted messages struck"
            };
            say(state, shown, now);
        }
        RefineCmd::ReplaceMessage | RefineCmd::AddMessage => edit(state, model, cmd, now, effects),
        RefineCmd::Commit => {
            if let Some((trial, refinement)) = current(state, model) {
                match state.curation_draft.as_ref().filter(|d| d.trial == trial) {
                    Some(draft) => match refinement {
                        Some(refinement) => effects.push(Effect::Control(Request::SaveDocument {
                            kind: DocumentKind::CurationDecision {
                                proposal: draft.proposal.clone(),
                                task: draft.task.clone(),
                            },
                            text: super::curation::change_text(draft, &refinement.trace),
                        })),
                        None => say(state, "the trajectory's messages are still being read", now),
                    },
                    None => effects.push(Effect::Control(Request::CommitRefinement { trial })),
                }
            }
        }
        RefineCmd::Replay => replay(state, model, now, effects),
        RefineCmd::Branch => super::counterfactual::ask(
            state,
            model,
            splinter_sdk::counterfactuals::TransformationKind::Branch,
            now,
        ),
        RefineCmd::GenerateCorrection => super::counterfactual::ask(
            state,
            model,
            splinter_sdk::counterfactuals::TransformationKind::GenerateCorrection,
            now,
        ),
        RefineCmd::CompareRevisions => compare(state, model, now, effects),
    }
}

fn extend(state: &mut State, model: &Model, down: bool, now: Instant) {
    let Some(RowId::Step(index)) = state.pane(Pane::Conversation).selected else {
        return;
    };
    let total = state
        .location
        .trial
        .as_ref()
        .and_then(|t| model.conversations.get(t))
        .map_or(0, |c| c.steps.len());
    let to = if down {
        (index + 1).min(total.saturating_sub(1))
    } else {
        index.saturating_sub(1)
    };
    mark_range(state, model, to, now);
}

fn ask_reason(state: &mut State, model: &Model, purpose: ReasonFor, now: Instant) {
    match chosen(state, model) {
        Some((trial, messages)) => {
            state.mode = Mode::Reason(Reason {
                trial,
                messages,
                purpose,
                text: String::new(),
            });
        }
        None => say(
            state,
            "select a message (or mark some with c) once the trajectory and its annotations are read",
            now,
        ),
    }
}

/// The typed reason was submitted: the disposition or the note is asked
/// for; an empty reason is asked for again.
pub(super) fn submit_reason(
    state: &mut State,
    reason: Reason,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if reason.text.trim().is_empty() {
        state.mode = Mode::Reason(reason);
        return say(state, "say why: the reason is recorded with it", now);
    }
    normal(state);
    if let ReasonFor::Disposition(marking) = reason.purpose {
        if let Some(draft) = state
            .curation_draft
            .as_mut()
            .filter(|d| d.trial == reason.trial)
        {
            for message in &reason.messages {
                match marking.disposition() {
                    Some(disposition) => {
                        draft
                            .dispositions
                            .insert(message.step, (disposition, reason.text.clone()));
                    }
                    None => {
                        draft.dispositions.remove(&message.step);
                    }
                }
            }
            return say(
                state,
                "the draft changed; W writes it as your decision",
                now,
            );
        }
    }
    let request = match reason.purpose {
        ReasonFor::Disposition(marking) => Request::Annotate(Box::new(AnnotateAsk {
            trial: reason.trial,
            messages: reason.messages,
            marking,
            reason: reason.text,
            undoing: false,
        })),
        ReasonFor::Counterfactual(kind) => {
            return super::counterfactual::submit(state, reason, kind, now, effects);
        }
        ReasonFor::Note => Request::NoteMessages(Box::new(NoteAsk {
            trial: reason.trial,
            messages: reason.messages,
            text: reason.text,
        })),
    };
    effects.push(Effect::Control(request));
}

fn undo(state: &mut State, now: Instant, effects: &mut Vec<Effect>) {
    let trial = state.location.trial.clone();
    if state
        .curation_draft
        .as_ref()
        .is_some_and(|d| Some(&d.trial) == trial.as_ref())
    {
        return say(
            state,
            "the draft of the proposal's change is changed again by S, X, D or U, and written by W",
            now,
        );
    }
    let Some(at) = state
        .undo
        .iter()
        .rposition(|u| Some(&u.trial) == trial.as_ref())
    else {
        return say(
            state,
            "nothing to undo: no disposition made here since the last commit",
            now,
        );
    };
    let undone = state.undo.remove(at);
    for (marking, messages) in undone.reverse {
        effects.push(Effect::Control(Request::Annotate(Box::new(AnnotateAsk {
            trial: undone.trial.clone(),
            messages,
            marking,
            reason: "undone in the workbench".into(),
            undoing: true,
        }))));
    }
}

fn edit(state: &mut State, model: &Model, cmd: RefineCmd, now: Instant, effects: &mut Vec<Effect>) {
    let Some(step) = selected_step(state, model) else {
        return say(state, "select a message first", now);
    };
    let Some(id) = step_id(step) else {
        return say(state, "this step has no numeric id to name it by", now);
    };
    let insert = cmd == RefineCmd::AddMessage;
    if !insert && step.role != Role::Agent {
        return say(
            state,
            "only an agent's message is replaced; b adds a message after this one",
            now,
        );
    }
    let Some(trial) = state.location.trial.clone() else {
        return;
    };
    super::document::open(
        state,
        DocumentKind::Message {
            trial: Box::new(trial),
            step: id,
            insert,
        },
        effects,
    );
}

fn replay(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some((trial, Some(refinement))) = current(state, model) else {
        return say(
            state,
            "the trajectory's annotations are still being read",
            now,
        );
    };
    let Some(derived) = refinement.committed.clone() else {
        return say(
            state,
            "nothing to replay: commit the dispositions first (W), a replay replays a derived trajectory",
            now,
        );
    };
    let unneeded = refinement
        .record
        .as_ref()
        .is_ok_and(|r| r.derived.as_deref() == Some(derived.as_str()) && !r.replay_required);
    if unneeded {
        return say(
            state,
            "no replay is needed: nothing this revision changed altered what ran",
            now,
        );
    }
    effects.push(Effect::Control(Request::Replay {
        trial: Box::new(trial),
        derived,
    }));
}

fn compare(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some((trial, Some(refinement))) = current(state, model) else {
        return say(
            state,
            "the trajectory's annotations are still being read",
            now,
        );
    };
    let revisions = &refinement.revisions;
    let (from, to) = if refinement.committed_current {
        let latest = refinement.committed.clone();
        let before = revisions
            .iter()
            .position(|r| Some(r) == latest.as_ref())
            .and_then(|at| at.checked_sub(1))
            .map(|at| revisions[at].clone());
        (before, latest)
    } else {
        (refinement.committed.clone(), None)
    };
    let revisions = Revisions { trial, from, to };
    effects.push(Effect::Control(Request::CompareRevisions(Box::new(
        revisions,
    ))));
}
