// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! What the conversation viewer does to make counterfactuals of the
//! trajectory it shows: a branch at the selected message (`>`) or a
//! generated correction of a failed step (`!`), each with a reason typed
//! first; any transformation of the marked messages (`:transform KIND
//! REASON`, a corrected action or a replaced call written in the editor over
//! the message); a model asked for proposals (`:propose-transforms MODEL`) and
//! one accepted (`:accept-transform [PROPOSAL] [N]`); a counterfactual set
//! beside its source (`:cf-compare [ID]`) and which side trains (`:train
//! original|derived|both [ID] REASON`); a batch over the trajectories marked
//! in the Trajectories view (`:cf-batch propose MODEL|apply KIND REASON`). Each leaves as an
//! [`Effect::Control`] request the SDK performs and may refuse with its
//! reason.

use std::time::Instant;

use super::NOTICE_FOR;
use crate::command::CounterfactualCmd;
use crate::control::counterfactual::{
    BatchHow, CounterfactualAct, CounterfactualBatchAsk, TEACHER_ROLE,
};
use crate::control::Request;
use crate::document::DocumentKind;
use crate::ids::{Pane, RowId, View};
use crate::model::{MessageId, Refinement, TrialKey};
use crate::project::refinement::step_id;
use crate::project::trajectories;
use crate::state::{Mode, Reason, ReasonFor, State};
use crate::value::Slot;
use crate::{Effect, Model};
use splinter_sdk::counterfactuals::{Transformation, TransformationKind};

fn say(state: &mut State, text: impl Into<String>, now: Instant) {
    state.notify(text, false, now + NOTICE_FOR);
}

/// The trial on screen and its refinement, once read.
fn current<'m>(state: &State, model: &'m Model) -> Option<(TrialKey, &'m Refinement)> {
    let trial = state.location.trial.clone()?;
    let refinement = model.refinements.get(&trial).and_then(Slot::value)?;
    Some((trial, refinement))
}

/// The selected message of the conversation on screen.
fn selected(state: &State, model: &Model) -> Option<(TrialKey, MessageId)> {
    let (trial, refinement) = current(state, model)?;
    let Some(RowId::Step(index)) = state.pane(Pane::Conversation).selected else {
        return None;
    };
    let step = model.conversations.get(&trial)?.steps.get(index)?;
    Some((trial, refinement.message(step_id(step)?).ok()?))
}

/// The marked messages of the trial on screen, else the selected one.
fn chosen(state: &State, model: &Model) -> Option<(TrialKey, Vec<MessageId>)> {
    let (trial, refinement) = current(state, model)?;
    let marked: Vec<MessageId> = state
        .marked_messages
        .iter()
        .filter(|m| m.trace.to_string() == refinement.trace)
        .cloned()
        .collect();
    if !marked.is_empty() {
        return Some((trial, marked));
    }
    selected(state, model).map(|(trial, id)| (trial, vec![id]))
}

/// Asks for the reason of a counterfactual of `kind` at the selected
/// message.
pub(super) fn ask(state: &mut State, model: &Model, kind: TransformationKind, now: Instant) {
    match selected(state, model) {
        Some((trial, message)) => {
            state.mode = Mode::Reason(Reason {
                trial,
                messages: vec![message],
                purpose: ReasonFor::Counterfactual(kind),
                text: String::new(),
            });
        }
        None => say(
            state,
            "select a message once the trajectory and its annotations are read",
            now,
        ),
    }
}

/// The request that makes a counterfactual of `kind` at `messages` of
/// `trial` for `reason`, or why there is none.
fn make(
    trial: TrialKey,
    kind: TransformationKind,
    messages: &[MessageId],
    reason: String,
) -> Result<Request, String> {
    let steps: Vec<u64> = messages.iter().map(|m| m.step).collect();
    let transformation: Transformation = kind.at(&steps)?;
    let teacher = (kind == TransformationKind::GenerateCorrection).then(|| TEACHER_ROLE.into());
    Ok(Request::Counterfactual(Box::new(CounterfactualAct::Make {
        trial,
        transformation,
        reason,
        teacher,
    })))
}

/// Opens the editor on the message that a corrected action or a replaced
/// call is written over, the one message of `messages`.
fn write(
    state: &mut State,
    trial: TrialKey,
    messages: &[MessageId],
    kind: TransformationKind,
    reason: String,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let [message] = messages else {
        return say(
            state,
            format!("{kind} is written over one message: mark one or none"),
            now,
        );
    };
    let written = DocumentKind::Written {
        trial: Box::new(trial),
        step: message.step,
        kind,
        reason,
    };
    super::document::open(state, written, effects);
}

/// The typed reason of a counterfactual was submitted.
pub(super) fn submit(
    state: &mut State,
    reason: Reason,
    kind: TransformationKind,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match make(reason.trial, kind, &reason.messages, reason.text) {
        Ok(request) => effects.push(Effect::Control(request)),
        Err(why) => say(state, why, now),
    }
}

/// Asks for a counterfactual batch over the trajectories marked in the
/// Trajectories view, else the selected one.
fn batch(state: &mut State, model: &Model, how: BatchHow, now: Instant, effects: &mut Vec<Effect>) {
    if state.view() != View::Trajectories {
        return say(
            state,
            "a counterfactual batch is made of the trajectories marked in the Trajectories view (y)",
            now,
        );
    }
    if state.read_only {
        return say(
            state,
            "read-only session; `splinter trajectories batch` does it",
            now,
        );
    }
    let mut trials: Vec<TrialKey> = state.marked_trials.iter().cloned().collect();
    if trials.is_empty() {
        trials.extend(trajectories::selected(state, model).map(|row| row.key.clone()));
    }
    if trials.is_empty() {
        return say(state, "mark trajectories with c, or select one", now);
    }
    effects.push(Effect::Control(Request::CounterfactualBatch(Box::new(
        CounterfactualBatchAsk { trials, how },
    ))));
}

/// Performs a counterfactual command on the conversation on screen.
pub(super) fn command(
    state: &mut State,
    model: &Model,
    cmd: CounterfactualCmd,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if let CounterfactualCmd::Batch { how } = cmd {
        return batch(state, model, how, now, effects);
    }
    if state.focus != Pane::Conversation || state.location.trial.is_none() {
        return say(
            state,
            "counterfactuals are made of a trial's messages in the conversation viewer (3)",
            now,
        );
    }
    let reads = matches!(cmd, CounterfactualCmd::Compare { .. });
    if state.read_only && !reads {
        return say(
            state,
            "read-only session; `splinter trajectories branch|transform|correct|choose|propose|accept` does it",
            now,
        );
    }
    let Some(trial) = state.location.trial.clone() else {
        return;
    };
    let act = match cmd {
        CounterfactualCmd::Transform { kind, reason } => {
            let Some((trial, messages)) = chosen(state, model) else {
                return say(state, "select or mark messages once they are read", now);
            };
            if matches!(
                kind,
                TransformationKind::CorrectAction | TransformationKind::ReplaceToolCall
            ) {
                return write(state, trial, &messages, kind, reason, now, effects);
            }
            let messages = if kind.at(&[]).is_ok() {
                Vec::new()
            } else {
                messages
            };
            match make(trial, kind, &messages, reason) {
                Ok(request) => {
                    state.marked_messages.clear();
                    return effects.push(Effect::Control(request));
                }
                Err(why) => return say(state, why, now),
            }
        }
        // A batch was asked above, over the Trajectories view.
        CounterfactualCmd::Batch { .. } => return,
        CounterfactualCmd::Compare { id } => CounterfactualAct::Compare { trial, id },
        CounterfactualCmd::Train { trains, id, reason } => CounterfactualAct::Choose {
            trial,
            id,
            trains,
            reason,
        },
        CounterfactualCmd::Propose { model } => CounterfactualAct::Propose { trial, model },
        CounterfactualCmd::Accept { proposal, index } => CounterfactualAct::Accept {
            trial,
            proposal,
            index,
        },
    };
    effects.push(Effect::Control(Request::Counterfactual(Box::new(act))));
}
