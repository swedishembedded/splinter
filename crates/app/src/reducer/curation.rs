// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Curation view's commands: a policy opens beside its YAML; a queued
//! proposal opens the verdict's form (accept, reject with the reason, or
//! change, its decision prefilled), is accepted with `K`, graded by a
//! person, or followed to its conversation; the routine proposals of a
//! policy are accepted with `Y`, its calibration shown on the menu; and a
//! batch over the marked trials (else the trajectory selected in the
//! Trajectories view, else the stage in view) starts from a form with `B`.

use std::time::Instant;

use super::{commands, document, NOTICE_FOR};
use crate::control::Request;
use crate::document::{BatchScope, DocumentKind};
use crate::event::Effect;
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction};
use crate::model::{Disposition, Model, PolicyKind};
use crate::nav::Location;
use crate::project::curation;
use crate::state::{CurationDraft, State};

fn refused_read_only(state: &mut State, command: &str, now: Instant) -> bool {
    if state.read_only {
        state.notify(
            format!("read-only session; `{command}` does it"),
            false,
            now + NOTICE_FOR,
        );
    }
    state.read_only
}

/// Opens the selection of the Curation view's focused pane.
pub(super) fn open(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    match (state.focus, state.pane(state.focus).selected) {
        (Pane::Policies, Some(RowId::Policy(_))) => {
            let Some(policy) = curation::selected_policy(state, model) else {
                return;
            };
            let file = policy.file.clone();
            if refused_read_only(state, &format!("splinter curation check {file}"), now) {
                return;
            }
            document::open(state, DocumentKind::Policy { file }, effects);
        }
        (Pane::Queue, Some(RowId::Queued(..))) => decide(state, model, now, effects),
        (Pane::Curated, Some(RowId::Line(index))) => {
            let step = curation::curated(state, model)
                .into_iter()
                .find(|l| l.index == index)
                .and_then(|l| l.step);
            if step.is_some() {
                conversation(state, model, step);
            }
        }
        _ => {}
    }
}

/// Shows the selected queued trajectory's conversation, at `step`.
fn conversation(state: &mut State, model: &Model, step: Option<usize>) {
    let Some(entry) = curation::selected_entry(state, model) else {
        return;
    };
    let to = Location {
        view: View::Conversation,
        run: Some(entry.trial.run.clone()),
        stage: Some(entry.trial.stage.clone()),
        trial: Some(entry.trial.clone()),
        training: None,
    };
    commands::navigate(state, to);
    if let Some(step) = step {
        state.awaiting_row = Some((Pane::Conversation, RowId::Step(step)));
    }
}

/// Opens the verdict's form on the selected proposal.
fn decide(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(entry) = curation::selected_entry(state, model).cloned() else {
        return;
    };
    let Some(proposal) = entry.proposal else {
        state.notify(
            "no proposal yet: run a batch (B) to ask the decision model",
            false,
            now + NOTICE_FOR,
        );
        return;
    };
    let command = format!("splinter curation accept|reject|change {}", proposal.id);
    if refused_read_only(state, &command, now) {
        return;
    }
    let kind = DocumentKind::CurationDecision {
        proposal: proposal.id,
        task: entry.trial.task,
    };
    document::open(state, kind, effects);
}

/// Opens the selected proposal's trajectory in the conversation viewer with
/// the proposal's dispositions as a draft: the refinement's commands change
/// the draft, and committing it writes the change as the person's decision.
fn change_in_conversation(state: &mut State, model: &Model, now: Instant) {
    let Some(entry) = curation::selected_entry(state, model).cloned() else {
        return;
    };
    let Some(proposal) = entry.proposal.filter(|p| p.admission.is_some()) else {
        state.notify(
            "no decision to change yet: run a batch (B), or change it in its form (Enter)",
            false,
            now + NOTICE_FOR,
        );
        return;
    };
    let command = format!("splinter curation change {} --decision FILE", proposal.id);
    if refused_read_only(state, &command, now) {
        return;
    }
    let dispositions = proposal
        .messages
        .iter()
        .filter_map(|m| {
            let disposition = match m.disposition.as_str() {
                "supervise" => Disposition::Supervise,
                "context-only" => Disposition::ContextOnly,
                "omit" => Disposition::Omit,
                _ => return None,
            };
            Some((m.step, (disposition, m.reason.clone())))
        })
        .collect();
    state.curation_draft = Some(CurationDraft {
        proposal: proposal.id,
        task: entry.trial.task.clone(),
        trial: entry.trial.clone(),
        admission: proposal.admission.unwrap_or_default(),
        objectives: proposal.objectives,
        reason: proposal.reason,
        dispositions,
    });
    conversation(state, model, None);
    state.focus = Pane::Conversation;
    state.notify(
        "the proposal's dispositions are a draft: S, X, D and U change a message, W writes the \
         change as your decision",
        false,
        now + NOTICE_FOR,
    );
}

/// The verdict that writes `draft` as the person's decision on the
/// trajectory whose trace is `trace`: a change, keeping the proposal's
/// admission and reason, with the draft's dispositions.
pub(super) fn change_text(draft: &CurationDraft, trace: &str) -> String {
    use serde_yaml::{Mapping, Value};
    let entry = |pairs: Vec<(&str, Value)>| {
        Value::Mapping(
            pairs
                .into_iter()
                .map(|(k, v)| (Value::from(k), v))
                .collect::<Mapping>(),
        )
    };
    let messages = draft
        .dispositions
        .iter()
        .map(|(step, (disposition, reason))| {
            entry(vec![
                ("message", Value::from(format!("{trace}#{step}"))),
                ("disposition", Value::from(disposition.as_str())),
                ("reason", Value::from(reason.as_str())),
            ])
        })
        .collect();
    let decision = entry(vec![
        (
            "admission",
            entry(vec![
                ("decision", Value::from(draft.admission.as_str())),
                (
                    "objectives",
                    Value::Sequence(
                        draft
                            .objectives
                            .iter()
                            .map(|o| Value::from(o.as_str()))
                            .collect(),
                    ),
                ),
            ]),
        ),
        ("messages", Value::Sequence(messages)),
        ("reason", Value::from(draft.reason.as_str())),
    ]);
    let verdict = entry(vec![
        ("verdict", Value::from("change")),
        ("reason", Value::from("")),
        ("decision", decision),
    ]);
    serde_yaml::to_string(&verdict).unwrap_or_default()
}

/// Accepts the selected proposal as it stands.
pub(super) fn accept(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let proposal = (state.view() == View::Curation)
        .then(|| curation::selected_entry(state, model))
        .flatten()
        .and_then(|e| e.proposal.clone());
    let Some(proposal) = proposal else {
        state.notify(
            "select a proposal in the review queue to accept it",
            false,
            now + NOTICE_FOR,
        );
        return;
    };
    if proposal.admission.is_none() {
        state.notify(
            "the proposal holds no decision: change it instead (Enter)",
            false,
            now + NOTICE_FOR,
        );
        return;
    }
    let command = format!("splinter curation accept {}", proposal.id);
    if refused_read_only(state, &command, now) {
        return;
    }
    effects.push(Effect::Control(Request::AcceptProposal {
        proposal: proposal.id,
    }));
}

/// Accepts every routine proposal of the policy whose queue is shown.
pub(super) fn accept_routine(
    state: &mut State,
    model: &Model,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let Some(policy) = curation::shown_policy(state, model).map(|p| p.name.clone()) else {
        state.notify("no curation policy to accept for", false, now + NOTICE_FOR);
        return;
    };
    let command = format!("splinter curation accept --routine --policy {policy}");
    if refused_read_only(state, &command, now) {
        return;
    }
    effects.push(Effect::Control(Request::AcceptRoutine { policy }));
}

/// Opens a batch's form over the marked trials, else the stage in view.
pub(super) fn batch(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    if refused_read_only(
        state,
        "splinter curation propose --policy POLICY --run RUN --stage STAGE",
        now,
    ) {
        return;
    }
    let marked: Vec<_> = state.marked_trials.iter().cloned().collect();
    let (run, stage, trials) = match marked.first() {
        Some(first) => {
            let same = marked
                .iter()
                .all(|k| k.run == first.run && k.stage == first.stage);
            if !same {
                state.notify(
                    "the marked trials are of several stages: a batch is over one stage",
                    false,
                    now + NOTICE_FOR,
                );
                return;
            }
            (Some(first.run.0.clone()), Some(first.stage.clone()), marked)
        }
        // The trajectory selected in the Trajectories view, else the
        // stage in view.
        None => match (
            state.view(),
            crate::project::trajectories::selected(state, model),
        ) {
            (View::Trajectories, Some(row)) => (
                Some(row.key.run.0.clone()),
                Some(row.key.stage.clone()),
                vec![row.key.clone()],
            ),
            _ => (
                state.location.run.as_ref().map(|r| r.0.clone()),
                state.location.stage.clone(),
                Vec::new(),
            ),
        },
    };
    let policy = curation::shown_policy(state, model).map(|p| p.name.clone());
    let kind = DocumentKind::CurationBatch(Box::new(BatchScope {
        policy,
        run,
        stage,
        trials,
    }));
    document::open(state, kind, effects);
}

/// Opens a person's grade's form on the selected queued trajectory.
fn grade(state: &mut State, model: &Model, now: Instant, effects: &mut Vec<Effect>) {
    let Some(entry) = curation::selected_entry(state, model) else {
        return;
    };
    let kind = DocumentKind::PersonGrade {
        run: entry.trial.run.0.clone(),
        stage: entry.trial.stage.clone(),
        slot: entry.slot.clone(),
    };
    if refused_read_only(state, &kind.command(), now) {
        return;
    }
    document::open(state, kind, effects);
}

/// Performs a curation menu item.
pub(super) fn activate(
    state: &mut State,
    model: &Model,
    action: MenuAction,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match action {
        MenuAction::AcceptProposal => accept(state, model, now, effects),
        MenuAction::ChangeInConversation => change_in_conversation(state, model, now),
        MenuAction::AcceptRoutine => accept_routine(state, model, now, effects),
        MenuAction::CurationBatch => batch(state, model, now, effects),
        MenuAction::Grade => grade(state, model, now, effects),
        MenuAction::ShowConversation => conversation(state, model, None),
        MenuAction::ShowBatchRun => {
            if let Some(batch) = curation::newest_batch(model) {
                commands::show_run(state, batch.run.clone());
            }
        }
        _ => {}
    }
}

/// The menu of the selected policy or queued trajectory.
pub(super) fn menu(state: &State, model: &Model) -> Option<Menu> {
    use super::control::item;
    match (state.focus, state.pane(state.focus).selected?) {
        (Pane::Policies, RowId::Policy(name)) => {
            let policy = curation::selected_policy(state, model)?;
            let mut items = vec![item(
                state,
                "Edit it beside its YAML",
                MenuAction::Open,
                &format!("splinter curation check {}", policy.file),
                None,
            )];
            if policy.kind == PolicyKind::Curation {
                let calibration = policy.calibrations.last().map_or_else(
                    || "uncalibrated: every proposal goes to a person".to_owned(),
                    curation::verdict,
                );
                items.push(item(
                    state,
                    &format!(
                        "Accept its {} routine proposals ({calibration})",
                        policy.routine
                    ),
                    MenuAction::AcceptRoutine,
                    &format!("splinter curation accept --routine --policy {name}"),
                    (policy.routine == 0)
                        .then(|| "no proposal may be accepted without a person".to_owned()),
                ));
            }
            let newest = curation::newest_batch(model);
            items.push(item(
                state,
                "Run a batch of proposals or grades",
                MenuAction::CurationBatch,
                &format!("splinter curation propose --policy {name} --run RUN --stage STAGE"),
                None,
            ));
            items.push(item(
                state,
                &newest.map_or_else(
                    || "Show the run of the newest batch".to_owned(),
                    |b| {
                        format!(
                            "Show the run of batch {} ({})",
                            b.id,
                            curation::state_word(b)
                        )
                    },
                ),
                MenuAction::ShowBatchRun,
                "splinter query stages RUN",
                newest.is_none().then(|| "no batch was started".to_owned()),
            ));
            Some(Menu {
                title: format!("policy {name}"),
                items,
                selected: 0,
            })
        }
        (Pane::Queue, RowId::Queued(..)) => {
            let entry = curation::selected_entry(state, model)?;
            let id = entry
                .proposal
                .as_ref()
                .map_or_else(String::new, |p| p.id.clone());
            let undecided = entry.proposal.as_ref().map_or_else(
                || Some("no proposal yet".to_owned()),
                |p| {
                    p.admission
                        .is_none()
                        .then(|| "it holds no decision: change it".to_owned())
                },
            );
            Some(Menu {
                title: format!("{} ({})", entry.trial.task, entry.group),
                items: vec![
                    item(
                        state,
                        "Accept the proposal as it stands",
                        MenuAction::AcceptProposal,
                        &format!("splinter curation accept {id}"),
                        undecided.clone(),
                    ),
                    item(
                        state,
                        "Reject or change it, its decision prefilled",
                        MenuAction::Open,
                        &format!("splinter curation change {id} --decision FILE"),
                        entry
                            .proposal
                            .is_none()
                            .then(|| "no proposal yet".to_owned()),
                    ),
                    item(
                        state,
                        "Change its dispositions in the conversation, prefilled as a draft",
                        MenuAction::ChangeInConversation,
                        &format!("splinter curation change {id} --decision FILE"),
                        undecided,
                    ),
                    item(
                        state,
                        "Grade the trajectory as a person",
                        MenuAction::Grade,
                        "splinter curation person-grade",
                        None,
                    ),
                    item(
                        state,
                        "Open its conversation",
                        MenuAction::ShowConversation,
                        "splinter query trial",
                        None,
                    ),
                ],
                selected: 0,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draft_is_written_as_a_decision_the_curation_operations_read() {
        let trace = "sha256:abababababababababababababababababababababababababababababababab";
        let draft = CurationDraft {
            proposal: "blake3:00".into(),
            task: "train/b".into(),
            trial: crate::model::TrialKey {
                run: crate::model::RunId("runs/a".into()),
                stage: "local".into(),
                pass: "local".into(),
                task: "train/b".into(),
                slot: 0,
                attempt: 0,
            },
            admission: "approve".into(),
            objectives: vec!["sft".into()],
            reason: "the verifier passed it: \"twice\"".into(),
            dispositions: [
                (2, (Disposition::ContextOnly, "read only".into())),
                (3, (Disposition::Omit, "a repeat: yes".into())),
            ]
            .into(),
        };
        let text = change_text(&draft, trace);
        let verdict: serde_yaml::Value = serde_yaml::from_str(&text).unwrap();
        assert_eq!(verdict["verdict"], "change");
        let decision: splinter_sdk::curation::DecisionReply =
            serde_yaml::from_value(verdict["decision"].clone()).unwrap();
        assert_eq!(decision.messages.len(), 2);
        assert_eq!(
            decision.messages[1].message.to_string(),
            format!("{trace}#3")
        );
        assert_eq!(decision.reason, "the verifier passed it: \"twice\"");
    }
}
