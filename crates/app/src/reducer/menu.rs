// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The context menu of the selection: what it supports, and for each
//! action that cannot be taken now, why, with the command that takes it.

use std::time::Instant;

use super::{commands, control, normal, NOTICE_FOR};
use crate::bindings::Cmd;
use crate::ids::{Pane, RowId, View};
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::model::StageState;
use crate::project;
use crate::state::{Mode, State};
use crate::value::Slot;
use crate::{Effect, Model};

fn item(label: &str, action: MenuAction) -> MenuItem {
    MenuItem {
        label: label.to_owned(),
        action,
        disabled: None,
    }
}

/// The menu of the focused pane's selection, if it has one.
fn build(state: &State, model: &Model) -> Option<Menu> {
    let run = state
        .location
        .run
        .as_ref()
        .map(|r| r.0.clone())
        .unwrap_or_default();
    match (state.focus, state.pane(state.focus).selected?) {
        (Pane::Runs, RowId::Run(id)) => {
            let mut items = vec![
                item("Show its stages", MenuAction::Open),
                item("Show its events", MenuAction::ShowEvents),
            ];
            items.extend(control::run_items(state, model, &id));
            Some(Menu {
                title: format!("run {}", id.0),
                items,
                selected: 0,
            })
        }
        (Pane::Stages, RowId::Stage(key) | RowId::Slots(key, _)) => {
            let stage = model
                .stages_of(state.location.run.as_ref()?)
                .and_then(Slot::value)?
                .iter()
                .find(|s| s.key == key)?;
            let mut trials = item("Show its trials", MenuAction::ShowTrials);
            if !stage.has_trials {
                trials.disabled = Some("the stage holds no trials".into());
            }
            let mut curves = item("Show its training curves", MenuAction::ShowTraining);
            if !stage.trains() {
                curves.disabled = Some("the stage trains nothing".into());
            }
            let stages = model
                .stages_of(state.location.run.as_ref()?)
                .and_then(Slot::value)?;
            let parts = stages.iter().any(|s| s.key.starts_with(&format!("{key}/")));
            let mut fold = item("Fold or unfold its parts and slots", MenuAction::ToggleFold);
            if stage.slots.is_empty() && !parts {
                fold.disabled = Some("the stage has no parts and no rollout slots".into());
            }
            Some(Menu {
                title: format!("stage {key}"),
                items: vec![
                    trials,
                    curves,
                    fold,
                    control::item(
                        state,
                        "Retry it (resume the run)",
                        MenuAction::Retry,
                        &format!("splinter resume {run} --detach"),
                        match stage.state {
                            StageState::Failed => {
                                control::why_not_resume(model, state.location.run.as_ref()?)
                            }
                            _ => Some("only a failed stage is retried".into()),
                        },
                    ),
                ],
                selected: 0,
            })
        }
        (Pane::Trials, RowId::Trial(key)) => {
            let mut open = item("Open its conversation", MenuAction::Open);
            if project::selected_trial(state, model).is_some_and(|t| !t.has_trace) {
                open.disabled = Some("the trial recorded no trajectory".into());
            }
            let mut items = vec![open];
            let stage = control::stage(state, model, &key.stage);
            items.extend(control::trial_items(
                state, model, &key.run, stage, &key.task,
            ));
            items.push(control::item(
                state,
                "Build a dataset from the marked trials (else this one)",
                MenuAction::BuildDataset,
                "splinter dataset spec build datasets/NAME.yaml",
                stage
                    .is_some_and(|s| s.sealed)
                    .then(|| crate::model::SEALED.to_owned()),
            ));
            Some(Menu {
                title: format!("trial {}", key.label()),
                items,
                selected: 0,
            })
        }
        (Pane::Datasets, RowId::Dataset(stage)) => Some(Menu {
            title: format!("dataset {stage}"),
            items: vec![
                control::item(
                    state,
                    "Train a candidate on it",
                    MenuAction::Train,
                    &format!("splinter dataset train {run} {stage} --base REF"),
                    None,
                ),
                control::item(
                    state,
                    "Build a dataset across runs from this run",
                    MenuAction::BuildDataset,
                    "splinter dataset spec build datasets/NAME.yaml",
                    None,
                ),
            ],
            selected: 0,
        }),
        (Pane::Datasets, RowId::Snapshot(id)) => {
            let short: String = id
                .chars()
                .take(crate::model::SnapshotSummary::SHORT)
                .collect();
            Some(Menu {
                title: format!("snapshot {short}"),
                items: vec![
                    item("Show its records and the trials they came from", MenuAction::Open),
                    control::item(
                        state,
                        "Export it for brain, every record read by its check (:snapshot-export ID DIR)",
                        MenuAction::SnapshotExport,
                        &format!("splinter dataset snapshot export {short} --out DIR"),
                        None,
                    ),
                    control::item(
                        state,
                        "Build a dataset across runs from this run",
                        MenuAction::BuildDataset,
                        "splinter dataset spec build datasets/NAME.yaml",
                        None,
                    ),
                ],
                selected: 0,
            })
        }
        // A snapshot is immutable: its records are not reviewed, they lead
        // to the trials they were made from.
        (Pane::Records, RowId::Record(_))
            if project::datasets::selected_snapshot(state, model).is_some() =>
        {
            Some(Menu {
                title: "snapshot record".into(),
                items: vec![item("Open the trial it was made from", MenuAction::Open)],
                selected: 0,
            })
        }
        (Pane::Records, RowId::Record(line)) => {
            let reviews = format!("splinter view {run} --reviews reviews/decisions.jsonl");
            let review = |label: &str, action| control::item(state, label, action, &reviews, None);
            Some(Menu {
                title: format!("record {line}"),
                items: vec![
                    review("Approve this record", MenuAction::Approve),
                    review("Reject this record", MenuAction::Reject),
                    review("Note on this record", MenuAction::Note),
                ],
                selected: 0,
            })
        }
        (Pane::Models, RowId::Model(_)) => super::releases::menu(state, model),
        (Pane::Jobs, RowId::Job(id)) => {
            let failed = model
                .jobs
                .value()
                .and_then(|jobs| jobs.iter().find(|j| j.id == id))
                .is_some_and(|j| matches!(j.state.as_str(), "failed" | "lost"));
            Some(Menu {
                title: format!("job {id}"),
                items: vec![control::item(
                    state,
                    "Retry every failed or lost job",
                    MenuAction::Retry,
                    "splinter jobs retry",
                    (!failed).then(|| "only a failed or lost job is retried".to_owned()),
                )],
                selected: 0,
            })
        }
        (Pane::Tasks, RowId::Task(..)) => super::tasks::menu(state, model),
        (Pane::Proposals, RowId::Proposal(_)) => super::tasks::proposal_menu(state, model),
        (Pane::Next, RowId::Next(_)) => super::next::menu(state, model),
        (Pane::Attempts, RowId::Attempt(..)) => super::attempts::menu(state, model),
        (Pane::Policies, RowId::Policy(_)) | (Pane::Queue, RowId::Queued(..)) => {
            super::curation::menu(state, model)
        }
        (Pane::Capabilities, RowId::Capability(_)) | (Pane::Evidence, RowId::Evidence(_)) => {
            super::capabilities::menu(state, model)
        }
        (Pane::TaskAttempts, RowId::Trial(key)) => Some(Menu {
            title: format!("attempt {} of {}", key.label(), key.run.0),
            items: vec![item("Open its conversation", MenuAction::Open)],
            selected: 0,
        }),
        (Pane::Series, RowId::Series(name)) => Some(Menu {
            title: format!("series {name}"),
            items: vec![item("Plot by step or by wall clock", MenuAction::CycleAxis)],
            selected: 0,
        }),
        (Pane::Conversation, RowId::Step(step)) => Some(Menu {
            title: format!("step {}", step + 1),
            items: vec![
                item("Fold or unfold its tool calls", MenuAction::ToggleFold),
                item("Show as chat, JSON or YAML", MenuAction::CycleRaw),
            ],
            selected: 0,
        }),
        _ => None,
    }
}

pub(super) fn open(state: &mut State, model: &Model, now: Instant) {
    match build(state, model) {
        Some(menu) => state.mode = Mode::Menu(menu),
        None => state.notify("nothing selected has actions", false, now + NOTICE_FOR),
    }
}

/// Performs the menu's item `index`, or says why it cannot.
pub(super) fn activate(
    state: &mut State,
    model: &Model,
    index: usize,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let Mode::Menu(menu) = &state.mode else {
        return;
    };
    let Some(chosen) = menu.items.get(index).cloned() else {
        return;
    };
    normal(state);
    if let Some(why) = chosen.disabled {
        state.notify(format!("{}: {why}", chosen.label), false, now + NOTICE_FOR);
        return;
    }
    match chosen.action {
        MenuAction::Open => commands::run(state, model, Cmd::Open, now, effects),
        MenuAction::ShowEvents => {
            commands::run(state, model, Cmd::View(View::Events), now, effects)
        }
        MenuAction::ShowTrials => {
            if let Some(RowId::Stage(key) | RowId::Slots(key, _)) =
                state.pane(Pane::Stages).selected
            {
                commands::open_stage(state, model, &key, now);
            }
        }
        MenuAction::ShowTraining => {
            if let Some(RowId::Stage(key) | RowId::Slots(key, _)) =
                state.pane(Pane::Stages).selected
            {
                commands::open_training(state, &key);
            }
        }
        MenuAction::CycleRaw => commands::run(state, model, Cmd::CycleRaw, now, effects),
        MenuAction::CycleAxis => commands::run(state, model, Cmd::CycleAxis, now, effects),
        MenuAction::ToggleFold => commands::toggle_fold(state, model, now),
        MenuAction::Play if state.focus == Pane::Tasks => {
            super::tasks::play(state, model, now, effects);
        }
        MenuAction::NewTask => super::tasks::new_task(state, now, effects),
        MenuAction::EditTask => super::tasks::edit_task(state, model, effects),
        MenuAction::Validate => super::tasks::validate(state, model, now, effects),
        MenuAction::RunTasks => super::tasks::run_tasks(state, model, now, effects),
        MenuAction::ImportTasks => super::tasks::import_tasks(state, now, effects),
        MenuAction::Vary => super::tasks::vary(state, model, now, effects),
        MenuAction::Train => {
            if let (Some(run), Some(RowId::Dataset(dataset))) = (
                state.location.run.clone(),
                state.pane(Pane::Datasets).selected,
            ) {
                super::document::open(
                    state,
                    crate::document::DocumentKind::Training {
                        run: run.0,
                        dataset,
                    },
                    effects,
                );
            }
        }
        MenuAction::ShowDataset => {
            let dataset = match state.pane(Pane::Models).selected {
                Some(RowId::Model(stage)) => project::observation(state, model)
                    .and_then(|o| o.models.iter().find(|m| m.stage == stage))
                    .and_then(|m| m.candidate.as_ref())
                    .and_then(|c| c.datasets.first().cloned()),
                _ => None,
            };
            if let Some(dataset) = dataset {
                super::datasets::show_dataset(state, dataset);
            }
        }
        MenuAction::SnapshotExport => {
            if let Some(RowId::Snapshot(id)) = state.pane(Pane::Datasets).selected {
                let short: String = id
                    .chars()
                    .take(crate::model::SnapshotSummary::SHORT)
                    .collect();
                state.mode = Mode::Command {
                    text: format!("snapshot-export {short} "),
                };
            }
        }
        MenuAction::ReleaseExport
        | MenuAction::ReleaseMerge
        | MenuAction::ReleaseGguf
        | MenuAction::ReleasePublish
        | MenuAction::ReleaseRollback => super::releases::open_command(state, chosen.action),
        MenuAction::Evaluate if state.focus == Pane::Models => {
            super::releases::open_evaluate(state, model);
        }
        MenuAction::Evaluate => super::capabilities::evaluate(state, model, now, effects),
        MenuAction::BuildDataset => {
            let sources = dataset_sources(state);
            super::document::open(
                state,
                crate::document::DocumentKind::DatasetSpec {
                    file: None,
                    sources,
                },
                effects,
            );
        }
        MenuAction::Attach => super::attempts::attach(state, model, now, effects),
        MenuAction::Steer => super::attempts::open_steer(state, model, now),
        MenuAction::AcceptProposal
        | MenuAction::ChangeInConversation
        | MenuAction::AcceptRoutine
        | MenuAction::CurationBatch
        | MenuAction::Grade
        | MenuAction::ShowConversation
        | MenuAction::ShowBatchRun => {
            super::curation::activate(state, model, chosen.action, now, effects);
        }
        MenuAction::Resume
        | MenuAction::Cancel
        | MenuAction::Fork
        | MenuAction::Replicate
        | MenuAction::Verify
        | MenuAction::Export
        | MenuAction::Retry
        | MenuAction::Approve
        | MenuAction::Reject
        | MenuAction::Note
        | MenuAction::ApproveTask
        | MenuAction::RejectTask
        | MenuAction::Play
        | MenuAction::NewRun => control::activate(state, model, chosen.action, now, effects),
    }
}

/// The sources the dataset builder opens on: the trials marked in the run
/// in focus (else the selected trial), by stage; or the run itself.
fn dataset_sources(state: &State) -> Vec<crate::document::SpecSourceAsk> {
    let Some(run) = state.location.run.clone() else {
        return Vec::new();
    };
    let mut trials: Vec<crate::model::TrialKey> = state
        .marked_trials
        .iter()
        .filter(|k| k.run == run)
        .cloned()
        .collect();
    if trials.is_empty() && state.focus == Pane::Trials {
        if let Some(RowId::Trial(key)) = state.pane(Pane::Trials).selected {
            trials.push(key);
        }
    }
    if trials.is_empty() {
        return vec![crate::document::SpecSourceAsk {
            run: run.0,
            stage: None,
            slots: Vec::new(),
        }];
    }
    let mut by_stage: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for key in trials {
        by_stage
            .entry(key.stage.clone())
            .or_default()
            .push(format!("{}/{}/{}", key.stage, key.task, key.slot));
    }
    by_stage
        .into_iter()
        .map(|(stage, slots)| crate::document::SpecSourceAsk {
            run: run.0.clone(),
            stage: Some(stage),
            slots,
        })
        .collect()
}
