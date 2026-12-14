// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that can be traced back to
// the graded agent step every training record came from, for its clients.
// If your team needs expertise in auditable machine-learning releases, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec: a release's acceptance path, walked in the workbench over the demo
//! project, which ends in a release. From the release in the models view,
//! `Enter` opens the dataset that trained what it promoted (by the stage
//! and product the release names); a record of it opens the one trial it
//! was made from (by pass, slot and attempt); that trial's grade is in its
//! row, and its conversation marks the step each supervised message
//! renders (by step id) with its tool calls. A stored release of the state
//! root says it names no factory record.

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{ModelKind, RecordSplit, RunId};
use splinter_app::read::{CurationSource, ProjectSource, RefinementSource, RunDirectories};
use splinter_app::{Event, Model, Subscription, Update};
use splinter_sdk::query::{self, Split};

use crate::fixture::{Session, ENTER};

/// Answers every read the session subscribes to from `source`, as the
/// workbench's readers do, until the subscriptions settle.
pub(crate) fn read_all(s: &mut Session, source: &RunDirectories) {
    for _ in 0..4 {
        for sub in s.subscribed() {
            let update = match &sub {
                Subscription::Runs => Update::Runs(source.runs()),
                Subscription::Stages(run) => Update::Stages(run.clone(), source.stages(run)),
                Subscription::Trials(run, stage) => {
                    Update::Trials(run.clone(), stage.clone(), source.trials(run, stage))
                }
                Subscription::Events(run) => Update::Events(run.clone(), source.events(run, 50)),
                Subscription::Training(run, stage) => {
                    Update::Training(run.clone(), stage.clone(), source.training(run, stage))
                }
                Subscription::Overview => Update::Overview(source.overview()),
                Subscription::Observation(run) => {
                    Update::Observation(run.clone(), source.observation(run))
                }
                Subscription::Jobs => Update::Jobs(source.jobs()),
                Subscription::Inventory => Update::Inventory(source.inventory()),
                Subscription::Capabilities => Update::Capabilities(source.capabilities()),
                Subscription::Attempts => Update::Attempts(source.attempts()),
                Subscription::Live(key) => Update::Live(key.clone(), source.live(key)),
                Subscription::Trajectories(at) => {
                    Update::Trajectories(at.clone(), source.trajectories(at))
                }
                Subscription::Curation => Update::Curation(source.curation()),
                Subscription::Refinement(key) => {
                    Update::Refinement(key.clone(), source.refinement(key))
                }
                Subscription::Datasets(run) => Update::Datasets(run.clone(), source.datasets(run)),
                Subscription::Records(at) => Update::Records(at.clone(), source.records(at)),
                Subscription::TrialRecords(key) => {
                    Update::TrialRecords(key.clone(), source.trial_records(key))
                }
                Subscription::Snapshots => Update::Snapshots(source.snapshots()),
                Subscription::SnapshotRecords(at) => {
                    Update::SnapshotRecords(at.clone(), source.snapshot_records(at))
                }
                Subscription::Conversation(key) => match source.conversation(key, 0, 10_000) {
                    Ok(page) => Update::ConversationPart {
                        key: key.clone(),
                        from: 0,
                        steps: page.steps,
                        total: page.total,
                    },
                    Err(e) => Update::ConversationFailed(key.clone(), e),
                },
            };
            s.model.apply(update);
        }
        s.event(Event::Data);
    }
}

#[test]
fn from_the_release_the_workbench_reaches_a_records_step_its_tool_call_and_its_grade() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root)
        .with_services(demo::services(&project.root).unwrap());
    let run = RunId(demo::RUN.into());
    let mut s = Session::new(Model::default());
    read_all(&mut s, &source);

    // The finished run (listed last), its models, the release.
    s.keys(&[Key::ch('G')]);
    read_all(&mut s, &source);
    assert_eq!(s.state.location.run.as_ref(), Some(&run));
    s.keys(&[Key::ch('7')]);
    read_all(&mut s, &source);
    assert_eq!(s.state.view(), View::Models);
    let observed = source.observation(&run).unwrap();
    let release = observed
        .models
        .iter()
        .find(|m| m.kind == ModelKind::Release)
        .unwrap();
    let trained = release
        .trained
        .clone()
        .expect("a release row says what trained it")
        .expect("the demo's release promoted its candidate");
    assert_eq!(trained.dataset, "sft");
    let stored = observed
        .models
        .iter()
        .filter(|m| m.kind == ModelKind::Stored);
    for row in stored {
        let why = row.trained.clone().unwrap().unwrap_err();
        assert!(why.contains("names no factory run"), "{why}");
    }
    let wanted = Some(RowId::Model(release.stage.clone()));
    s.keys(&[Key::ch('g')]);
    for _ in 0..observed.models.len() {
        if s.selected(Pane::Models) == wanted {
            break;
        }
        s.keys(&[Key::ch('j')]);
    }
    assert_eq!(s.selected(Pane::Models), wanted);

    // Enter: the dataset the release names, its records in focus.
    s.keys(&[ENTER]);
    read_all(&mut s, &source);
    assert_eq!(s.state.view(), View::Datasets);
    assert_eq!(
        s.selected(Pane::Datasets),
        Some(RowId::Dataset(trained.dataset.clone()))
    );
    assert_eq!(s.state.focus, Pane::Records);
    assert_eq!(s.state.record_split, RecordSplit::Train);
    let Some(RowId::Record(line)) = s.selected(Pane::Records) else {
        panic!("a record is selected: {:?}", s.selected(Pane::Records));
    };

    // The record: the one trial it was made from, its grade in its row.
    let run_dir = project.root.join(demo::RUN);
    let expected = query::supervised_step(&run_dir, &trained.dataset, Split::Train, line, 0)
        .expect("the record's first supervised message and its step");
    s.keys(&[ENTER]);
    read_all(&mut s, &source);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(
        s.state.location.stage.as_deref(),
        Some(expected.pass.as_str())
    );
    let attempt = expected.trial.trial.attempt;
    let index = expected.slot.rsplit('/').next().unwrap();
    assert_eq!(
        s.state.pane(Pane::Trials).filter.as_deref(),
        Some(
            format!(
                "task={} slot={index} attempt={attempt}",
                expected.trial.trial.task
            )
            .as_str()
        )
    );
    let Some(RowId::Trial(key)) = s.selected(Pane::Trials) else {
        panic!("the trial is selected");
    };
    assert_eq!(key.attempt, attempt);
    let row = splinter_app::project::selected_trial(&s.state, &s.model).unwrap();
    assert_eq!(row.passed, expected.trial.trial.grade.passed, "its grade");

    // Its conversation: the step the record's message renders, marked, with
    // its tool calls.
    s.keys(&[ENTER]);
    read_all(&mut s, &source);
    assert_eq!(s.state.view(), View::Conversation);
    let conversation = s.model.conversations.get(&key).unwrap();
    let step = conversation
        .steps
        .iter()
        .find(|st| st.id == expected.step.step_id.to_string())
        .expect("the step is in the conversation");
    assert!(!expected.step.tool_calls.is_empty(), "{expected:?}");
    assert_eq!(
        step.calls.iter().map(|c| &c.id).collect::<Vec<_>>(),
        expected
            .step
            .tool_calls
            .iter()
            .map(|c| &c.id)
            .collect::<Vec<_>>()
    );
    let mark = format!("supervised in {} train#{line}", trained.dataset);
    let lines = splinter_app::project::conversation_view(&s.state, &s.model);
    assert!(
        lines
            .iter()
            .any(|l| l.step == step.index && l.text.contains(&mark)),
        "{mark}: {:?}",
        lines.iter().map(|l| &l.text).collect::<Vec<_>>()
    );
}
