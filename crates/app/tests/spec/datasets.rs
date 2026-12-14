// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the datasets view and where a record came from. Over the demo
//! project a run's dataset reads with its filtering waterfall, its
//! exclusions by reason with the trials each excluded, and its records by
//! page with their provenance; a trial names the records it became and the
//! messages of each that are supervised. Through the reducer a reason
//! unfolds into its trials, an excluded trial or a record leads to the
//! trials it came from, and the records page on and back. The dataset
//! builder opens on the run in focus, or on the trials marked, as a
//! specification beside its YAML; a snapshot's record leads to the trial
//! it was made from in its own run.

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{
    DatasetSummary, ExcludedTrial, RecordPage, RecordRow, RecordSplit, RecordsAt, RunId,
};
use splinter_app::project::datasets::became;
use splinter_app::read::{ProjectSource, RunDirectories, RECORD_PAGE};
use splinter_app::value::Slot;
use splinter_app::{Event, Subscription, Update};

use crate::fixture::{model, run_id, Session, ENTER, STAGE};

#[test]
fn a_dataset_reads_as_its_waterfall_exclusions_and_records_with_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root);
    let run = RunId(demo::RUN.into());

    let datasets = source.datasets(&run).unwrap();
    let sft = datasets.iter().find(|d| d.stage == "sft").unwrap();
    assert!(!sft.waterfall.is_empty());
    assert!(sft.train.is_some_and(|n| n > 0), "{sft:?}");
    let excluded: u64 = sft.exclusions.iter().map(|(_, n)| n).sum();
    assert_eq!(
        excluded as usize,
        sft.excluded.len(),
        "every excluded trial is listed with its reason"
    );
    assert!(sft
        .excluded
        .iter()
        .all(|t| sft.exclusions.iter().any(|(r, _)| r == &t.reason)));

    let page = source
        .records(&RecordsAt {
            run: run.clone(),
            dataset: "sft".into(),
            split: RecordSplit::Train,
            offset: 0,
        })
        .unwrap();
    assert_eq!(page.total, sft.train.unwrap());
    let record = &page.records[0];
    assert!(record.task.is_some() && record.pass.is_some(), "{record:?}");
    assert!(!record.supervised.is_empty());

    // The trial a record came from names the record and its supervision.
    let pass = record.pass.clone().unwrap();
    let task = record.task.clone().unwrap();
    let trial = source
        .trials(&run, &pass)
        .unwrap()
        .into_iter()
        .find(|t| t.key.task == task && t.passed == Some(true))
        .unwrap();
    let found = source.trial_records(&trial.key).unwrap();
    assert!(
        found
            .records
            .iter()
            .any(|r| r.dataset == "sft" && !r.supervised.is_empty()),
        "{found:?}"
    );
    let mut model = splinter_app::Model::default();
    model.apply(Update::TrialRecords(trial.key.clone(), Ok(found.clone())));
    assert!(became(&model, &trial.key)
        .unwrap()
        .starts_with("became sft train#"));

    // The steps of its conversation that became supervision are marked.
    let steps: Vec<u64> = found.records.iter().flat_map(|r| r.steps.clone()).collect();
    assert!(
        !steps.is_empty(),
        "the projection names its supervised steps"
    );
    let page = source.conversation(&trial.key, 0, 10_000).unwrap();
    model.apply(Update::ConversationPart {
        key: trial.key.clone(),
        from: 0,
        steps: page.steps.clone(),
        total: page.total,
    });
    let mut state = splinter_app::State::new(true);
    state.size = (160, 60);
    state.location.view = View::Conversation;
    state.location.trial = Some(trial.key.clone());
    let lines = splinter_app::project::conversation_view(&state, &model);
    let marked: Vec<usize> = lines
        .iter()
        .filter(|l| l.text.contains("supervised in sft"))
        .map(|l| l.step)
        .collect();
    let want: Vec<usize> = page
        .steps
        .iter()
        .filter(|s| steps.iter().any(|id| id.to_string() == s.id))
        .map(|s| s.index)
        .collect();
    assert!(!want.is_empty());
    assert_eq!(marked, want);
}

pub fn dataset() -> DatasetSummary {
    DatasetSummary {
        stage: "sft".into(),
        objective: "sft".into(),
        projection: "native-sft".into(),
        admission: "verified-success".into(),
        target: "brain:student".into(),
        train: Some(450),
        validation: Some(10),
        waterfall: vec![("raw_trials".into(), 500), ("graded_successes".into(), 460)],
        exclusions: vec![("not_a_success:failed".into(), 2)],
        excluded: vec![
            ExcludedTrial {
                pass: STAGE.into(),
                slot: format!("{STAGE}/train/b/1"),
                task: "train/b".into(),
                reason: "not_a_success:failed".into(),
                detail: "it failed".into(),
            },
            ExcludedTrial {
                pass: STAGE.into(),
                slot: format!("{STAGE}/train/c/0"),
                task: "train/c".into(),
                reason: "not_a_success:failed".into(),
                detail: "it failed".into(),
            },
        ],
        excluded_unread: 0,
    }
}

fn page(offset: u64) -> RecordPage {
    RecordPage {
        records: (offset..offset + 3)
            .map(|line| RecordRow {
                line,
                pass: Some(STAGE.into()),
                slot: Some(format!("{STAGE}/train/a/0")),
                task: Some("train/a".into()),
                messages: 3,
                supervised: vec![2],
                attempt: None,
                request: "edit the file".into(),
                reviews: Vec::new(),
            })
            .collect(),
        offset,
        total: 450,
    }
}

#[test]
fn a_reason_unfolds_into_its_trials_and_a_record_leads_to_where_it_came_from() {
    let mut fixture = model();
    fixture
        .datasets
        .insert(run_id(), Slot::Ready(vec![dataset()]));
    let at = |offset| RecordsAt {
        run: run_id(),
        dataset: "sft".into(),
        split: RecordSplit::Train,
        offset,
    };
    fixture.records.insert(at(0), Slot::Ready(page(0)));
    fixture
        .records
        .insert(at(RECORD_PAGE), Slot::Ready(page(RECORD_PAGE)));
    let mut s = Session::new(fixture);
    s.keys(&[Key::ch('9')]);
    assert_eq!(s.state.view(), View::Datasets);
    assert!(s.subscribed().contains(&Subscription::Datasets(run_id())));
    assert!(s.subscribed().contains(&Subscription::Records(at(0))));

    // The waterfall: two steps, then the reason; Enter unfolds it.
    s.keys(&[ENTER]);
    assert_eq!(s.state.focus, Pane::Waterfall);
    s.keys(&[Key::ch('G'), ENTER]);
    assert_eq!(
        s.selected(Pane::Waterfall),
        Some(RowId::Exclusion("not_a_success:failed".into()))
    );
    s.keys(&[Key::ch('G')]);
    assert_eq!(
        s.selected(Pane::Waterfall),
        Some(RowId::Excluded(format!("{STAGE}/{STAGE}/train/c/0")))
    );
    // An excluded trial: its task's trials, the slot picked out.
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(s.state.location.stage.as_deref(), Some(STAGE));
    assert_eq!(
        s.state.pane(Pane::Trials).filter.as_deref(),
        Some("task=train/c slot=0")
    );
    assert!(s.state.pane(Pane::Trials).selected.is_some());

    // Back; the records page on and back, and a record leads to its trials.
    s.keys(&[Key::ctrl('o'), Key::ch('l'), Key::ch('l')]);
    assert_eq!(s.state.focus, Pane::Records);
    s.keys(&[Key::ch(']')]);
    assert!(s
        .subscribed()
        .contains(&Subscription::Records(at(RECORD_PAGE))));
    assert_eq!(s.selected(Pane::Records), Some(RowId::Record(RECORD_PAGE)));
    s.keys(&[Key::ch('[')]);
    assert!(s.subscribed().contains(&Subscription::Records(at(0))));
    s.keys(&[Key::ch('v')]);
    assert_eq!(s.state.record_split, RecordSplit::Validation);
    s.keys(&[Key::ch('v'), ENTER]);
    s.event(Event::Data);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(
        s.state.pane(Pane::Trials).filter.as_deref(),
        Some("task=train/a slot=0")
    );
}

#[test]
fn a_dataset_opens_the_training_form_a_fork_of_its_run_is_started_from() {
    let mut fixture = model();
    fixture
        .datasets
        .insert(run_id(), Slot::Ready(vec![dataset()]));
    let mut s = Session::new(fixture);
    s.keys(&[Key::ch('9')]);
    assert_eq!(s.state.view(), View::Datasets);
    // A read-only session says how it is done instead.
    s.keys(&[Key::ch('m')]);
    let splinter_app::state::Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let train = menu
        .items
        .iter()
        .find(|i| i.action == splinter_app::menu::MenuAction::Train)
        .unwrap();
    assert!(
        train
            .disabled
            .as_deref()
            .is_some_and(|why| why.contains("splinter dataset train runs/alpha sft")),
        "{train:?}"
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    s.state.read_only = false;
    s.keys(&[Key::ch('m'), ENTER]);
    let opened: Vec<_> = s
        .effects
        .iter()
        .filter_map(|e| match e {
            splinter_app::Effect::Control(splinter_app::control::Request::OpenDocument(kind)) => {
                Some(kind.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        opened,
        [splinter_app::document::DocumentKind::Training {
            run: "runs/alpha".into(),
            dataset: "sft".into(),
        }]
    );
}

fn opened_documents(s: &Session) -> Vec<splinter_app::document::DocumentKind> {
    s.effects
        .iter()
        .filter_map(|e| match e {
            splinter_app::Effect::Control(splinter_app::control::Request::OpenDocument(kind)) => {
                Some(kind.clone())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn the_dataset_builder_opens_on_the_run_or_the_marked_trials_and_a_record_leads_to_its_trial() {
    use splinter_app::document::{DocumentKind, SpecSourceAsk};
    let mut fixture = model();
    fixture
        .datasets
        .insert(run_id(), Slot::Ready(vec![dataset()]));
    let mut s = Session::new(fixture);
    s.state.read_only = false;
    s.keys(&[Key::ch('9'), Key::ch('m'), Key::ch('j'), ENTER]);
    assert_eq!(
        opened_documents(&s),
        [DocumentKind::DatasetSpec {
            file: None,
            sources: vec![SpecSourceAsk {
                run: "runs/alpha".into(),
                stage: None,
                slots: Vec::new(),
            }],
        }]
    );

    // From the trials: the marked ones, by their slots.
    s.effects.clear();
    s.state.mode = splinter_app::state::Mode::Normal;
    s.keys(&[Key::ch('2')]);
    s.state.focus = Pane::Trials;
    s.event(Event::Data);
    s.keys(&[Key::ch('c'), Key::ch('j'), Key::ch('c'), Key::ch('m')]);
    let splinter_app::state::Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let at = menu
        .items
        .iter()
        .position(|i| i.action == splinter_app::menu::MenuAction::BuildDataset)
        .unwrap();
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
    let opened = opened_documents(&s);
    let [DocumentKind::DatasetSpec { sources, .. }] = opened.as_slice() else {
        panic!("{:?}", opened_documents(&s));
    };
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0].stage.as_deref(), Some(STAGE));
    assert_eq!(sources[0].slots.len(), 2);
    assert!(sources[0].slots[0].starts_with(&format!("{STAGE}/")));

    // A snapshot's record goes to the trial it was made from.
    s.state.mode = splinter_app::state::Mode::Normal;
    s.keys(&[Key::ch(':')]);
    s.typed("record 3f9a1c train 0");
    s.keys(&[ENTER]);
    assert!(s.effects.iter().any(|e| matches!(
        e,
        splinter_app::Effect::Control(splinter_app::control::Request::SnapshotRecord {
            line: 0,
            ..
        })
    )));
    s.event(Event::Controlled(splinter_app::control::Outcome::Trial {
        run: run_id(),
        stage: STAGE.into(),
        task: "train/a".into(),
        slot: Some("0".into()),
        notice: "made from train/a".into(),
    }));
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(s.state.location.run, Some(run_id()));
    assert_eq!(
        s.state.pane(Pane::Trials).filter.as_deref(),
        Some("task=train/a slot=0")
    );
}
