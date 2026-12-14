// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: the project's dataset snapshots are rows of the Datasets view
//! beside a run's datasets. Over the demo project a snapshot is read with
//! what it was built from and its records are paged with the trial each was
//! made from, named by its run. Through the reducer a snapshot row shows its
//! provenance (sources, policy, annotation revision, seed, split, checks)
//! and pages its records in the records pane, and a record leads to its
//! trial in its own run.

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::menu::MenuAction;
use splinter_app::model::{
    RecordPage, RecordRow, RecordSplit, RunId, SnapshotCheck, SnapshotCuration, SnapshotRecordsAt,
    SnapshotSource, SnapshotSummary,
};
use splinter_app::project::datasets::{provenance, rows, Fall};
use splinter_app::read::{ProjectSource, RunDirectories, SNAPSHOT_RECORD_PAGE};
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::Subscription;

use crate::datasets::dataset;
use crate::fixture::{model, run_id, Session, ENTER, RUN, STAGE};

#[test]
fn a_snapshot_reads_with_its_provenance_and_its_records_name_their_trials() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let id = demo::snapshot::snapshot(&project).unwrap();
    let source = RunDirectories::discover(&project.root)
        .with_services(demo::services(&project.root).unwrap());

    let all = source.snapshots().unwrap();
    let [snapshot] = all.as_slice() else {
        panic!("one snapshot was built: {all:?}");
    };
    assert_eq!(snapshot.id, id);
    assert_eq!(snapshot.name, demo::snapshot::SNAPSHOT);
    assert_eq!(snapshot.objective, "sft");
    assert_eq!(snapshot.seed, 3);
    assert_eq!(
        (snapshot.train, snapshot.validation),
        (1, 0),
        "{snapshot:?}"
    );
    assert!(
        snapshot
            .sources
            .iter()
            .all(|s| s.run == RunId(demo::RUN.into())),
        "{:?}",
        snapshot.sources
    );
    assert!(!snapshot.sources.is_empty());
    assert!(!snapshot.checks.is_empty());
    assert!(
        snapshot.checks.iter().all(|c| c.passed),
        "{:?}",
        snapshot.checks
    );
    assert_eq!(snapshot.split, None, "the specification states no split");

    // Its records page with the trial each came from, in its own run.
    let at = |split, offset| SnapshotRecordsAt {
        snapshot: id.clone(),
        split,
        offset,
    };
    let page = source.snapshot_records(&at(RecordSplit::Train, 0)).unwrap();
    assert_eq!(page.total, snapshot.train);
    let validation = source
        .snapshot_records(&at(RecordSplit::Validation, 0))
        .unwrap();
    assert_eq!(validation.total, snapshot.validation);
    assert!(source
        .snapshot_records(&at(RecordSplit::Train, 0))
        .is_ok_and(|p| p.records.len() as u64 <= SNAPSHOT_RECORD_PAGE));
    let record = &page.records[0];
    let (run, stage) = record.pass.as_deref().unwrap().rsplit_once('/').unwrap();
    assert_eq!(run, demo::RUN, "the pass names the run as the project does");
    let task = record.task.clone().unwrap();
    let trials = source.trials(&RunId(run.into()), stage).unwrap();
    assert!(
        trials.iter().any(|t| t.key.task == task),
        "{task} is a trial of {run}/{stage}"
    );
    assert!(!record.supervised.is_empty());

    // Nothing but the id names a snapshot: another is not found.
    let none = at(RecordSplit::Train, 0);
    assert!(source
        .snapshot_records(&SnapshotRecordsAt {
            snapshot: "00".repeat(32),
            ..none
        })
        .is_err());
}

fn summary(id: &str, name: &str, run: &str) -> SnapshotSummary {
    SnapshotSummary {
        id: id.into(),
        name: name.into(),
        objective: "sft".into(),
        projection: "native-sft".into(),
        target: "brain:student".into(),
        train: 450,
        validation: 12,
        created: "2026-12-01T10:20:30Z".into(),
        sources: vec![SnapshotSource {
            run: RunId(run.into()),
            stage: STAGE.into(),
            product: "0123456789ab".into(),
            slots: Vec::new(),
        }],
        curation: Some(SnapshotCuration {
            policy: "careful".into(),
            version: 2,
            accepted: 17,
        }),
        annotations: Some("aabbccddeeff".into()),
        reviews: None,
        // seed: a seed the snapshot summary shows; nothing is drawn from it.
        seed: 9,
        split: Some("20% of the groups, by task".into()),
        held_out: vec!["train/c".into()],
        trainer: Some("brain 1".into()),
        checks: vec![
            SnapshotCheck {
                check: "schema".into(),
                passed: true,
                note: None,
            },
            SnapshotCheck {
                check: "leakage".into(),
                passed: false,
                note: Some("one task is in the evaluation".into()),
            },
        ],
    }
}

fn record_page(offset: u64, pass: &str) -> RecordPage {
    RecordPage {
        records: (offset..offset + 3)
            .map(|line| RecordRow {
                line,
                pass: Some(pass.into()),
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

const FIRST: &str = "3f9a1c2b4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8";
const SECOND: &str = "ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12";

fn at(id: &str, offset: u64) -> SnapshotRecordsAt {
    SnapshotRecordsAt {
        snapshot: id.into(),
        split: RecordSplit::Train,
        offset,
    }
}

fn session() -> Session {
    let mut fixture = model();
    fixture
        .datasets
        .insert(run_id(), Slot::Ready(vec![dataset()]));
    fixture.snapshots = Slot::Ready(vec![
        summary(FIRST, "both", RUN),
        summary(SECOND, "other", "runs/beta"),
    ]);
    let local = format!("{RUN}/{STAGE}");
    fixture
        .snapshot_records
        .insert(at(FIRST, 0), Slot::Ready(record_page(0, &local)));
    fixture.snapshot_records.insert(
        at(FIRST, SNAPSHOT_RECORD_PAGE),
        Slot::Ready(record_page(SNAPSHOT_RECORD_PAGE, &local)),
    );
    fixture.snapshot_records.insert(
        at(SECOND, 0),
        Slot::Ready(record_page(0, "runs/gone/local")),
    );
    let mut s = Session::new(fixture);
    s.keys(&[Key::ch('9')]);
    s
}

#[test]
fn snapshots_are_rows_beside_the_runs_datasets_and_name_what_each_is() {
    let s = session();
    assert_eq!(s.state.view(), View::Datasets);
    assert!(s.subscribed().contains(&Subscription::Snapshots));
    let all = rows(&s.state, &s.model);
    let ids: Vec<RowId> = all.iter().map(|r| r.id.clone()).collect();
    assert_eq!(
        ids,
        [
            RowId::Dataset("sft".into()),
            RowId::Snapshot(FIRST.into()),
            RowId::Snapshot(SECOND.into()),
        ]
    );
    let snapshot = &all[1];
    assert_eq!(snapshot.name, "both");
    assert_eq!(snapshot.digest.as_deref(), Some("3f9a1c2b4d5e"));
    assert_eq!(snapshot.created.as_deref(), Some("2026-12-01"));
    assert_eq!(snapshot.sources, Some(1));
    assert_eq!(
        snapshot.excluded, None,
        "a snapshot keeps only what it admitted: its exclusions are not measured"
    );
}

#[test]
fn a_snapshot_shows_its_provenance_and_pages_its_records() {
    let mut s = session();
    s.keys(&[Key::ch('j')]);
    assert_eq!(
        s.selected(Pane::Datasets),
        Some(RowId::Snapshot(FIRST.into()))
    );
    assert!(s
        .subscribed()
        .contains(&Subscription::SnapshotRecords(at(FIRST, 0))));

    let text: Vec<String> = provenance(&summary(FIRST, "both", RUN))
        .into_iter()
        .filter_map(|f| match f {
            Fall::Fact(_, text, _) => Some(text),
            _ => None,
        })
        .collect();
    let has = |needle: &str| text.iter().any(|l| l.contains(needle));
    assert!(has(&format!("source {RUN}/{STAGE}")), "{text:?}");
    assert!(has("policy careful v2: 17 accepted"), "{text:?}");
    assert!(has("annotation revision aabbccddeeff"), "{text:?}");
    assert!(has("review revision: none honoured"), "{text:?}");
    assert!(has("seed 9"), "{text:?}");
    assert!(has("split: 20% of the groups, by task"), "{text:?}");
    assert!(has("held out: train/c"), "{text:?}");
    assert!(has("checks: 1 of 2 passed"), "{text:?}");
    assert!(
        has("leakage FAILED (one task is in the evaluation)"),
        "{text:?}"
    );

    // Enter opens its records, which page on and back like a run's.
    s.keys(&[ENTER]);
    assert_eq!(s.state.focus, Pane::Records);
    assert_eq!(s.selected(Pane::Records), Some(RowId::Record(0)));
    s.keys(&[Key::ch(']')]);
    assert!(s.subscribed().contains(&Subscription::SnapshotRecords(at(
        FIRST,
        SNAPSHOT_RECORD_PAGE
    ))));
    assert_eq!(
        s.selected(Pane::Records),
        Some(RowId::Record(SNAPSHOT_RECORD_PAGE))
    );
    s.keys(&[Key::ch('[')]);
    assert!(s
        .subscribed()
        .contains(&Subscription::SnapshotRecords(at(FIRST, 0))));
    // The run's own dataset pages apart: its offset is its own.
    s.keys(&[Key::ch('h'), Key::ch('h'), Key::ch('k')]);
    assert_eq!(
        s.selected(Pane::Datasets),
        Some(RowId::Dataset("sft".into()))
    );
}

#[test]
fn a_snapshot_record_leads_to_its_trial_in_its_own_run() {
    let mut s = session();
    s.keys(&[Key::ch('j'), ENTER, ENTER]);
    assert_eq!(s.state.view(), View::Trials);
    assert_eq!(s.state.location.run, Some(run_id()));
    assert_eq!(s.state.location.stage.as_deref(), Some(STAGE));
    assert_eq!(
        s.state.pane(Pane::Trials).filter.as_deref(),
        Some("task=train/a slot=0")
    );

    // A run the project no longer lists is said, and nothing moves.
    let mut gone = session();
    gone.keys(&[Key::ch('j'), Key::ch('j'), ENTER, ENTER]);
    assert_eq!(gone.state.view(), View::Datasets);
    let notice = gone.state.notice.as_ref().unwrap();
    assert!(
        notice.error && notice.text.contains("runs/gone"),
        "{notice:?}"
    );
}

#[test]
fn a_snapshot_is_exported_not_reviewed() {
    let mut s = session();
    s.state.read_only = false;
    s.keys(&[Key::ch('j'), Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    assert!(menu
        .items
        .iter()
        .any(|i| i.action == MenuAction::SnapshotExport));
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::SnapshotExport)
        .unwrap();
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
    let Mode::Command { text } = &s.state.mode else {
        panic!("no command line: {:?}", s.state.mode);
    };
    assert_eq!(text, "snapshot-export 3f9a1c2b4d5e ");

    // Its records lead to trials and offer no review.
    s.state.mode = Mode::Normal;
    s.keys(&[ENTER, Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    assert_eq!(
        menu.items.iter().map(|i| i.action).collect::<Vec<_>>(),
        [MenuAction::Open]
    );
}

#[test]
fn a_snapshots_record_goes_to_the_trial_it_names_with_its_task() {
    use splinter_app::control::{Outcome, Request};
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let id = demo::snapshot::snapshot(&project).unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the intervals' seed of a control no interval is read through.
    let control = demo::control(&project.root, &base, None, 5).unwrap();
    let short = id[..12].to_owned();

    let outcome = control.perform(&Request::SnapshotRecord {
        id: short.clone(),
        split: "train".into(),
        line: 0,
    });
    let Outcome::Trial {
        run,
        stage,
        task,
        slot,
        ..
    } = outcome
    else {
        panic!("{outcome:?}");
    };
    assert_eq!(
        (run.0.as_str(), stage.as_str(), task.as_str()),
        (demo::RUN, "local", "train/001-first")
    );
    assert_eq!(slot.as_deref(), Some("0"));

    // A line the snapshot does not hold is refused, naming it.
    let refused = control.perform(&Request::SnapshotRecord {
        id: short,
        split: "train".into(),
        line: 7,
    });
    assert!(
        format!("{refused:?}").contains("no train record 7"),
        "{refused:?}"
    );
}
