// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches where the tasks a
// model learns from are first-class objects beside the runs that used them,
// for its clients. If your team needs expertise in authoring agent tasks,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the Tasks view (`t`) lists the project's tasks independently of
//! runs, filtered and sorted as every table is; the selected task's attempts
//! across runs are listed below it, each opening its conversation, and back
//! returns to the task as it was left. A task is marked with `c`; its menu
//! shows its attempts and plays it where an interactive stage holds one,
//! and says why it cannot otherwise.

use std::collections::BTreeMap;

use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::menu::{Menu, MenuAction};
use splinter_app::model::{
    CollectionRow, Inventory, Model, ProposalRow, ProposalStanding, RunId, TaskAttempt, TaskRow,
    TrialKey,
};
use splinter_app::state::Mode;
use splinter_app::value::{Reading, Slot};
use splinter_app::{Effect, Subscription};

use crate::fixture::{self, Session, BACK, ENTER, RUN, STAGE};

pub fn proposal(digest: &str, id: &str, standing: ProposalStanding) -> ProposalRow {
    ProposalRow {
        proposal: format!("{digest}0123456789abcdef"),
        id: id.into(),
        family: Some("text".into()),
        origin: "../harbor".into(),
        standing,
        path: format!("records/proposals/{digest}/task"),
    }
}

pub fn task(id: &str, family: Option<&str>, attempts: u64, passes: u64) -> TaskRow {
    TaskRow {
        collection: "vim".into(),
        collection_file: "collections/vim.yaml".into(),
        manifest: None,
        id: id.into(),
        name: format!("vim/{id}"),
        family: family.map(str::to_owned),
        split: id.split_once('/').map(|(s, _)| s.to_owned()),
        revision: "0123456789ab".into(),
        validation: None,
        attempts: Reading::Measured(attempts),
        passes: Reading::Measured(passes),
    }
}

fn attempt(run: &str, stage: &str, task: &str, slot: u32, passed: bool) -> TaskAttempt {
    TaskAttempt {
        trial: TrialKey {
            run: RunId(run.into()),
            stage: stage.into(),
            pass: stage.into(),
            task: task.into(),
            slot,
            attempt: 0,
        },
        status: "graded".into(),
        passed: Some(passed),
        has_trace: true,
        review: None,
        interactive: stage == "played",
    }
}

/// The fixture's model with an inventory of three tasks: two attempts of
/// `train/a` in the fixture's run, one of `train/b` in an interactive stage
/// of another run, none of `train/c`.
pub fn with_tasks() -> Model {
    let mut model = fixture::model();
    model.inventory = Slot::Ready(Inventory {
        collections: vec![CollectionRow {
            file: "collections/vim.yaml".into(),
            name: Some("vim".into()),
            tasks: 3,
            error: None,
        }],
        tasks: vec![
            task("train/a", Some("files"), 2, 1),
            task("train/b", None, 1, 1),
            task("train/c", Some("files"), 0, 0),
        ],
        attempts: BTreeMap::from([
            (
                "train/a".to_owned(),
                vec![
                    attempt(RUN, STAGE, "train/a", 0, true),
                    attempt(RUN, STAGE, "train/a", 1, false),
                ],
            ),
            (
                "train/b".to_owned(),
                vec![attempt("runs/beta", "played", "train/b", 0, true)],
            ),
        ]),
        awaiting_review: Reading::Measured(3),
        unread: Vec::new(),
        proposals: vec![
            proposal("aa11", "train/sort", ProposalStanding::Proposed),
            proposal(
                "bb22",
                "train/old",
                ProposalStanding::Admitted("collections/vim.yaml:train/a".into()),
            ),
        ],
        proposals_unread: None,
    });
    model
}

fn ids(s: &Session, pane: Pane) -> Vec<RowId> {
    splinter_app::project::row_ids(&s.state, &s.model, pane)
}

fn row(id: &str) -> RowId {
    RowId::Task("vim".into(), id.into())
}

fn open_menu(s: &mut Session) -> Menu {
    s.keys(&[Key::ch('m')]);
    match &s.state.mode {
        Mode::Menu(menu) => menu.clone(),
        other => panic!("no menu: {other:?}"),
    }
}

fn why(menu: &Menu, action: MenuAction) -> Option<String> {
    menu.items
        .iter()
        .find(|i| i.action == action)
        .unwrap_or_else(|| panic!("{action:?} in {menu:?}"))
        .disabled
        .clone()
}

#[test]
fn tasks_are_listed_filtered_and_sorted_and_an_attempt_opens_its_conversation() {
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('t')]);
    assert_eq!(s.state.view(), View::Tasks);
    assert!(s.subscribed().contains(&Subscription::Inventory));
    assert_eq!(
        ids(&s, Pane::Tasks),
        [row("train/a"), row("train/b"), row("train/c")]
    );

    // Filtered by family, then sorted by attempts, most first.
    s.keys(&[Key::ch(':')]);
    s.typed("filter family:files");
    s.keys(&[ENTER]);
    assert_eq!(ids(&s, Pane::Tasks), [row("train/a"), row("train/c")]);
    s.keys(&[Key::ch(':')]);
    s.typed("sort attempts asc");
    s.keys(&[ENTER]);
    assert_eq!(ids(&s, Pane::Tasks), [row("train/c"), row("train/a")]);
    s.keys(&[Key::ch(':')]);
    s.typed("filter");
    s.keys(&[ENTER, Key::ch(':')]);
    s.typed("sort task");
    s.keys(&[ENTER, Key::ch('g'), Key::ch('g')]);

    // The selected task's attempts across runs.
    assert_eq!(s.selected(Pane::Tasks), Some(row("train/a")));
    let a0 = fixture::key("train/a", 0);
    assert_eq!(
        ids(&s, Pane::TaskAttempts),
        [
            RowId::Trial(a0.clone()),
            RowId::Trial(fixture::key("train/a", 1))
        ]
    );
    s.keys(&[ENTER]);
    assert_eq!(s.state.focus, Pane::TaskAttempts);
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Conversation);
    assert_eq!(s.state.location.trial, Some(a0.clone()));
    assert_eq!(s.state.location.run, Some(fixture::run_id()));
    assert_eq!(s.state.location.stage.as_deref(), Some(STAGE));

    // Back finds the task as it was left.
    s.keys(&[BACK]);
    assert_eq!(s.state.view(), View::Tasks);
    assert_eq!(s.selected(Pane::Tasks), Some(row("train/a")));
}

#[test]
fn a_task_is_marked_and_played_where_an_interactive_stage_holds_it() {
    let mut s = Session::new(with_tasks());
    s.state.read_only = false;
    s.keys(&[Key::ch('t'), Key::ch('c')]);
    assert!(s.state.marked_tasks.contains(&row("train/a")));
    s.keys(&[Key::ch('c')]);
    assert!(s.state.marked_tasks.is_empty());

    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::Open), None, "its attempts");
    let play = why(&menu, MenuAction::Play).expect("train/a has no interactive attempt");
    assert!(play.contains("interactive"), "{play}");
    s.keys(&[Key::ch('q'), Key::ch('j')]);

    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::Play), None);
    let at = menu
        .items
        .iter()
        .position(|i| i.action == MenuAction::Play)
        .unwrap();
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
    assert_eq!(
        s.effects.last(),
        Some(&Effect::Play {
            run: RunId("runs/beta".into()),
            stage: "played".into(),
            task: "train/b".into(),
        })
    );

    // A read-only session plays nothing.
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('t'), Key::ch('j')]);
    let menu = open_menu(&mut s);
    assert!(why(&menu, MenuAction::Play)
        .unwrap()
        .starts_with("read-only session; `splinter play"));
}

#[test]
fn the_demo_project_inventories_its_tasks_with_their_attempts_across_runs() {
    use splinter_app::demo;
    use splinter_app::read::{ProjectSource, RunDirectories};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    // A collection no task has joined yet, and one that does not load.
    std::fs::create_dir_all(project.root.join("tasks/empty")).unwrap();
    std::fs::write(
        project.root.join("collections/empty.yaml"),
        "schema: splinter.collection/v1\nname: empty\nroot: tasks/empty\n",
    )
    .unwrap();
    std::fs::write(project.root.join("collections/broken.yaml"), "name: [\n").unwrap();
    std::fs::write(
        project.root.join("collections/rootless.yaml"),
        "schema: splinter.collection/v1\nname: rootless\nroot: tasks/none\n",
    )
    .unwrap();
    let source = RunDirectories::discover(&project.root);
    let inventory = source.inventory().unwrap();

    let files: Vec<(&str, usize, bool)> = inventory
        .collections
        .iter()
        .map(|c| (c.file.as_str(), c.tasks, c.error.is_some()))
        .collect();
    // A file that is no collection is none; one that does not load says why.
    assert_eq!(files.len(), 3, "{files:?}");
    assert!(files.contains(&("collections/rootless.yaml", 0, true)));
    assert!(files.contains(&("collections/empty.yaml", 0, false)));
    let vim = inventory
        .collections
        .iter()
        .find(|c| c.file == "collections/vim.yaml")
        .unwrap();
    assert!(vim.tasks > 0 && vim.error.is_none(), "{vim:?}");

    // Each task's attempts are every trial of it across the runs.
    let first = inventory
        .tasks
        .iter()
        .find(|t| t.id == "train/001-first")
        .expect("the demo's first task");
    assert_eq!(first.revision.len(), 12);
    let mut tried = 0u64;
    let mut passed = 0u64;
    for run in source.runs().unwrap() {
        for stage in source.stages(&run.id).unwrap() {
            if !stage.has_trials || stage.sealed {
                continue;
            }
            for trial in source.trials(&run.id, &stage.key).unwrap() {
                if trial.key.task == first.id {
                    tried += 1;
                    passed += u64::from(trial.passed == Some(true));
                }
            }
        }
    }
    assert!(tried > 0);
    assert_eq!(first.attempts, Reading::Measured(tried));
    assert_eq!(first.passes, Reading::Measured(passed));
    let attempts = inventory.attempts_of(&first.id);
    assert_eq!(attempts.len() as u64, tried);
    assert!(
        attempts
            .iter()
            .any(|a| a.interactive && a.trial.run.0 == demo::PLAYED_RUN),
        "the played run's interactive stage holds it"
    );
    assert!(matches!(inventory.awaiting_review, Reading::Measured(n) if n > 0));
    assert!(inventory.unread.is_empty(), "{:?}", inventory.unread);

    // Read again unchanged, the same.
    assert_eq!(source.inventory().unwrap(), inventory);
}

#[test]
fn the_marked_tasks_else_the_selected_one_are_validated() {
    use splinter_app::control::Request;

    let mut s = Session::new(with_tasks());
    s.state.read_only = false;
    s.keys(&[Key::ch('t')]);
    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::Validate), None);
    s.keys(&[Key::ch('q'), Key::ch('V')]);
    let validate = |s: &Session| {
        s.effects.iter().rev().find_map(|e| match e {
            Effect::Control(Request::Validate { tasks }) => Some(tasks.clone()),
            _ => None,
        })
    };
    assert_eq!(
        validate(&s),
        Some(vec!["collections/vim.yaml:train/a".to_owned()])
    );
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("validating 1 task"));

    // The marked ones, whichever is selected.
    s.keys(&[
        Key::ch('c'),
        Key::ch('j'),
        Key::ch('j'),
        Key::ch('c'),
        Key::ch('k'),
    ]);
    let menu = open_menu(&mut s);
    assert!(menu
        .items
        .iter()
        .any(|i| i.label == "Validate the 2 marked tasks"));
    s.keys(&[Key::ch('q'), Key::ch('V')]);
    assert_eq!(
        validate(&s),
        Some(vec![
            "collections/vim.yaml:train/a".to_owned(),
            "collections/vim.yaml:train/c".to_owned()
        ])
    );

    // A read-only session validates nothing.
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('t'), Key::ch('V')]);
    assert_eq!(validate(&s), None);
    let menu = open_menu(&mut s);
    assert!(why(&menu, MenuAction::Validate)
        .unwrap()
        .starts_with("read-only session; `splinter tasks validate"));
}

#[test]
fn a_tasks_last_validation_is_shown_with_what_it_found_wanting() {
    use splinter_app::read::{ProjectSource, RunDirectories};
    use splinter_sdk::authoring::{self, ValidateRequest};

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("project");
    splinter_sdk::project::init(&root).unwrap();
    // A Harbor task folder without its verifier: refused from its files, so
    // no attempt is made.
    let task = root.join("tasks/train/001-bare");
    std::fs::create_dir_all(task.join("environment")).unwrap();
    std::fs::write(task.join("task.toml"), "[task]\nname = \"bare\"\n").unwrap();
    std::fs::write(task.join("instruction.md"), "Do it.\n").unwrap();
    std::fs::write(task.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    let source = RunDirectories::discover(&root);
    let before = source.inventory().unwrap();
    assert_eq!(before.tasks.len(), 1);
    assert_eq!(before.tasks[0].validation, None);

    let mut config = splinter_sdk::Config::from_vars(|_| None, &dir.path().join("home"));
    config.working_dir = root.clone();
    let validated = authoring::validate_tasks(&config, &ValidateRequest::default()).unwrap();
    assert!(!validated.all_valid());
    let mark = source.inventory().unwrap().tasks[0]
        .validation
        .clone()
        .expect("its validation is read back");
    assert!(!mark.valid && mark.current, "{mark:?}");
    assert!(
        mark.failed.iter().any(|f| f.contains("tests/test.sh")),
        "{mark:?}"
    );
}
