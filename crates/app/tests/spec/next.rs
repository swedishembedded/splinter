// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that tell a person
// what a project holds and what can be done next, for its clients. If your
// team needs expertise in operator interfaces for learning pipelines, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec: the overview opens on the project and what can be done next: its
//! tasks, the trajectories awaiting review and its configuration, each
//! leading where it is kept, then the next steps (create a task, import
//! tasks, learn from a recorded session, learn from documents), each an
//! action that is taken or says why it cannot be. An empty project opens
//! on them.

use splinter_app::control::{Outcome, RecipeEntry, Request};
use splinter_app::document::DocumentKind;
use splinter_app::form::Purpose;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::model::{AttemptRow, Inventory, LiveState, Model, Overview};
use splinter_app::state::Mode;
use splinter_app::value::{Reading, Slot};
use splinter_app::{Effect, Event, Subscription};

use crate::fixture::{Session, ENTER};
use crate::tasks::with_tasks;

fn empty_project() -> Model {
    Model {
        runs: Slot::Ready(Vec::new()),
        overview: Slot::Ready(Overview::default()),
        capabilities: Slot::Ready(Vec::new()),
        inventory: Slot::Ready(Inventory {
            awaiting_review: Reading::Measured(0),
            ..Inventory::default()
        }),
        ..Model::default()
    }
}

fn requests(s: &Session, from: usize) -> Vec<Request> {
    s.effects[from..]
        .iter()
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r.clone()),
            _ => None,
        })
        .collect()
}

/// Selects the overview's row `name` and opens it.
fn open(s: &mut Session, name: &'static str) {
    s.state.focus = Pane::Next;
    s.state.pane_mut(Pane::Next).selected = Some(RowId::Next(name));
    s.keys(&[ENTER]);
}

#[test]
fn an_empty_project_opens_on_what_can_be_done_next() {
    let mut s = Session::new(empty_project());
    s.state.read_only = false;
    // A session over a project without runs opens on the overview.
    assert_eq!(s.state.view(), View::Overview);
    assert_eq!(s.state.focus, Pane::Next);
    s.keys(&[Key::ch('1'), Key::ch('0')]);
    assert_eq!(s.state.view(), View::Overview);
    assert!(s.subscribed().contains(&Subscription::Inventory));
    assert_eq!(s.state.focus, Pane::Next);
    let rows = splinter_app::project::row_ids(&s.state, &s.model, Pane::Next);
    assert_eq!(
        rows,
        [
            "capabilities",
            "tasks",
            "review",
            "attempts",
            "configuration",
            "create-task",
            "import-tasks",
            "learn-sessions",
            "learn-documents"
        ]
        .map(RowId::Next)
    );
    let shown = splinter_app::project::next::rows(&s.state, &s.model);
    assert!(shown[1].state.contains("no task yet"), "{shown:?}");
    let import = shown.iter().find(|r| r.id == "import-tasks").unwrap();
    assert!(import.disabled.is_none(), "{import:?}");

    // Import tasks: the import form.
    let before = s.effects.len();
    open(&mut s, "import-tasks");
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::ImportTasks)]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    // Create a task: the new-task form.
    let before = s.effects.len();
    open(&mut s, "create-task");
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::NewTask(String::new()))]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    // Learn from documents: the new-run form on the standard workflow.
    let before = s.effects.len();
    open(&mut s, "learn-documents");
    assert_eq!(requests(&s, before), [Request::Recipes]);
    let Mode::Form(form) = &s.state.mode else {
        panic!("no form: {:?}", s.state.mode);
    };
    assert_eq!(form.purpose, Purpose::New);
    let listed = vec![
        RecipeEntry {
            path: "std:learning.sessions@1".into(),
            name: None,
        },
        RecipeEntry {
            path: "std:learning.documents@1".into(),
            name: None,
        },
    ];
    let before = s.effects.len();
    s.event(Event::Controlled(Outcome::Recipes(Ok(listed))));
    assert_eq!(
        requests(&s, before),
        [Request::Describe {
            recipe: "std:learning.documents@1".into()
        }]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);
}

#[test]
fn the_overview_leads_to_the_tasks_and_a_read_only_session_takes_no_next_step() {
    let mut s = Session::new(with_tasks());
    s.keys(&[Key::ch('0')]);
    let shown = splinter_app::project::next::rows(&s.state, &s.model);
    assert!(
        shown[1].state.contains("3 tasks in 1 collection")
            && shown[1].state.contains("1 proposed to admit or reject"),
        "{shown:?}"
    );
    assert!(shown[2].state.contains("3 trajectories"), "{shown:?}");
    let create = shown.iter().find(|r| r.id == "create-task").unwrap();
    assert!(
        create
            .disabled
            .as_deref()
            .unwrap()
            .starts_with("read-only session"),
        "{create:?}"
    );
    open(&mut s, "tasks");
    assert_eq!(s.state.view(), View::Tasks);
}

fn attempt(name: &str, state: LiveState, reason: Option<&str>) -> AttemptRow {
    AttemptRow {
        run: crate::fixture::run_id(),
        name: name.into(),
        stage: "attempts".into(),
        task: name.into(),
        state,
        reason: reason.map(str::to_owned),
        agent: None,
        model: None,
        environment: None,
        elapsed: Reading::Unmeasured,
        session_id: None,
        endpoint: None,
    }
}

#[test]
fn the_overview_counts_the_attempts_running_now_and_leads_to_them() {
    let mut model = empty_project();
    model.attempts = Slot::Ready(Vec::new());
    let mut s = Session::new(model);
    s.state.read_only = false;
    assert!(s.subscribed().contains(&Subscription::Attempts));
    let line = |s: &Session| {
        splinter_app::project::next::rows(&s.state, &s.model)
            .into_iter()
            .find(|r| r.id == "attempts")
            .unwrap()
    };
    assert!(line(&s).state.contains("none running"), "{:?}", line(&s));

    s.model.attempts = Slot::Ready(vec![
        attempt("attempts/a#0.0", LiveState::Running, None),
        attempt("attempts/b#0.0", LiveState::Idle, None),
        attempt(
            "attempts/c#0.0",
            LiveState::Gone,
            Some("the socket is gone"),
        ),
        attempt(
            "attempts/d#0.0",
            LiveState::Unavailable,
            Some("another agent"),
        ),
    ]);
    let said = line(&s).state;
    for part in [
        "4 running",
        "2 live",
        "1 gone (the socket is gone)",
        "1 no live view (another agent)",
        "A shows them",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }

    s.model.attempts = Slot::Failed("no machine configuration".into());
    assert!(line(&s).state.contains("no machine configuration"));

    open(&mut s, "attempts");
    assert_eq!(s.state.view(), View::Attempts);
}
