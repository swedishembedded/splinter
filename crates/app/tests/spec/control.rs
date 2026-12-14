// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that start, stop and
// branch training runs safely from the terminal, for its clients. If your
// team needs expertise in operating learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: every action that changes the project is enabled by what the run
//! is (its verdict, whether its stage is sealed or interactive) and refused
//! in a read-only session; each leaves as one request, after a yes where it
//! stops or starts work, and a cancel is done only on the run the dialog
//! named. The new-run form checks every edit and starts only a valid one,
//! and the workbench goes to the run it started.

use splinter_app::control::{Launch, Outcome, RecipeEntry, Request};
use splinter_app::form::{Check, FormFocus, Purpose};
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Key, KeyCode};
use splinter_app::menu::{Menu, MenuAction};
use splinter_app::model::{JobRow, Model, Overview, RunId, RunStatus, StageState, Verdict};
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Event};
use splinter_sdk::factory::binding_form::{BindingField, FieldKind};
use splinter_sdk::review::Decision;

use crate::fixture::{self, run_id, Session, ENTER, ESC, RUN, STAGE};

const TAB: Key = Key::plain(KeyCode::Tab);

/// The fixture's model with `RUN` given `verdict` by the project's status.
fn with_verdict(verdict: Verdict) -> Model {
    let mut model = fixture::model();
    model.overview = Slot::Ready(Overview {
        runs: vec![RunStatus {
            id: run_id(),
            verdict: Some(verdict),
            reason: None,
            action: None,
            committed: 3,
            total: 3,
            running: Vec::new(),
        }],
        ..Overview::default()
    });
    model
}

/// A session that may change the project.
fn writable(model: Model) -> Session {
    let mut s = Session::new(model);
    s.state.read_only = false;
    s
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

/// Chooses `action` in the open menu.
fn choose(s: &mut Session, action: MenuAction) {
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu");
    };
    let at = menu.items.iter().position(|i| i.action == action).unwrap();
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
}

/// The requests asked for since `from`.
fn requests(s: &Session, from: usize) -> Vec<Request> {
    s.effects[from..]
        .iter()
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_read_only_session_refuses_every_change_and_still_verifies() {
    let mut s = Session::new(with_verdict(Verdict::Resumable));
    assert!(s.state.read_only);
    let menu = open_menu(&mut s);
    for action in [
        MenuAction::Resume,
        MenuAction::Cancel,
        MenuAction::Fork,
        MenuAction::Replicate,
        MenuAction::Export,
        MenuAction::NewRun,
    ] {
        let why = why(&menu, action).unwrap_or_else(|| panic!("{action:?} enabled"));
        assert!(why.starts_with("read-only session; `splinter "), "{why}");
    }
    assert_eq!(why(&menu, MenuAction::Verify), None, "a verification reads");
    s.keys(&[ESC]);
    let before = s.effects.len();
    s.keys(&[Key::ch('+')]);
    assert!(requests(&s, before).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("read-only"));
}

#[test]
fn a_run_is_resumed_or_cancelled_as_its_status_allows() {
    let cases = [
        (Verdict::Running, Some("its controller is running it"), None),
        (Verdict::Resumable, None, Some("no controller runs it")),
        (Verdict::Cancelled, None, Some("no controller runs it")),
        (
            Verdict::Complete,
            Some("the run is complete"),
            Some("no controller"),
        ),
        (
            Verdict::Changed,
            Some("Fork carries the change"),
            Some("no controller"),
        ),
    ];
    for (verdict, resume, cancel) in cases {
        let mut s = writable(with_verdict(verdict));
        let menu = open_menu(&mut s);
        let check = |action, expected: Option<&str>| match (why(&menu, action), expected) {
            (None, None) => {}
            (Some(got), Some(part)) => assert!(got.contains(part), "{verdict:?}: {got}"),
            (got, expected) => panic!("{verdict:?} {action:?}: {got:?}, wanted {expected:?}"),
        };
        check(MenuAction::Resume, resume);
        check(MenuAction::Cancel, cancel);
        assert_eq!(why(&menu, MenuAction::Fork), None, "{verdict:?}");
    }
    // Before the status is read, the records decide: a finished run is
    // complete.
    let mut s = writable(fixture::model());
    let menu = open_menu(&mut s);
    assert!(why(&menu, MenuAction::Resume).unwrap().contains("complete"));
}

#[test]
fn a_cancel_asks_and_is_done_only_on_the_run_it_named() {
    let mut s = writable(with_verdict(Verdict::Running));
    open_menu(&mut s);
    choose(&mut s, MenuAction::Cancel);
    let Mode::Confirm(confirm) = &s.state.mode else {
        panic!("no question: {:?}", s.state.mode);
    };
    assert!(confirm.title.contains(RUN), "{}", confirm.title);
    let before = s.effects.len();
    s.keys(&[Key::ch('n')]);
    assert!(requests(&s, before).is_empty(), "no keeps it running");

    open_menu(&mut s);
    choose(&mut s, MenuAction::Cancel);
    s.keys(&[Key::ch('y')]);
    assert_eq!(requests(&s, before), [Request::Cancel { run: run_id() }]);

    // The run named goes away while the question is open: nothing is done.
    open_menu(&mut s);
    choose(&mut s, MenuAction::Cancel);
    s.model.runs = Slot::Ready(vec![fixture::summary("runs/beta")]);
    s.event(Event::Data);
    let before = s.effects.len();
    s.keys(&[Key::ch('y')]);
    assert!(requests(&s, before).is_empty());
    let notice = s.state.notice.clone().unwrap();
    assert!(
        notice.error && notice.text.contains("selection changed"),
        "{notice:?}"
    );
}

#[test]
fn replicate_and_export_ask_and_name_a_free_destination() {
    let mut s = writable(with_verdict(Verdict::Complete));
    open_menu(&mut s);
    choose(&mut s, MenuAction::Replicate);
    let before = s.effects.len();
    s.keys(&[Key::ch('y')]);
    assert_eq!(
        requests(&s, before),
        [Request::Replicate {
            from: run_id(),
            out: format!("{RUN}-replicate"),
        }]
    );
    open_menu(&mut s);
    choose(&mut s, MenuAction::Export);
    let before = s.effects.len();
    s.keys(&[ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::Export {
            run: run_id(),
            out: "exports/alpha.tar.zst".into(),
        }]
    );
    open_menu(&mut s);
    choose(&mut s, MenuAction::Verify);
    assert_eq!(
        requests(&s, before + 1),
        [Request::Verify { run: run_id() }]
    );
    s.event(Event::Controlled(Outcome::Report {
        title: "verify".into(),
        lines: vec!["a product differs from its blobs".into()],
        failed: true,
    }));
    assert!(matches!(&s.state.mode, Mode::Report(r) if r.failed && r.lines.len() == 1));
    s.keys(&[ESC]);
    assert_eq!(s.state.mode, Mode::Normal);
}

/// The fixture opened on its attempt stage's trials, with that stage made
/// `sealed` and `interactive` as given.
fn on_trials(sealed: bool, interactive: bool, verdict: Verdict) -> Session {
    let mut model = with_verdict(verdict);
    if let Some(Slot::Ready(stages)) = model.stages.get_mut(&run_id()) {
        let stage = stages.iter_mut().find(|s| s.key == STAGE).unwrap();
        stage.sealed = sealed;
        stage.interactive = interactive;
    }
    let mut s = writable(model);
    s.keys(&[Key::ch('2')]);
    s.state.focus = Pane::Trials;
    s.event(Event::Data);
    assert!(matches!(s.selected(Pane::Trials), Some(RowId::Trial(_))));
    s
}

/// Whether each review and play action is enabled, and why not, on a trial
/// of a stage `sealed` and `interactive` as given, in a run that is
/// complete.
pub fn trial_actions(sealed: bool, interactive: bool) -> Vec<(MenuAction, Option<String>)> {
    let mut s = on_trials(sealed, interactive, Verdict::Complete);
    let menu = open_menu(&mut s);
    [
        MenuAction::Approve,
        MenuAction::Reject,
        MenuAction::Note,
        MenuAction::ApproveTask,
        MenuAction::RejectTask,
        MenuAction::Play,
    ]
    .into_iter()
    .map(|action| (action, why(&menu, action)))
    .collect()
}

#[test]
fn a_sealed_stage_is_neither_reviewed_nor_played_and_only_an_interactive_one_is_played() {
    let mut s = on_trials(true, true, Verdict::Complete);
    let menu = open_menu(&mut s);
    for action in [MenuAction::Approve, MenuAction::Note, MenuAction::Play] {
        assert!(why(&menu, action).unwrap().contains("sealed"), "{action:?}");
    }
    let mut s = on_trials(false, false, Verdict::Complete);
    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::Approve), None);
    assert!(why(&menu, MenuAction::Play)
        .unwrap()
        .contains("not interactive"));
    let mut s = on_trials(false, true, Verdict::Running);
    let menu = open_menu(&mut s);
    assert!(why(&menu, MenuAction::Play).unwrap().contains("controller"));

    let mut s = on_trials(false, true, Verdict::Complete);
    let trial = match s.selected(Pane::Trials) {
        Some(RowId::Trial(key)) => key,
        other => panic!("{other:?}"),
    };
    open_menu(&mut s);
    choose(&mut s, MenuAction::Play);
    assert_eq!(
        s.effects.last(),
        Some(&Effect::Play {
            run: run_id(),
            stage: STAGE.into(),
            task: trial.task.clone(),
        })
    );
}

#[test]
fn a_trials_actions_are_enabled_by_its_stage_as_the_run_lists_it() {
    // The trials view reads the run's stages, so a trial's actions know
    // whether its stage is sealed or interactive.
    let s = on_trials(false, true, Verdict::Complete);
    assert!(s
        .subscribed()
        .contains(&splinter_app::Subscription::Stages(run_id())));
}

#[test]
fn review_decisions_name_the_trial_or_its_task_and_a_note_is_typed() {
    let mut s = on_trials(false, false, Verdict::Complete);
    let trial = match s.selected(Pane::Trials) {
        Some(RowId::Trial(key)) => key,
        other => panic!("{other:?}"),
    };
    let before = s.effects.len();
    open_menu(&mut s);
    choose(&mut s, MenuAction::Reject);
    open_menu(&mut s);
    choose(&mut s, MenuAction::ApproveTask);
    open_menu(&mut s);
    choose(&mut s, MenuAction::Note);
    assert!(matches!(s.state.mode, Mode::Note(_)));
    s.typed("wrong file");
    s.keys(&[ENTER]);
    let target = format!("trial:{STAGE}:{}", trial.label());
    assert_eq!(
        requests(&s, before),
        [
            Request::Review {
                run: run_id(),
                target: target.clone(),
                decision: Decision::Rejected,
                note: String::new(),
            },
            Request::Review {
                run: run_id(),
                target: format!("task:{}", trial.task),
                decision: Decision::Approved,
                note: String::new(),
            },
            Request::Review {
                run: run_id(),
                target,
                decision: Decision::Note,
                note: "wrong file".into(),
            },
        ]
    );
}

#[test]
fn a_failed_job_is_retried_and_a_failed_stage_is_resumed() {
    let mut model = with_verdict(Verdict::Attention);
    model.jobs = Slot::Ready(vec![JobRow {
        id: "b3:aa".into(),
        label: "splinter resume".into(),
        state: "failed".into(),
        attempts: 1,
        launcher: "local".into(),
        updated: None,
        detail: Vec::new(),
    }]);
    if let Some(Slot::Ready(stages)) = model.stages.get_mut(&run_id()) {
        stages[1].state = StageState::Failed;
    }
    let mut s = writable(model);
    s.keys(&[Key::ch('8')]);
    let before = s.effects.len();
    open_menu(&mut s);
    choose(&mut s, MenuAction::Retry);
    assert_eq!(requests(&s, before), [Request::Retry]);

    s.keys(&[Key::ch('1')]);
    s.state.focus = Pane::Stages;
    s.keys(&[Key::ch('j')]);
    let before = s.effects.len();
    let menu = open_menu(&mut s);
    assert_eq!(why(&menu, MenuAction::Retry), None, "{menu:?}");
    choose(&mut s, MenuAction::Retry);
    assert_eq!(requests(&s, before), [Request::Resume { run: run_id() }]);
}

fn field(name: &str, required: bool) -> BindingField {
    BindingField {
        kind: FieldKind::Param,
        name: name.into(),
        type_name: "integer".into(),
        default: None,
        required,
        description: None,
        allowed: Vec::new(),
        used_by: Vec::new(),
    }
}

fn form(s: &Session) -> &splinter_app::form::RunForm {
    match &s.state.mode {
        Mode::Form(form) => form,
        other => panic!("no form: {other:?}"),
    }
}

/// The generation of the last check asked for since `from`.
fn last_check(s: &Session, from: usize) -> Option<(String, u64)> {
    requests(s, from).into_iter().rev().find_map(|r| match r {
        Request::Check {
            bindings,
            generation,
            ..
        } => Some((bindings, generation)),
        _ => None,
    })
}

#[test]
fn a_new_run_is_checked_on_every_edit_started_when_valid_and_gone_to() {
    let mut s = writable(fixture::model());
    let before = s.effects.len();
    s.keys(&[Key::ch('+')]);
    assert_eq!(requests(&s, before), [Request::Recipes]);
    s.event(Event::Controlled(Outcome::Recipes(Ok(vec![
        RecipeEntry {
            path: "recipes/vim.yaml".into(),
            name: Some("vim".into()),
        },
        RecipeEntry {
            path: "std:learning.sft@1".into(),
            name: None,
        },
    ]))));
    assert_eq!(
        requests(&s, before)[1],
        Request::Describe {
            recipe: "recipes/vim.yaml".into()
        }
    );
    assert_eq!(form(&s).out, "runs/vim");
    s.event(Event::Controlled(Outcome::Described {
        recipe: "recipes/vim.yaml".into(),
        fields: Ok(vec![field("attempts", true)]),
        bindings: "schema: splinter.bindings/v1\n".into(),
    }));
    let (_, first) = last_check(&s, before).expect("the document is checked at once");
    s.event(Event::Controlled(Outcome::Checked {
        generation: first,
        problems: vec!["parameter attempts has no value".into()],
        plan: Vec::new(),
    }));
    assert!(matches!(form(&s).check, Check::Problems(_)));

    // Start refuses an invalid document.
    for _ in 0..5 {
        s.keys(&[TAB]);
    }
    assert_eq!(form(&s).focus, FormFocus::Start);
    let at = s.effects.len();
    s.keys(&[ENTER]);
    assert!(last_check(&s, at).is_none() && requests(&s, at).is_empty());
    assert!(s.state.notice.as_ref().unwrap().error);

    // The field is typed; the document follows and is checked again.
    s.keys(&[TAB, TAB]);
    assert_eq!(form(&s).focus, FormFocus::Fields);
    s.keys(&[ENTER]);
    s.typed("3");
    s.keys(&[ENTER]);
    let (bindings, second) = last_check(&s, at).unwrap();
    assert!(second > first);
    assert!(bindings.contains("attempts: 3"), "{bindings}");
    // A check of an older edit is dropped.
    s.event(Event::Controlled(Outcome::Checked {
        generation: first,
        problems: Vec::new(),
        plan: Vec::new(),
    }));
    assert_eq!(form(&s).check, Check::Pending);
    s.event(Event::Controlled(Outcome::Checked {
        generation: second,
        problems: Vec::new(),
        plan: Vec::new(),
    }));
    assert!(matches!(form(&s).check, Check::Valid(_)));

    // Typed in the document, too.
    s.keys(&[TAB]);
    assert_eq!(form(&s).focus, FormFocus::Document);
    let at = s.effects.len();
    s.typed("#");
    assert!(last_check(&s, at).unwrap().1 > second);
    s.keys(&[Key::plain(KeyCode::Backspace)]);
    let (_, third) = last_check(&s, at).unwrap();
    s.event(Event::Controlled(Outcome::Checked {
        generation: third,
        problems: Vec::new(),
        plan: Vec::new(),
    }));

    // Kept in the project, and started.
    s.keys(&[TAB, TAB]);
    assert_eq!(form(&s).focus, FormFocus::Save);
    s.keys(&[Key::ch(' '), TAB]);
    let at = s.effects.len();
    s.keys(&[ENTER]);
    let text = form(&s).text();
    assert_eq!(
        requests(&s, at),
        [Request::Start(Launch {
            recipe: "recipes/vim.yaml".into(),
            bindings: text,
            out: "runs/vim".into(),
            save: Some("bindings/vim.yaml".into()),
        })]
    );

    // The workbench goes to the run once it is listed.
    s.event(Event::Controlled(Outcome::Started {
        run: RunId("runs/vim".into()),
        notice: "run runs/vim launched".into(),
    }));
    assert_eq!(s.state.mode, Mode::Normal);
    assert_eq!(s.state.view(), View::Runs);
    let mut runs = s.model.runs.value().unwrap().clone();
    runs.push(fixture::summary("runs/vim"));
    s.model.runs = Slot::Ready(runs);
    s.event(Event::Data);
    assert_eq!(
        s.selected(Pane::Runs),
        Some(RowId::Run(RunId("runs/vim".into())))
    );
    assert_eq!(s.state.location.run, Some(RunId("runs/vim".into())));
}

#[test]
fn a_fork_starts_from_the_runs_recipe_and_leaves_as_a_fork() {
    let mut s = writable(with_verdict(Verdict::Changed));
    open_menu(&mut s);
    choose(&mut s, MenuAction::Fork);
    let before = s.effects.len() - 1;
    s.event(Event::Controlled(Outcome::Recipes(Ok(vec![
        RecipeEntry {
            path: "recipes/other.yaml".into(),
            name: Some("other".into()),
        },
        RecipeEntry {
            path: "recipes/vim.yaml".into(),
            name: Some("vim".into()),
        },
    ]))));
    assert_eq!(form(&s).purpose, Purpose::Fork(run_id()));
    assert_eq!(form(&s).chosen().unwrap().path, "recipes/vim.yaml");
    assert_eq!(form(&s).out, format!("{RUN}-fork"));
    s.event(Event::Controlled(Outcome::Described {
        recipe: "recipes/vim.yaml".into(),
        fields: Ok(Vec::new()),
        bindings: "schema: splinter.bindings/v1\n".into(),
    }));
    let (_, generation) = last_check(&s, before).unwrap();
    s.event(Event::Controlled(Outcome::Checked {
        generation,
        problems: Vec::new(),
        plan: Vec::new(),
    }));
    s.keys(&[Key::plain(KeyCode::BackTab), ENTER]);
    assert!(matches!(
        requests(&s, before).last(),
        Some(Request::Fork { from, launch }) if *from == run_id() && launch.out == format!("{RUN}-fork")
    ));
}

#[test]
fn a_failed_request_is_said_on_the_status_bar() {
    let mut s = writable(fixture::model());
    s.event(Event::Controlled(Outcome::Failed {
        what: "resuming runs/alpha".into(),
        error: "the run's inputs changed".into(),
    }));
    let notice = s.state.notice.clone().unwrap();
    assert!(notice.error);
    assert_eq!(notice.text, "resuming runs/alpha: the run's inputs changed");
}
