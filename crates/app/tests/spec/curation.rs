// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: the Curation view (`u`). The project's policies are listed with
//! their problems and calibration; the selected curation policy's review
//! queue is listed by group with the counts of every group. A queued
//! proposal is shown beside its trajectory: the proposed admission and
//! objectives, each message with its proposed disposition and reason,
//! whether a person must review it and why, the trajectory's grades. Enter
//! opens the verdict's form (accept, reject or change, the decision
//! prefilled), `K` accepts it as it stands, a person grades it from its
//! menu; a proposal without a decision is never accepted. With the policies
//! in focus the policy's problems and calibrations are shown with false
//! acceptance and rejection and their intervals; Enter edits it beside its
//! YAML, `Y` accepts the routine proposals (the menu shows the calibration
//! they rest on), and `B` opens a batch over the marked trials. A read-only
//! session changes nothing.

use std::collections::BTreeMap;

use splinter_app::control::Request;
use splinter_app::document::{BatchScope, DocumentKind};
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::menu::MenuAction;
use splinter_app::model::{
    BatchRow, CalibrationRow, Curation, GradeLine, MeasuredShare, Model, PolicyKind, PolicyRow,
    ProposalView, ProposedMessage, QueueRow,
};
use splinter_app::project::curation;
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Subscription};
use splinter_sdk::curation::BatchState;

use crate::fixture::{self, Session, ENTER};

fn share(successes: u64, total: u64, low: f64, high: f64) -> MeasuredShare {
    MeasuredShare {
        value: successes as f64 / total as f64,
        low,
        high,
        successes,
        total,
    }
}

fn policy(name: &str, kind: PolicyKind) -> PolicyRow {
    PolicyRow {
        name: name.into(),
        file: format!("policies/{name}.yaml"),
        kind,
        version: Some(1),
        problems: Vec::new(),
        counts: BTreeMap::new(),
        routine: 0,
        calibrations: Vec::new(),
        released: None,
        disagreements: Vec::new(),
    }
}

fn entry(task: &str, slot: u32, group: &str, proposal: Option<ProposalView>) -> QueueRow {
    QueueRow {
        policy: "vim-sft".into(),
        trace: format!("{task}-trace"),
        trial: fixture::key(task, slot),
        slot: format!("local/{task}/{slot}"),
        group: group.into(),
        person: None,
        routing: if group == "needs-person" {
            vec!["its model is not calibrated well enough".into()]
        } else {
            Vec::new()
        },
        proposal,
        grades: vec![GradeLine {
            policy: "careful v1".into(),
            grader: "model scripted".into(),
            criterion: "output-quality".into(),
            score: Some(4.0),
            evidence: "it reports what changed".into(),
        }],
    }
}

fn approve(id: &str) -> ProposalView {
    ProposalView {
        id: id.into(),
        admission: Some("approve".into()),
        objectives: vec!["sft".into()],
        reason: "the verifier passed it".into(),
        needs_person: false,
        binding: "brain:Qwen/Qwen3-4B".into(),
        problems: Vec::new(),
        messages: vec![ProposedMessage {
            step: 2,
            disposition: "context-only".into(),
            reason: "its result was not used".into(),
        }],
        decision: "admission: { decision: approve, objectives: [sft] }\n".into(),
    }
}

pub(crate) fn with_curation() -> Model {
    let mut model = fixture::model();
    let mut sft = policy("vim-sft", PolicyKind::Curation);
    sft.counts = BTreeMap::from([("needs-person".to_owned(), 1), ("unreviewed".to_owned(), 1)]);
    sft.routine = 1;
    sft.calibrations = vec![CalibrationRow {
        binding: "brain:Qwen/Qwen3-4B".into(),
        labelled: 30,
        false_acceptance: Some(share(1, 10, 0.02, 0.40)),
        false_rejection: Some(share(2, 20, 0.03, 0.30)),
        admission_agreement: Some(share(27, 30, 0.74, 0.97)),
        disposition_agreement: None,
        shortfalls: vec!["false rejection 0.30 is above 0.25".into()],
        at: 1,
    }];
    let mut broken = policy("broken", PolicyKind::Grading);
    broken.problems = vec!["version is at least 1".into()];
    let mut no_decision = approve("cc33");
    no_decision.admission = None;
    no_decision.problems = vec!["it named an unknown message".into()];
    model.curation = Slot::Ready(Curation {
        policies: vec![broken, policy("careful", PolicyKind::Grading), sft],
        queues: BTreeMap::from([(
            "vim-sft".to_owned(),
            vec![
                entry("train/a", 0, "needs-person", Some(approve("aa11"))),
                entry("train/b", 0, "unreviewed", Some(approve("bb22"))),
                entry("train/c", 1, "needs-person", Some(no_decision)),
            ],
        )]),
        batches: Vec::new(),
        imported: 0,
        problems: Vec::new(),
    });
    model
}

fn writable() -> Session {
    let mut s = Session::new(with_curation());
    s.state.read_only = false;
    s.keys(&[Key::ch('u')]);
    s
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

fn detail(s: &Session) -> Vec<String> {
    curation::curated(&s.state, &s.model)
        .into_iter()
        .map(|l| format!("{}: {}", l.kind, l.text))
        .collect()
}

pub(crate) fn choose(s: &mut Session, action: MenuAction) {
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu: {:?}", s.state.mode);
    };
    let at = menu
        .items
        .iter()
        .position(|i| i.action == action)
        .unwrap_or_else(|| panic!("{action:?} in {menu:?}"));
    for _ in 0..at {
        s.keys(&[Key::ch('j')]);
    }
    s.keys(&[ENTER]);
}

#[test]
fn the_queue_shows_its_groups_and_a_proposal_beside_its_trajectory() {
    let mut s = writable();
    assert_eq!(s.state.location.view, View::Curation);
    assert!(s.subscribed().contains(&Subscription::Curation));
    let policies = splinter_app::project::row_ids(&s.state, &s.model, Pane::Policies);
    assert_eq!(policies.len(), 3);

    // The first curation policy's queue, by group, its counts beside.
    s.state.focus = Pane::Queue;
    s.event(splinter_app::Event::Data);
    let queue = splinter_app::project::row_ids(&s.state, &s.model, Pane::Queue);
    assert_eq!(queue.len(), 3);
    let shown = curation::shown_policy(&s.state, &s.model).unwrap();
    assert_eq!(shown.name, "vim-sft");
    assert_eq!(
        curation::counts(shown, false),
        "needs-person 1  unreviewed 1"
    );
    let all = curation::counts(shown, true);
    assert!(
        all.contains("conflicting 0") && all.contains("needs-replay 0"),
        "{all}"
    );

    // The selected proposal is read beside its trajectory.
    s.keys(&[Key::ch('j')]);
    let selected = curation::selected_entry(&s.state, &s.model).unwrap();
    assert_eq!(selected.trial.task, "train/b");
    assert!(s
        .subscribed()
        .contains(&Subscription::Conversation(fixture::key("train/b", 0))));
    let lines = detail(&s);
    assert!(
        lines
            .iter()
            .any(|l| l == "proposed: approve for sft: the verifier passed it"),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("review: may be accepted")),
        "{lines:?}"
    );
    assert!(
        lines.iter().any(|l| l
            .starts_with("message: #2 agent -> context-only (its result was not used): ")),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("output-quality by model scripted: 4")
                && l.contains("it reports what changed")),
        "{lines:?}"
    );

    // One that must be reviewed says why.
    s.keys(&[Key::ch('k')]);
    let lines = detail(&s);
    assert!(
        lines.iter().any(
            |l| l == "review: a person must review it: its model is not calibrated well enough"
        ),
        "{lines:?}"
    );
}

#[test]
fn a_proposal_is_accepted_rejected_changed_or_graded_and_one_without_a_decision_is_not_accepted() {
    let mut s = writable();
    s.state.focus = Pane::Queue;
    s.event(splinter_app::Event::Data);

    let before = s.effects.len();
    s.keys(&[ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::CurationDecision {
            proposal: "aa11".into(),
            task: "train/a".into(),
        })]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    let before = s.effects.len();
    s.keys(&[Key::ch('K')]);
    assert_eq!(
        requests(&s, before),
        [Request::AcceptProposal {
            proposal: "aa11".into()
        }]
    );

    let before = s.effects.len();
    choose(&mut s, MenuAction::Grade);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::PersonGrade {
            run: fixture::RUN.into(),
            stage: fixture::STAGE.into(),
            slot: "local/train/a/0".into(),
        })]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    // A proposal without a decision is changed, never accepted.
    s.keys(&[Key::ch('G')]);
    let before = s.effects.len();
    s.keys(&[Key::ch('K')]);
    assert!(requests(&s, before).is_empty());
    let notice = s
        .state
        .notice
        .as_ref()
        .map(|n| n.text.clone())
        .unwrap_or_default();
    assert!(notice.contains("holds no decision"), "{notice}");
    let lines = detail(&s);
    assert!(
        lines
            .iter()
            .any(|l| l == "refused: it named an unknown message"),
        "{lines:?}"
    );

    // A read-only session changes nothing.
    s.state.read_only = true;
    let before = s.effects.len();
    s.keys(&[Key::ch('k'), Key::ch('K'), ENTER]);
    assert!(requests(&s, before).is_empty());
}

#[test]
fn a_policy_shows_its_calibrations_is_edited_and_its_routine_proposals_accepted() {
    let mut s = writable();
    s.state.focus = Pane::Policies;
    s.event(splinter_app::Event::Data);
    s.keys(&[Key::ch('G')]);
    assert_eq!(
        s.selected(Pane::Policies),
        Some(RowId::Policy("vim-sft".into()))
    );
    let lines = detail(&s);
    assert!(
        lines.iter().any(|l| l.starts_with(
            "calibration: brain:Qwen/Qwen3-4B on 30 labelled: falls short: false rejection"
        )),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("false acceptance 0.10 [0.02, 0.40] of 10")
                && l.contains("false rejection 0.10 [0.03, 0.30] of 20")),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("disposition agreement unmeasured")),
        "{lines:?}"
    );

    let before = s.effects.len();
    s.keys(&[ENTER]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::Policy {
            file: "policies/vim-sft.yaml".into()
        })]
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);

    // The routine proposals' item names the calibration they rest on.
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu");
    };
    let routine = menu
        .items
        .iter()
        .find(|i| i.action == MenuAction::AcceptRoutine)
        .unwrap();
    assert!(
        routine.label.contains("1 routine") && routine.label.contains("falls short"),
        "{routine:?}"
    );
    s.keys(&[Key::plain(splinter_app::input::KeyCode::Esc)]);
    let before = s.effects.len();
    s.keys(&[Key::ch('Y')]);
    assert_eq!(
        requests(&s, before),
        [Request::AcceptRoutine {
            policy: "vim-sft".into()
        }]
    );

    // A policy's problems are listed.
    s.keys(&[Key::ch('g'), Key::ch('g')]);
    let lines = detail(&s);
    assert!(
        lines.iter().any(|l| l == "problem: version is at least 1"),
        "{lines:?}"
    );
}

#[test]
fn a_batch_is_opened_over_the_marked_trials() {
    let mut s = writable();
    s.state.marked_trials.insert(fixture::key("train/a", 0));
    s.state.marked_trials.insert(fixture::key("train/b", 0));
    let before = s.effects.len();
    s.keys(&[Key::ch('B')]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::CurationBatch(
            Box::new(BatchScope {
                policy: Some("vim-sft".into()),
                run: Some(fixture::RUN.into()),
                stage: Some(fixture::STAGE.into()),
                trials: vec![fixture::key("train/a", 0), fixture::key("train/b", 0)],
            })
        ))]
    );
}

#[test]
fn a_batch_is_opened_on_the_trajectory_selected_in_the_trajectories_view() {
    let mut model = with_curation();
    crate::trajectories::delivered(
        &mut model,
        splinter_app::model::TrajectoriesAt::default(),
        vec![crate::trajectories::row("train/a", "original")],
        1,
    );
    let mut s = Session::new(model);
    s.state.read_only = false;
    s.keys(&[Key::ch('y')]);
    assert_eq!(s.state.location.view, View::Trajectories);
    let before = s.effects.len();
    s.keys(&[Key::ch('B')]);
    assert_eq!(
        requests(&s, before),
        [Request::OpenDocument(DocumentKind::CurationBatch(
            Box::new(BatchScope {
                policy: Some("vim-sft".into()),
                run: Some(fixture::RUN.into()),
                stage: Some(fixture::STAGE.into()),
                trials: vec![fixture::key("train/a", 0)],
            })
        ))]
    );
}

fn batch(id: &str, state: BatchState, total: Option<u64>, done: u64, failed: u64) -> BatchRow {
    BatchRow {
        id: id.into(),
        kind: "propose",
        run: splinter_app::model::RunId(format!("runs/curation/{id}")),
        state,
        total,
        done,
        running: 0,
        failed,
        failures: (0..failed)
            .map(|i| format!("item{i}: the model server refused"))
            .collect(),
    }
}

fn with_batches(batches: Vec<BatchRow>) -> Session {
    let mut model = with_curation();
    if let Slot::Ready(c) = &mut model.curation {
        c.batches = batches;
    }
    let mut s = Session::new(model);
    s.state.read_only = false;
    s.keys(&[Key::ch('u')]);
    s
}

#[test]
fn a_batch_in_progress_shows_its_items_done_failed_with_why_and_stalled() {
    let s = with_batches(vec![
        batch("aa11", BatchState::Running, Some(100), 37, 2),
        batch("bb22", BatchState::Stalled, Some(10), 4, 0),
        batch("cc33", BatchState::Finished, Some(5), 5, 0),
        batch("dd44", BatchState::Running, None, 3, 0),
    ]);
    let lines: Vec<String> = curation::batch_lines(&s.model)
        .into_iter()
        .map(|l| l.text)
        .collect();
    assert_eq!(
        lines[0],
        "batch aa11 (propose): 37 of 100 done, 2 failed, running"
    );
    assert_eq!(lines[1], "  failed item0: the model server refused");
    assert_eq!(lines[2], "  failed item1: the model server refused");
    assert!(
        lines[3].starts_with("batch bb22 (propose): 4 of 10 done, 0 failed, stalled"),
        "{lines:?}"
    );
    assert!(lines[3].contains("start it again to continue"), "{lines:?}");
    // A batch whose inputs are gone has no total, never a zero one; a
    // finished batch has stored its results and is not listed.
    assert_eq!(
        lines[4],
        "batch dd44 (propose): 3 done, total unknown, 0 failed, running"
    );
    assert_eq!(lines.len(), 5, "{lines:?}");
}

#[test]
fn a_batch_run_is_opened_in_the_runs_view_from_the_policies_menu() {
    // The run the Runs view lists.
    let mut newest = batch("aa11", BatchState::Running, Some(100), 37, 0);
    newest.run = splinter_app::model::RunId("runs/beta".into());
    let mut s = with_batches(vec![
        newest,
        batch("cc33", BatchState::Finished, Some(5), 5, 0),
    ]);
    s.state.focus = Pane::Policies;
    choose(&mut s, MenuAction::ShowBatchRun);
    assert_eq!(s.state.location.view, View::Runs);
    assert_eq!(
        s.state.location.run,
        Some(splinter_app::model::RunId("runs/beta".into()))
    );

    // Without a batch the menu says there is none.
    let mut s = with_batches(Vec::new());
    s.state.focus = Pane::Policies;
    s.keys(&[Key::ch('m')]);
    let Mode::Menu(menu) = &s.state.mode else {
        panic!("no menu");
    };
    let item = menu
        .items
        .iter()
        .find(|i| i.action == MenuAction::ShowBatchRun)
        .unwrap();
    assert!(item.disabled.is_some(), "{item:?}");
}
