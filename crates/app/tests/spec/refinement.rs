// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: the conversation viewer refines a trajectory message by message.
//!
//! * Messages are marked by their stable identifiers: `c` one, `J` and shift with the arrows
//!   a range, ctrl-click one, shift-click a range.
//! * `S`, `X`, `D` and `U` set the marked messages (else the selected one)
//!   to supervise, context only, omit or restore, after a reason is typed
//!   (an empty one is asked for again); `i` writes a note. Each is a
//!   request the SDK performs and may refuse.
//! * `Z` undoes the last disposition before a commit by asking for the
//!   reverse markings; a commit ends what may be undone.
//! * The recorded trajectory shows each disposition, an omitted message
//!   struck; `P` shows the projected record with its counts, tokens (absent
//!   when not counted), loss mask, validation and evidence.
//! * `W` commits, `=` compares revisions, `@` replays the committed derived
//!   trajectory (refused, with why, when nothing is committed or nothing it
//!   changed needs a replay), `E` and `b` open a message in the editor.
//! * A read-only session refuses every change and says which command does
//!   it.
//! * Against the demo project, the SDK reads the refinement, annotates,
//!   refuses supervision of a request with its reason, commits and compares,
//!   and leaves the recorded run as it was.

use std::collections::BTreeMap;

use splinter_app::control::{Outcome, Request, Revisions, Undo};
use splinter_app::document::DocumentKind;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Hit;
use splinter_app::input::{Key, MouseAction};
use splinter_app::model::{
    Disposition, Marking, ProjectedMessage, ProjectedRecord, Refinement, RenderedRun, TrialKey,
};
use splinter_app::project::cells::Tone;
use splinter_app::project::conversation_view;
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Event};

use crate::fixture::{key, model, Session, ENTER};

pub(crate) const TRACE: &str =
    "sha256:abababababababababababababababababababababababababababababababab";

fn trial() -> TrialKey {
    key("train/b", 0)
}

fn record(derived: Option<&str>, replay_required: bool) -> ProjectedRecord {
    ProjectedRecord {
        subject: derived.unwrap_or("draft").into(),
        derived: derived.map(str::to_owned),
        dataset: "the dataset sft".into(),
        target: "brain:Qwen/Qwen3-4B".into(),
        messages: vec![
            ProjectedMessage {
                index: 0,
                role: "user".into(),
                step: Some(1),
                origin: "step 1".into(),
                supervised: false,
                disposition: None,
                content: "correct cot to cat".into(),
                calls: Vec::new(),
            },
            ProjectedMessage {
                index: 1,
                role: "assistant".into(),
                step: Some(2),
                origin: "step 2".into(),
                supervised: false,
                disposition: Some(Disposition::ContextOnly),
                content: "I'll replace it".into(),
                calls: vec!["vim {\"commands\":[\"normal! ra\"]}".into()],
            },
        ],
        omitted: vec![4],
        original_messages: 6,
        omitted_messages: 2,
        supervised_messages: 1,
        context_messages: 3,
        tokens: None,
        tokens_unavailable: Some("no brain service is configured".into()),
        line: "{\"messages\":[]}".into(),
        loss_mask: vec![false, false, true, false],
        rendered: Vec::new(),
        template_unavailable: Some("no brain service is configured to render it".into()),
        structural: Vec::new(),
        causal: vec!["step 4 changes the environment: vim".into()],
        replay_required,
        evidence: if replay_required {
            "unverified-synthetic".into()
        } else {
            "original".into()
        },
        replayed: derived.map(|_| false),
        exclusions: Vec::new(),
    }
}

pub(crate) fn refinement(committed: Option<&str>, replay_required: bool) -> Refinement {
    Refinement {
        trace: TRACE.into(),
        effective: BTreeMap::from([(2, Disposition::ContextOnly), (4, Disposition::Omit)]),
        history: Vec::new(),
        revision: Some(TRACE.into()),
        revisions: committed.map(|c| vec![c.to_owned()]).unwrap_or_default(),
        committed: committed.map(str::to_owned),
        committed_current: committed.is_some(),
        replays: Vec::new(),
        record: Ok(Box::new(record(committed, replay_required))),
        counterfactuals: Vec::new(),
        proposals: Vec::new(),
    }
}

fn message(step: u64) -> splinter_app::model::MessageId {
    format!("{TRACE}#{step}").parse().unwrap()
}

/// A session that may act, on the conversation of `train/b#0.0` with its
/// refinement delivered.
fn session(refined: Refinement) -> Session {
    let mut model = model();
    model.refinements.insert(trial(), Slot::Ready(refined));
    let mut s = Session::new(model);
    s.state.read_only = false;
    s.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
    ]);
    assert_eq!(s.state.view(), View::Conversation);
    assert_eq!(s.state.location.trial, Some(trial()));
    s
}

fn requests(s: &mut Session) -> Vec<Request> {
    s.effects
        .drain(..)
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r),
            _ => None,
        })
        .collect()
}

#[test]
fn messages_are_marked_set_to_a_disposition_with_a_reason_and_undone() {
    let mut s = session(refinement(None, true));
    assert!(s
        .subscribed()
        .contains(&splinter_app::Subscription::Refinement(trial())));

    // Step 2 marked; J marks it and the next one, a range.
    s.keys(&[Key::ch('j'), Key::ch('c')]);
    assert!(s.state.marked_messages.contains(&message(2)));
    s.keys(&[Key::ch('J')]);
    assert_eq!(
        s.state.marked_messages.iter().cloned().collect::<Vec<_>>(),
        vec![message(2), message(3)]
    );

    // X asks why; an empty reason is asked for again; the reason typed
    // goes with the marked messages.
    requests(&mut s);
    s.keys(&[Key::ch('X')]);
    assert!(matches!(s.state.mode, Mode::Reason(_)));
    s.keys(&[ENTER]);
    assert!(matches!(s.state.mode, Mode::Reason(_)), "asked again");
    s.typed("a failed action");
    s.keys(&[ENTER]);
    let asked = requests(&mut s);
    let [Request::Annotate(ask)] = asked.as_slice() else {
        panic!("{asked:?}");
    };
    assert_eq!(ask.marking, Marking::ContextOnly);
    assert_eq!(ask.messages, vec![message(2), message(3)]);
    assert_eq!(ask.reason, "a failed action");
    assert!(!ask.undoing);

    // What came of it can be undone: u asks for the reverse markings.
    s.event(Event::Controlled(Outcome::Refined {
        trial: trial(),
        notice: "set".into(),
        undo: Some(Undo {
            trial: trial(),
            reverse: vec![
                (Marking::Restore, vec![message(3)]),
                (Marking::Omit, vec![message(2)]),
            ],
        }),
        committed: false,
    }));
    s.keys(&[Key::ch('Z')]);
    let undone = requests(&mut s);
    assert_eq!(undone.len(), 2, "{undone:?}");
    assert!(undone
        .iter()
        .all(|r| matches!(r, Request::Annotate(a) if a.undoing)));
    s.keys(&[Key::ch('Z')]);
    assert!(requests(&mut s).is_empty());
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("nothing to undo"));

    // A note on the selected message once the marks are cleared by a commit.
    s.event(Event::Controlled(Outcome::Refined {
        trial: trial(),
        notice: "committed".into(),
        undo: None,
        committed: true,
    }));
    assert!(s.state.marked_messages.is_empty());
    s.keys(&[Key::ch('i')]);
    s.typed("why it failed");
    s.keys(&[ENTER]);
    let noted = requests(&mut s);
    assert!(
        matches!(noted.as_slice(), [Request::NoteMessages(ask)] if ask.messages.len() == 1),
        "{noted:?}"
    );

    // The mouse: ctrl-click marks one, shift-click a range.
    let row = |i| Hit::Row {
        pane: Pane::Conversation,
        row: RowId::Step(i),
    };
    s.mouse(MouseAction::MarkToggle(row(1)));
    assert!(s.state.marked_messages.contains(&message(2)));
    s.mouse(MouseAction::MarkRange(row(3)));
    assert_eq!(s.state.marked_messages.len(), 3);
    assert_eq!(s.selected(Pane::Conversation), Some(RowId::Step(3)));
}

#[test]
fn the_recorded_and_the_projected_record_show_what_the_sdk_projected() {
    let mut s = session(refinement(None, true));
    let lines = conversation_view(&s.state, &s.model);
    assert!(
        lines[0].text.contains("refinement: a draft"),
        "{:?}",
        lines[0]
    );
    let heading = |step: usize| {
        lines
            .iter()
            .find(|l| {
                l.step == step && l.kind == splinter_app::project::conversation::LineKind::Header
            })
            .unwrap()
            .clone()
    };
    assert!(heading(1).text.contains("[context only]"));
    assert_eq!(heading(3).tone, Tone::Struck, "the omitted step is struck");

    s.keys(&[Key::ch('P')]);
    assert!(s.state.projected);
    let text: Vec<String> = conversation_view(&s.state, &s.model)
        .into_iter()
        .map(|l| l.text)
        .collect();
    let has = |needle: &str| text.iter().any(|l| l.contains(needle));
    assert!(has("projected record of the draft"), "{text:#?}");
    assert!(has("6 recorded, 2 omitted, 1 supervised, 3 context"));
    assert!(has("tokens: not counted (no brain service is configured)"));
    assert!(has(
        "loss mask by message (s supervised, c context): c c s c"
    ));
    assert!(has("evidence: unverified-synthetic"));
    assert!(has("causal: step 4 changes the environment"));
    assert!(has("#1 assistant  context  from step 2  [context only]"));
    assert!(has("record line, as the dataset writes it"));
    assert!(has(
        "per-token mask: no brain service is configured to render it"
    ));
    s.keys(&[Key::ch('P')]);
    assert!(!s.state.projected);
}

#[test]
fn the_projected_record_shows_brains_rendering_with_its_per_token_mask() {
    let mut refined = refinement(None, false);
    if let Ok(record) = refined.record.as_mut() {
        record.template_unavailable = None;
        record.rendered = vec![vec![
            RenderedRun {
                text: "<|im_start|>user correct cot to cat<|im_end|>".into(),
                tokens: 9,
                trained: false,
            },
            RenderedRun {
                text: "<|im_start|>assistant done<|im_end|>".into(),
                tokens: 4,
                trained: true,
            },
        ]];
    }
    let mut s = session(refined);
    s.keys(&[Key::ch('P')]);
    let text: Vec<String> = conversation_view(&s.state, &s.model)
        .into_iter()
        .map(|l| l.text)
        .collect();
    let has = |needle: &str| text.iter().any(|l| l.contains(needle));
    assert!(
        has("per-token mask from brain's chat template: 13 tokens, 4 supervised"),
        "{text:#?}"
    );
    assert!(has("c 9  <|im_start|>user correct cot to cat"), "{text:#?}");
    assert!(has("s 4  <|im_start|>assistant done"), "{text:#?}");
    assert!(!has("per-token mask: "), "{text:#?}");
}

#[test]
fn a_revision_is_committed_compared_replayed_and_a_message_edited() {
    // Nothing committed: W commits, Y says to commit first.
    let mut s = session(refinement(None, true));
    s.keys(&[Key::ch('W')]);
    assert_eq!(
        requests(&mut s),
        vec![Request::CommitRefinement { trial: trial() }]
    );
    s.keys(&[Key::ch('@')]);
    assert!(requests(&mut s).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("commit"));
    // The draft compared with the recorded trajectory.
    s.keys(&[Key::ch('=')]);
    assert_eq!(
        requests(&mut s),
        vec![Request::CompareRevisions(Box::new(Revisions {
            trial: trial(),
            from: None,
            to: None
        }))]
    );

    // Committed and needing a replay: @ replays it.
    let derived = "sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";
    let mut s = session(refinement(Some(derived), true));
    s.keys(&[Key::ch('@')]);
    assert_eq!(
        requests(&mut s),
        vec![Request::Replay {
            trial: Box::new(trial()),
            derived: derived.into()
        }]
    );
    s.keys(&[Key::ch('=')]);
    assert_eq!(
        requests(&mut s),
        vec![Request::CompareRevisions(Box::new(Revisions {
            trial: trial(),
            from: None,
            to: Some(derived.into())
        }))]
    );
    // Committed and needing none: refused with why.
    let mut s = session(refinement(Some(derived), false));
    s.keys(&[Key::ch('@')]);
    assert!(requests(&mut s).is_empty());
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("no replay is needed"));

    // E replaces an agent message in the editor, never a request; b adds one.
    s.keys(&[Key::ch('E')]);
    assert!(s
        .state
        .notice
        .as_ref()
        .unwrap()
        .text
        .contains("only an agent"));
    s.keys(&[Key::ch('j'), Key::ch('E')]);
    let Mode::Document(form) = &s.state.mode else {
        panic!("{:?}", s.state.mode);
    };
    assert_eq!(
        form.kind,
        DocumentKind::Message {
            trial: Box::new(trial()),
            step: 2,
            insert: false
        }
    );
}

#[test]
fn a_read_only_session_refuses_every_change_and_names_the_command() {
    let mut model = model();
    model
        .refinements
        .insert(trial(), Slot::Ready(refinement(None, true)));
    let mut s = Session::new(model);
    s.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
    ]);
    for (key, command) in [
        ('X', "trajectories annotate"),
        ('W', "trajectories commit"),
        ('@', "trajectories replay"),
    ] {
        s.keys(&[Key::ch(key)]);
        assert!(requests(&mut s).is_empty());
        let said = &s.state.notice.as_ref().unwrap().text;
        assert!(
            said.contains("read-only") && said.contains(command),
            "{said}"
        );
    }
    // Looking is not changing.
    s.keys(&[Key::ch('P')]);
    assert!(s.state.projected);
}

#[test]
fn the_demo_trajectory_is_refined_through_the_sdk_and_its_run_left_as_it_was() {
    use splinter_app::control::AnnotateAsk;
    use splinter_app::demo;
    use splinter_app::read::{RefinementSource, RunDirectories};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let before = crate::fixture::files(&run);
    // seed: the observations' intervals; nothing here draws one.
    let source = RunDirectories::discover(&project.root)
        .with_seed(3)
        .with_services(demo::services(&project.root).unwrap());
    let config = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    let control = demo::control(&project.root, &config, None, 3).unwrap();
    let trial = TrialKey {
        run: splinter_app::model::RunId(demo::RUN.into()),
        stage: "local".into(),
        pass: "local".into(),
        task: "train/001-first".into(),
        slot: 0,
        attempt: 0,
    };
    let read = source.refinement(&trial).unwrap();
    assert!(read.effective.is_empty());
    let record = read.record.clone().unwrap();
    assert_eq!(record.dataset, "the dataset sft");
    assert!(record.tokens.is_none() && record.tokens_unavailable.is_some());
    assert_eq!(record.evidence, "original");

    // Supervising the request is refused with the SDK's reason.
    let ask = |step: u64, marking| {
        Request::Annotate(Box::new(AnnotateAsk {
            trial: trial.clone(),
            messages: vec![read.message(step).unwrap()],
            marking,
            reason: "spec".into(),
            undoing: false,
        }))
    };
    let Outcome::Failed { error, .. } = control.perform(&ask(1, Marking::Supervise)) else {
        panic!("supervising the request is refused");
    };
    assert!(error.contains("user message"), "{error}");
    // The failed action as context, an unneeded check omitted.
    let Outcome::Refined {
        undo: Some(undo), ..
    } = control.perform(&ask(2, Marking::ContextOnly))
    else {
        panic!("annotated");
    };
    assert_eq!(
        undo.reverse,
        vec![(Marking::Restore, vec![read.message(2).unwrap()])]
    );
    control.perform(&ask(7, Marking::Omit));
    let read = source.refinement(&trial).unwrap();
    assert_eq!(read.effective.len(), 2);
    let draft = read.record.clone().unwrap();
    assert_eq!(draft.subject, "draft");
    assert!(draft.replay_required, "{draft:?}");
    assert!(draft.omitted.contains(&7));

    let Outcome::Refined {
        committed: true,
        notice,
        ..
    } = control.perform(&Request::CommitRefinement {
        trial: trial.clone(),
    })
    else {
        panic!("committed");
    };
    assert!(notice.contains("committed as"), "{notice}");
    let read = source.refinement(&trial).unwrap();
    let derived = read.committed.clone().unwrap();
    assert!(read.committed_current);
    assert_eq!(
        read.record.as_ref().unwrap().derived.as_deref(),
        Some(derived.as_str())
    );
    let Outcome::Report { lines, .. } =
        control.perform(&Request::CompareRevisions(Box::new(Revisions {
            trial: trial.clone(),
            from: None,
            to: Some(derived.clone()),
        })))
    else {
        panic!("compared");
    };
    assert!(
        lines
            .iter()
            .any(|l| l.contains("disposition none -> context only")),
        "{lines:#?}"
    );
    assert!(lines.iter().any(|l| l.contains("left out")), "{lines:#?}");
    // Without a controller, no replay starts, and it says why.
    let Outcome::Failed { error, .. } = control.perform(&Request::Replay {
        trial: Box::new(trial.clone()),
        derived,
    }) else {
        panic!("refused");
    };
    assert!(error.contains("cannot name itself"), "{error}");
    assert_eq!(
        crate::fixture::files(&run),
        before,
        "the run is left as it was"
    );
}
