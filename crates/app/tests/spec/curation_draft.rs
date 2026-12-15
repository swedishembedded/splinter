// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: a curation proposal's dispositions are changed where the messages
//! are. From the Curation view, a queued proposal is changed in the
//! conversation viewer: its trajectory opens with the proposal's
//! dispositions as a draft in place of the refinement's; setting a message
//! (`S`, `X`, `D`, with a reason) or restoring it (`U`) changes the draft
//! and writes nothing; `W` writes the change as the person's decision
//! through the verdict's save (`decide`, the review and annotation writers,
//! a curation example of the correction), and once saved the draft is
//! gone. A read-only session changes nothing.

use splinter_app::control::{Outcome, Request};
use splinter_app::document::DocumentKind;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::Key;
use splinter_app::menu::MenuAction;
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::{Effect, Event};

use crate::curation::{choose, with_curation};
use crate::fixture::{key, Session, ENTER};
use crate::refinement::{refinement, TRACE};

/// The Curation view's queue with the proposal for `train/b#0.0` selected,
/// its conversation and refinement read.
fn queued(read_only: bool) -> Session {
    let mut model = with_curation();
    model
        .refinements
        .insert(key("train/b", 0), Slot::Ready(refinement(None, false)));
    let mut s = Session::new(model);
    s.state.read_only = read_only;
    s.keys(&[Key::ch('u')]);
    s.state.focus = Pane::Queue;
    s.state.pane_mut(Pane::Queue).selected =
        Some(RowId::Queued("vim-sft".into(), "train/b-trace".into()));
    s.event(Event::Data);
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

/// The header lines of the conversation on screen.
fn headers(s: &Session) -> Vec<String> {
    splinter_app::project::conversation_view(&s.state, &s.model)
        .into_iter()
        .map(|l| l.text)
        .filter(|t| t.contains("step") || t.contains("draft"))
        .collect()
}

#[test]
fn a_proposals_dispositions_are_changed_in_the_conversation_and_written_as_the_decision() {
    let mut s = queued(false);
    choose(&mut s, MenuAction::ChangeInConversation);
    assert_eq!(s.state.view(), View::Conversation);
    assert_eq!(s.state.location.trial, Some(key("train/b", 0)));
    let shown = headers(&s).join("\n");
    assert!(shown.contains("the curation proposal"), "{shown}");
    assert!(
        !shown.contains("[omit]"),
        "the refinement's own dispositions give way to the proposal's: {shown}"
    );
    assert!(shown.contains("[context only]"), "{shown}");

    // Step 3 omitted with a reason: the draft changes, nothing is written.
    requests(&mut s);
    s.state.focus = Pane::Conversation;
    s.state.pane_mut(Pane::Conversation).selected = Some(RowId::Step(2));
    s.keys(&[Key::ch('D')]);
    assert!(matches!(s.state.mode, Mode::Reason(_)));
    s.typed("it repeats the step before");
    s.keys(&[ENTER]);
    assert!(requests(&mut s).is_empty(), "a draft writes nothing");
    assert!(headers(&s).join("\n").contains("[omit]"));

    // Step 2 restored to the projection's own decision.
    s.state.pane_mut(Pane::Conversation).selected = Some(RowId::Step(1));
    s.keys(&[Key::ch('U')]);
    s.typed("its result was used after all");
    s.keys(&[ENTER]);
    assert!(requests(&mut s).is_empty());

    // Step 4 kept as context.
    s.state.pane_mut(Pane::Conversation).selected = Some(RowId::Step(3));
    s.keys(&[Key::ch('X')]);
    s.typed("it only reads");
    s.keys(&[ENTER]);
    assert!(requests(&mut s).is_empty());

    // W writes the change as the person's decision.
    s.keys(&[Key::ch('W')]);
    let asked = requests(&mut s);
    let [Request::SaveDocument { kind, text }] = asked.as_slice() else {
        panic!("{asked:?}");
    };
    assert_eq!(
        *kind,
        DocumentKind::CurationDecision {
            proposal: "bb22".into(),
            task: "train/b".into(),
        }
    );
    let verdict: serde_yaml::Value = serde_yaml::from_str(text).unwrap();
    assert_eq!(verdict["verdict"], "change", "{text}");
    let decision = &verdict["decision"];
    assert_eq!(decision["admission"]["decision"], "approve", "{text}");
    let messages = decision["messages"].as_sequence().unwrap();
    assert_eq!(messages.len(), 2, "step 2 restored: {text}");
    assert_eq!(messages[0]["message"], format!("{TRACE}#3").as_str());
    assert_eq!(messages[0]["disposition"], "omit");
    assert_eq!(messages[0]["reason"], "it repeats the step before");
    assert_eq!(messages[1]["message"], format!("{TRACE}#4").as_str());
    assert_eq!(messages[1]["disposition"], "context-only", "{text}");

    // Saved, the draft is gone and the refinement shows again.
    s.event(Event::Controlled(Outcome::DocumentSaved {
        kind: kind.clone(),
        notice: "Changed the proposal".into(),
    }));
    assert!(s.state.curation_draft.is_none());
    assert!(!headers(&s).join("\n").contains("the curation proposal"));
}

#[test]
fn a_read_only_session_changes_no_proposal() {
    let mut s = queued(true);
    choose(&mut s, MenuAction::ChangeInConversation);
    assert!(s.state.curation_draft.is_none());
    assert_ne!(s.state.view(), View::Conversation);
}
