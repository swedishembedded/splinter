// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Curation view as drawn: a curation policy whose decision model
//! proposed about the demo run's first trials, the queue beside the
//! policies, a proposal beside its trajectory, each row registered where
//! it is drawn.

use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Hit, Key};
use splinter_app::model::{
    Curation, PolicyKind, PolicyRow, ProposalView, ProposedMessage, QueueRow, RunId,
};
use splinter_app::value::Slot;
use splinter_app::Model;

use super::Screen;

/// A curation policy whose decision model proposed about the first two
/// trials of the finished run's attempt stage, neither calibrated yet.
pub(super) fn of(model: &Model) -> Curation {
    let trials = model
        .trials_of(&RunId(demo::RUN.into()), "local")
        .and_then(Slot::value)
        .unwrap();
    let entry = |n: usize, admission: &str| QueueRow {
        policy: "vim-sft".into(),
        trace: format!("{n:064x}"),
        trial: trials[n].key.clone(),
        slot: format!("local/{}/{}", trials[n].key.task, trials[n].key.slot),
        group: "needs-person".into(),
        person: None,
        proposal: Some(ProposalView {
            id: format!("blake3:{n:064x}"),
            admission: Some(admission.into()),
            objectives: if admission == "approve" {
                vec!["sft".into()]
            } else {
                Vec::new()
            },
            reason: "the verifier passed it".into(),
            needs_person: false,
            binding: "brain:Qwen/Qwen3-4B".into(),
            problems: Vec::new(),
            messages: vec![ProposedMessage {
                step: 2,
                disposition: "context-only".into(),
                reason: "its result was not used".into(),
            }],
            decision: String::new(),
        }),
        routing: vec!["its model is not calibrated well enough".into()],
        grades: Vec::new(),
    };
    let policy = PolicyRow {
        name: "vim-sft".into(),
        file: "policies/vim-sft.yaml".into(),
        kind: PolicyKind::Curation,
        version: Some(1),
        problems: Vec::new(),
        counts: [("needs-person".to_owned(), 2)].into_iter().collect(),
        routine: 0,
        calibrations: Vec::new(),
        released: None,
        disagreements: Vec::new(),
    };
    let grading = PolicyRow {
        name: "careful".into(),
        file: "policies/careful.yaml".into(),
        kind: PolicyKind::Grading,
        counts: Default::default(),
        ..policy.clone()
    };
    Curation {
        policies: vec![grading, policy],
        queues: [(
            "vim-sft".to_owned(),
            vec![entry(0, "approve"), entry(1, "reject")],
        )]
        .into_iter()
        .collect(),
        batches: Vec::new(),
        imported: 0,
        problems: Vec::new(),
    }
}

#[test]
fn the_curation_view_draws_the_queue_beside_the_policies_and_a_proposal_beside_its_trajectory() {
    let mut s = Screen::new(120, 32);
    s.keys(&[Key::ch('u'), Key::ch('l')]);
    assert_eq!(s.state.view(), View::Curation);
    let text = s.text();
    assert!(text.contains("Review queue of vim-sft"), "{text}");
    assert!(text.contains("needs-person 2"), "{text}");
    assert!(text.contains("Proposal for train/001-first"), "{text}");
    assert!(
        text.contains("#2 agent -> context-only (its result was not used)"),
        "the proposed disposition is drawn on its message: {text}"
    );
    assert!(text.contains("a person must review it"), "{text}");
    // A queued trajectory is clicked where its task is drawn.
    let (x, y) = s.find("needs-person train/001-first").unwrap();
    let Some(Hit::Row { pane, row }) = s.hits.at(x + 1, y) else {
        panic!("no row at the queue's first entry: {text}");
    };
    assert_eq!(*pane, Pane::Queue);
    assert!(matches!(row, RowId::Queued(policy, _) if policy == "vim-sft"));
    // The policies, each with its calibration.
    s.keys(&[Key::ch('h'), Key::ch('j')]);
    let text = s.text();
    assert!(text.contains("uncalibrated"), "{text}");
    assert!(
        text.contains("none: every proposal goes to a person"),
        "{text}"
    );
}
