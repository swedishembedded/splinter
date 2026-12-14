// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training records a person refines message
// by message without losing what the agent really did, for its clients. If
// your team needs expertise in curating agent trajectories for fine-tuning,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a person's dispositions decide each message of a chat record as
//! the table says:
//!
//! | Disposition | Training context | Training loss |
//! |---|---|---|
//! | supervise | included | included |
//! | context only | included | excluded |
//! | omit | excluded | excluded |
//!
//! Supervision applies only to what the objective can supervise (an
//! assistant action); omitting an action takes its tool results with it; a
//! replaced or added message takes the place it names. A refined record is
//! checked for its structure (order, call and result pairing, references,
//! tool definitions, the system turn), every problem named, never dropped.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use serde_json::json;
use splinter_data::refine::{
    refine, structural_problems, Disposition, Edit, NewCall, NewMessage, Origin, Refinement,
};
use splinter_data::RecordBody;

/// A record of four agent steps: step 2 reads a file, step 3 fails a
/// command, step 4 writes the fix, step 5 answers.
fn record() -> (RecordBody, Vec<Option<u64>>) {
    let body: RecordBody = serde_json::from_value(json!({
        "shape": "chat",
        "tools": [
            { "type": "function", "function": { "name": "shell", "parameters": {} } },
        ],
        "messages": [
            { "role": "system", "content": "You are an agent.", "train": false },
            { "role": "user", "content": "Fix the build.", "train": false },
            { "role": "assistant", "content": "", "train": true, "tool_calls": [
                { "id": "s2-a", "type": "function", "function": { "name": "shell", "arguments": "{\"cmd\":\"cat Makefile\"}" } } ] },
            { "role": "tool", "content": "all: build", "tool_call_id": "s2-a", "train": false },
            { "role": "assistant", "content": "", "train": true, "tool_calls": [
                { "id": "s3-a", "type": "function", "function": { "name": "shell", "arguments": "{\"cmd\":\"make\"}" } } ] },
            { "role": "tool", "content": "error: no rule", "tool_call_id": "s3-a", "train": false },
            { "role": "assistant", "content": "", "train": true, "tool_calls": [
                { "id": "s4-a", "type": "function", "function": { "name": "shell", "arguments": "{\"cmd\":\"echo build: > Makefile\"}" } } ] },
            { "role": "tool", "content": "", "tool_call_id": "s4-a", "train": false },
            { "role": "assistant", "content": "Fixed.", "train": true },
        ],
    }))
    .unwrap();
    let steps = vec![
        None,
        None,
        Some(2),
        Some(2),
        Some(3),
        Some(3),
        Some(4),
        Some(4),
        Some(5),
    ];
    (body, steps)
}

fn messages(body: &RecordBody) -> Vec<(String, bool)> {
    let RecordBody::Chat { messages, .. } = body else {
        panic!("a chat record")
    };
    messages.iter().map(|m| (m.role.clone(), m.train)).collect()
}

fn refined(dispositions: &[(u64, Disposition)], edits: Vec<Edit>) -> (RecordBody, Vec<Origin>) {
    let (mut body, steps) = record();
    let refinement = Refinement {
        dispositions: dispositions.iter().copied().collect::<BTreeMap<_, _>>(),
        edits,
    };
    let origins = refine(&mut body, &steps, &refinement).unwrap();
    (body, origins)
}

#[test]
fn each_disposition_decides_context_and_loss_as_the_table_says() {
    // Context only: in the context, out of the loss.
    let (body, origins) = refined(&[(3, Disposition::ContextOnly)], Vec::new());
    assert_eq!(messages(&body)[4], ("assistant".to_owned(), false));
    assert_eq!(origins[4], Origin::Step(3));
    // Omit: out of both, with the result that answered it.
    let (body, origins) = refined(&[(2, Disposition::Omit)], Vec::new());
    assert_eq!(messages(&body).len(), 7);
    assert!(!origins.contains(&Origin::Step(2)));
    assert!(structural_problems(&body).is_empty());
    // Supervise: in both, even where the projection left it out of the loss.
    let (mut body, steps) = record();
    if let RecordBody::Chat { messages, .. } = &mut body {
        messages[4].train = false;
    }
    let supervise = Refinement {
        dispositions: BTreeMap::from([(3, Disposition::Supervise)]),
        edits: Vec::new(),
    };
    refine(&mut body, &steps, &supervise).unwrap();
    assert_eq!(messages(&body)[4], ("assistant".to_owned(), true));
}

#[test]
fn supervision_applies_only_to_what_the_objective_can_supervise() {
    let (mut body, mut steps) = record();
    // The request is a step of the trajectory too.
    steps[1] = Some(1);
    let refused = refine(
        &mut body,
        &steps,
        &Refinement {
            dispositions: BTreeMap::from([(1, Disposition::Supervise)]),
            edits: Vec::new(),
        },
    )
    .unwrap_err();
    assert_eq!(refused.len(), 1);
    assert!(refused[0].contains("user"), "{refused:?}");
}

#[test]
fn a_replaced_or_added_message_takes_the_place_it_names() {
    let correction = NewMessage {
        role: "assistant".into(),
        content: String::new(),
        tool_calls: vec![NewCall {
            name: "shell".into(),
            arguments: json!({ "cmd": "make all" }),
            result: Some("ok".into()),
        }],
    };
    let (body, origins) = refined(
        &[],
        vec![
            Edit::Replace {
                step: 3,
                message: correction.clone(),
            },
            Edit::Insert {
                after: 4,
                message: NewMessage {
                    role: "assistant".into(),
                    content: "Checking.".into(),
                    tool_calls: Vec::new(),
                },
            },
        ],
    );
    assert_eq!(origins[4], Origin::Edit(0));
    assert_eq!(origins[5], Origin::Edit(0));
    assert_eq!(origins[8], Origin::Edit(1));
    let RecordBody::Chat { messages, .. } = &body else {
        panic!("a chat record")
    };
    assert_eq!(messages[5].content, "ok");
    assert!(messages[4].train);
    assert!(
        structural_problems(&body).is_empty(),
        "{:?}",
        structural_problems(&body)
    );
    // A step the record does not hold cannot be edited.
    let (mut body, steps) = record();
    assert!(refine(
        &mut body,
        &steps,
        &Refinement {
            dispositions: BTreeMap::new(),
            edits: vec![Edit::Replace {
                step: 9,
                message: correction,
            }],
        },
    )
    .is_err());
}

#[test]
fn a_broken_record_is_refused_with_each_problem() {
    let broken: RecordBody = serde_json::from_value(json!({
        "shape": "chat",
        "tools": [ { "type": "function", "function": { "name": "shell", "parameters": {} } } ],
        "messages": [
            { "role": "user", "content": "Go.", "train": true },
            { "role": "system", "content": "Late system turn.", "train": false },
            { "role": "tool", "content": "orphan", "tool_call_id": "nobody", "train": false },
            { "role": "assistant", "content": "", "train": false, "tool_calls": [
                { "id": "c1", "type": "function", "function": { "name": "edit", "arguments": "{}" } } ] },
            { "role": "assistant", "content": "Done.", "train": false },
        ],
    }))
    .unwrap();
    let problems = structural_problems(&broken);
    let said = |what: &str| problems.iter().any(|p| p.problem.contains(what));
    assert!(said("system"), "{problems:?}");
    assert!(said("answers no call"), "{problems:?}");
    assert!(said("no result"), "{problems:?}");
    assert!(said("not declared"), "{problems:?}");
    assert!(said("supervised"), "{problems:?}");
}
