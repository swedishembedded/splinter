// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced back to the trial and step it was made from, for its clients. If
// your team needs expertise in auditable fine-tuning data, you can procure
// our services by sending an email to info@swedishembedded.com.

//! A dataset record's supervised messages, each named with the step of its
//! trial's trace it renders: the agent step that made the same tool calls,
//! or said the same final answer.

use std::collections::BTreeSet;

use splinter_factory::query::{self, Page, Split};

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE, TRAINING};

#[test]
fn each_supervised_message_names_the_trace_step_it_renders() {
    let repo = Repo::new();
    let recipe = &RECIPE[..RECIPE.find(TRAINING).unwrap()];
    let dir = tempfile::tempdir().unwrap();
    run(
        &resolved(&repo, recipe),
        dir.path(),
        &FakeBackend::with(Outcome::Pass),
        &FakeTrainer::default(),
    )
    .unwrap();

    let records = query::records(dir.path(), "sft", Split::Train, Page::default()).unwrap();
    assert!(!records.items.is_empty());
    for record in &records.items {
        let provenance = record.provenance.as_ref().unwrap();
        let steps = provenance
            .supervised_steps
            .as_ref()
            .expect("the projection records the step of every supervised message");
        assert_eq!(steps.len(), provenance.supervised_messages.len());
        let trial = query::trial(
            dir.path(),
            provenance.pass.as_deref().unwrap(),
            provenance.slot.as_deref().unwrap(),
            None,
            Page::new(0, 1000).unwrap(),
        )
        .unwrap();
        let trace = trial.trace.unwrap();
        for (&message, step) in provenance.supervised_messages.iter().zip(steps) {
            let step = step.expect("every supervised message is found in its trace");
            let message = &record.record["messages"][message as usize];
            let rendered = trace
                .steps
                .items
                .iter()
                .find(|s| s.step_id == step)
                .expect("a step of the trace");
            assert_eq!(rendered.role, "agent");
            let calls: BTreeSet<String> = message["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|c| c["id"].as_str().map(str::to_owned))
                .collect();
            let made: BTreeSet<String> = rendered
                .tool_calls
                .iter()
                .map(|c| splinter_data::scoped_call_id(step, &c.id))
                .collect();
            if calls.is_empty() {
                assert_eq!(
                    message["content"].as_str().map(str::trim),
                    Some(rendered.content.trim()),
                    "a final answer is the step that said it"
                );
            } else {
                assert_eq!(calls, made, "the step that made the same calls");
            }
        }
    }
}
