// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that fits a document into
// the context of the small local model that reads it, for its clients. If
// your team needs expertise in running document learning on models with
// short contexts, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a generation window is sized to the generator model's context. No
//! request is larger than the context leaves room for, whatever the
//! sections a window would hold; every section is still shown, and a section
//! longer than any window is cut so that its end is shown too.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use crate::common;

use common::{scratch_context, Scripted};
use serde_json::json;
use splinter_agent::CancelToken;
use splinter_core::model_ref::ModelRef;
use splinter_pipelines::sources::{self, SourceTarget};
use splinter_pipelines::tasks::{generate, Generation};

/// The generator's context, small enough that eight of the sections below do
/// not fit a request beside the brief.
const CONTEXT_TOKENS: u32 = 7500;

/// The sections of the document, in as many requests as a pass may make at
/// three sections each (the title is a section of its own).
const SECTIONS: usize = 11;

/// A document of `sections` sections of a couple of kilobytes each, every one
/// carrying its own marker.
fn document(sections: usize) -> String {
    let mut text = String::from("# Notes\n\n");
    for n in 0..sections {
        text.push_str(&format!(
            "## S{n}\n\nMARK-{n} is stated here. {}\n\n",
            "The statement is repeated for length. ".repeat(50)
        ));
    }
    text
}

/// Generates `recall` tasks from `text` through a generator whose context is
/// `CONTEXT_TOKENS`; the model's requests are returned with the client's
/// token estimate of each.
fn generate_from(test: &str, text: &str) -> Vec<(String, usize)> {
    let policy = Scripted::new(|_| json!({ "tasks": [] }).to_string()).with_context(CONTEXT_TOKENS);
    let (scratch, ctx) = scratch_context(test, policy.clone(), false);
    let dir = scratch.0.join("docs");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("notes.md"), text).unwrap();
    let target = SourceTarget::from_learn_arg(&dir.display().to_string()).unwrap();
    let id = sources::add(&ctx, &target).unwrap().source.id;
    generate(
        &ctx,
        &Generation {
            sources: &[id],
            sections: &[],
            kinds: &["recall".to_string()],
            generator: &ModelRef::policy_default(),
            goal: None,
            author: None,
            written: &[],
            denoise_seed: None,
            deadline: None,
            cancel: CancelToken::new(),
        },
    )
    .unwrap();
    let prompts = policy.prompts.lock().unwrap().clone();
    let estimates = policy.estimates.lock().unwrap().clone();
    prompts
        .into_iter()
        .zip(estimates)
        .filter(|(prompt, _)| prompt.contains("You write training tasks"))
        .collect()
}

#[test]
fn no_request_is_larger_than_the_generators_context_and_every_section_is_shown() {
    let requests = generate_from("window-fits", &document(SECTIONS));
    assert!(
        requests.len() > 1,
        "the sections do not fit one request: {} requests",
        requests.len()
    );
    for (_, estimate) in &requests {
        assert!(
            *estimate < CONTEXT_TOKENS as usize,
            "a request of {estimate} tokens over a context of {CONTEXT_TOKENS}"
        );
    }
    let shown: String = requests.iter().map(|(prompt, _)| prompt.as_str()).collect();
    for n in 0..SECTIONS {
        assert!(shown.contains(&format!("MARK-{n} ")), "section {n} shown");
    }
}

#[test]
fn a_section_longer_than_the_context_is_cut_and_its_end_is_shown() {
    let mut text = String::from("# Notes\n\n## Long\n\nMARK-FIRST opens it.\n\n");
    for n in 0..40 {
        text.push_str(&format!(
            "Paragraph {n} of the long section says something. {}\n\n",
            "More of the same follows here. ".repeat(6)
        ));
    }
    text.push_str("MARK-LAST closes it.\n");
    let requests = generate_from("window-cut", &text);
    for (_, estimate) in &requests {
        assert!(*estimate < CONTEXT_TOKENS as usize, "{estimate} tokens");
    }
    let shown: String = requests.iter().map(|(prompt, _)| prompt.as_str()).collect();
    assert!(shown.contains("MARK-FIRST "), "its start");
    assert!(shown.contains("MARK-LAST "), "its end");
}
