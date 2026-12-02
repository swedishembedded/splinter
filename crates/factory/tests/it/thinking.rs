// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose model calls are
// asked the same way every time, for its clients. If your team needs
// expertise in running reasoning models in data pipelines without paying for
// their reasoning on every request, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Whether a model reasons before it answers is a setting of the connection
//! it is reached through, stated in the connections a run pins, handed to the
//! host with every model it is asked for, and part of what a stage's product
//! is identified by: a run asked to think is not a run asked not to.

use std::sync::Mutex;

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::connections::Connections;
use splinter_factory::execute::{Models, Thinking};

use crate::repo::{connections, CONNECTIONS};
use crate::teacher_judge::{author, docs, recipe, run_on, student, Roles, MODELS};

/// The roles of a classroom, each connection asked for recorded with the
/// thinking it was asked with.
struct Recording {
    roles: Roles,
    asked: Mutex<Vec<(String, Thinking)>>,
}

impl Models for Recording {
    fn model(&self, binding: &ModelBinding, thinking: Thinking) -> Result<Model, String> {
        self.asked
            .lock()
            .unwrap()
            .push((binding.connection.clone(), thinking));
        self.roles.model(binding, thinking)
    }
}

fn recording() -> Recording {
    Recording {
        roles: Roles::new([("org/author", author()), ("org/student", student())]),
        asked: Mutex::default(),
    }
}

/// The recipe of one generating stage, whose model is on `hosted`.
fn generating() -> String {
    recipe(MODELS, "").replace("KIND", "recall")
}

/// What the generator's model was asked with when a run over `connections`
/// generated, and the digest of the stage that did.
fn generated_over(connections: Connections) -> (Vec<(String, Thinking)>, String, String) {
    let roles = recording();
    let (_dir, result) = run_on(&docs(), &generating(), connections, &roles, None);
    let manifest = result.unwrap();
    let stage = manifest
        .stages
        .iter()
        .find(|s| s.key == "generated")
        .unwrap()
        .stage
        .to_string();
    let asked = roles.asked.lock().unwrap().clone();
    (asked, stage, manifest.lock.connections.to_string())
}

/// What the host is told of a model: whether it reasons, and whether its
/// connection said so (a hosted API is sent the control only then).
fn asked(on: bool, stated: bool) -> Thinking {
    Thinking { on, stated }
}

#[test]
fn a_model_is_asked_not_to_think_unless_the_run_or_its_connection_says_so() {
    let (off, ..) = generated_over(connections().with_default_thinking(None));
    assert_eq!(off, [("hosted".to_owned(), asked(false, false))]);

    // A run asked to think states it: a hosted API is sent the control then.
    let (on, ..) = generated_over(connections().with_default_thinking(Some(true)));
    assert_eq!(on, [("hosted".to_owned(), asked(true, true))]);

    // A connection's own setting beats the run's, either way.
    let own = |thinking: bool| {
        Connections::parse(&CONNECTIONS.replace(
            "protocol: openai, url: \"https://example.invalid/v1\"",
            &format!("protocol: openai, thinking: {thinking}, url: \"https://example.invalid/v1\""),
        ))
        .unwrap()
    };
    let (kept_off, ..) = generated_over(own(false).with_default_thinking(Some(true)));
    assert_eq!(kept_off, [("hosted".to_owned(), asked(false, true))]);
    let (kept_on, ..) = generated_over(own(true).with_default_thinking(None));
    assert_eq!(kept_on, [("hosted".to_owned(), asked(true, true))]);
}

#[test]
fn thinking_is_part_of_the_stage_identity_and_of_the_pinned_connections() {
    let (_, off_stage, off_lock) = generated_over(connections().with_default_thinking(None));
    let (_, on_stage, on_lock) = generated_over(connections().with_default_thinking(Some(true)));
    assert_ne!(off_stage, on_stage, "the same product for both settings");
    assert_ne!(
        off_lock, on_lock,
        "the lock does not say how models are asked"
    );
    let (_, again, _) = generated_over(connections().with_default_thinking(None));
    assert_eq!(off_stage, again, "the same setting is the same product");
}
