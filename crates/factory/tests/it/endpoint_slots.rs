// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that keep a model server
// busy without queueing it past its deadlines, for its clients. If your team
// needs expertise in running many model calls against a few inference
// servers, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A server decodes as many requests together as it has slots, and the run
//! asks it no more at once than that however many stages and items ask: the
//! bound belongs to the endpoint, so a request does not wait in the server's
//! queue spending its deadline.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::Models;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::teacher_judge::{author, docs, recipe, run, Roles, MODELS};

/// A server that answers each request after a pause and remembers the most
/// requests it was ever asked together.
struct Server {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

#[async_trait::async_trait]
impl ModelProvider for Server {
    fn name(&self) -> &str {
        "server"
    }
    fn model_name(&self) -> &str {
        "model-1"
    }
    async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(40)).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta("Nobody can say.".into())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// The student is the one server, declared to decode `slots` requests
/// together; every stage that asks for it is given a model of its own.
struct Classroom {
    others: Roles,
    server: Arc<Server>,
    slots: usize,
}

impl Models for Classroom {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        if binding.model == "org/student" {
            return Ok(
                Model::new(self.server.clone(), "scripted/org/student").with_slots(self.slots)
            );
        }
        self.others.model(binding)
    }
}

/// Two stages that ask the one server for every task at once are asked of it
/// no more than its slots together.
#[test]
fn stages_asking_one_endpoint_together_never_exceed_its_slots() {
    const SLOTS: usize = 3;
    let server = Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: SLOTS,
    };
    let stages = "  - id: first
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
  - id: second
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student, attempts: 2 }
";
    let repo = docs();
    // The controller runs both stages beside each other; each stage's items
    // would, unbound, ask the server all at once.
    let (_, result) = run(
        &repo,
        &recipe(MODELS, stages).replace("KIND", "recall"),
        &models,
        None,
    );
    result.unwrap();
    let peak = server.peak.load(Ordering::SeqCst);
    assert!(
        peak <= SLOTS,
        "{peak} requests were with the server together"
    );
    assert!(peak > 1, "the server was asked one request at a time");
}
