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
use splinter_factory::run::ItemRetry;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::calibration::CALIBRATED;
use crate::repo::connections;
use crate::teacher_judge::{
    author, docs, items, recipe, run, run_on, run_retrying, Roles, FACTS, MODELS,
};

/// A server that answers each request after a pause and remembers the most
/// requests it was ever asked together.
struct Server {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    /// How long each request takes.
    pause: Duration,
    /// How many requests it was ever asked.
    asked: AtomicUsize,
    /// What it says.
    reply: &'static str,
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
        self.asked.fetch_add(1, Ordering::SeqCst);
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(self.pause).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(self.reply.into())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// The `served` role is the one server, declared to decode `slots` requests
/// together; every stage that asks for it is given a model of its own.
struct Classroom {
    others: Roles,
    server: Arc<Server>,
    /// What the host declares of the server; `None`: nothing, as a host that
    /// does not know the server's slots.
    slots: Option<usize>,
    /// How long the server may take to answer a request with its first
    /// byte; `None`: the host states no limit.
    first_response: Option<Duration>,
    served: &'static str,
}

impl Models for Classroom {
    fn model(&self, binding: &ModelBinding) -> Result<Model, String> {
        if binding.model == self.served {
            let mut model = Model::new(self.server.clone(), format!("scripted/{}", binding.model));
            if let Some(limit) = self.first_response {
                model = model.with_first_response(limit);
            }
            return Ok(match self.slots {
                Some(slots) => model.with_slots(slots),
                None => model,
            });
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
        pause: Duration::from_millis(150),
        asked: AtomicUsize::new(0),
        reply: "Nobody can say.",
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: Some(SLOTS),
        first_response: None,
        served: "org/student",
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

/// A call's deadline is the time its work may take, not the time it waits for
/// the endpoint's turn: with one slot and verdicts that take most of a
/// deadline, two stages asking the judge at once both measure every answer
/// (each verdict waits for the other stage's, so a deadline that counted the
/// wait would drop one). A verdict takes well over half of the deadline and
/// two in a row exceed it, so the slack that remains is what a loaded machine
/// may add before a verdict that did not wait is dropped.
#[test]
fn a_verdict_waiting_for_its_endpoints_turn_does_not_spend_its_deadline() {
    let server = Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        pause: Duration::from_millis(1400),
        asked: AtomicUsize::new(0),
        reply: "PASS it says what the reference says",
    });
    let models = Classroom {
        others: Roles::new([
            ("org/author", author()),
            ("org/student", crate::teacher_judge::student()),
        ]),
        server: server.clone(),
        slots: Some(1),
        first_response: None,
        served: "org/judge",
    };
    // seed: the calibration states the seed of its draw; the answers are all taken.
    let stages = format!(
        "{}  - id: recalibrated
    uses: judge.calibrate
    inputs: {{ answers: [$stages.answered.answers] }}
    with: {{ judge: judge, seed: 4, min_passes: 2, min_fails: 2, deadline_seconds: 2 }}
",
        CALIBRATED.replace("min_fails: 2", "min_fails: 2, deadline_seconds: 2")
    );
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &models,
        None,
    );
    result.unwrap();
    // Every labelled answer is judged by both stages: a verdict that timed
    // out in the queue is recorded as the judge giving no reply.
    for stage in ["calibrated", "recalibrated"] {
        let dir = dir.path().join(stage);
        let calibration = crate::teacher_judge::json_of(&dir.join("calibration.json"));
        assert_eq!(calibration["n"], FACTS.len(), "{stage}: {calibration}");
        let measurements = std::fs::read_to_string(dir.join("measurements.jsonl")).unwrap();
        let timed_out = measurements
            .lines()
            .filter(|line| line.contains("\"Timeout\""))
            .count();
        assert_eq!(timed_out, 0, "{stage}: {measurements}");
    }
}

/// The same holds for an answer: with one slot and replies near the deadline,
/// two stages asking the student at once are each answered whole, and no
/// request is dropped from the queue for the time it waited.
#[test]
fn an_answer_waiting_for_its_endpoints_turn_does_not_spend_its_deadline() {
    let server = Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        pause: Duration::from_millis(700),
        asked: AtomicUsize::new(0),
        reply: "Nobody can say.",
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: Some(1),
        first_response: None,
        served: "org/student",
    };
    let stages = "  - id: first
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student, deadline_seconds: 1 }
  - id: second
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student, attempts: 2, deadline_seconds: 1 }
";
    let (dir, result) = run_retrying(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "recall"),
        connections(),
        &models,
        None,
        ItemRetry {
            attempts: 1,
            first_pause: Duration::from_millis(1),
        },
    );
    result.unwrap();
    let answered = items(dir.path(), "first").len() + 2 * items(dir.path(), "second").len();
    assert!(
        answered > 2,
        "{answered} calls do not queue behind one slot"
    );
    assert_eq!(
        server.asked.load(Ordering::SeqCst),
        answered,
        "{answered} calls were due: one was dropped for the time it waited for its turn"
    );
}

/// A connection says how many requests its server decodes together, because
/// the host cannot know: stages asking the server through it are asked of it
/// no more at once than that, and the items of a stage are scheduled by the
/// same number.
#[test]
fn a_connection_that_states_its_slots_is_never_asked_more_at_once() {
    const SLOTS: usize = 2;
    let server = Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        pause: Duration::from_millis(150),
        asked: AtomicUsize::new(0),
        reply: "Nobody can say.",
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: None,
        first_response: None,
        served: "org/student",
    };
    let connections = splinter_factory::connections::Connections::parse(&format!(
        "connections:
  brain: {{ protocol: openai, url: \"http://127.0.0.1:8990/v1\", slots: {SLOTS} }}
  hosted: {{ protocol: openai, url: \"https://example.invalid/v1\", token: \"file:/run/keys/sven.key\" }}
"
    ))
    .unwrap();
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
    let (_, result) = run_on(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "recall"),
        connections,
        &models,
        None,
    );
    result.unwrap();
    let peak = server.peak.load(Ordering::SeqCst);
    assert!(
        peak <= SLOTS,
        "{peak} requests were with a server whose connection states {SLOTS} slots"
    );
    assert!(peak > 1, "the server was asked one request at a time");
}

/// The first-byte limit tells a dead server from a slow one, so it runs from
/// the moment a request is sent, not from the moment it asks for the
/// endpoint's turn: with one slot, replies a little shorter than the limit and
/// several stages asking at once, every call is answered by its first request.
#[test]
fn waiting_for_the_endpoints_turn_does_not_spend_the_first_byte_limit() {
    let server = Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        pause: Duration::from_millis(700),
        asked: AtomicUsize::new(0),
        reply: "Nobody can say.",
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: Some(1),
        first_response: Some(Duration::from_secs(1)),
        served: "org/student",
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
    // A call that fails is asked again at once, so a retry shows in `asked`.
    let (dir, result) = run_retrying(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "recall"),
        connections(),
        &models,
        None,
        ItemRetry {
            attempts: 2,
            first_pause: Duration::from_millis(1),
        },
    );
    result.unwrap();
    let answered = items(dir.path(), "first").len() + 2 * items(dir.path(), "second").len();
    assert!(
        answered > 2,
        "{answered} calls do not queue behind one slot"
    );
    assert_eq!(
        server.asked.load(Ordering::SeqCst),
        answered,
        "{answered} calls asked: a call was asked again because its wait for the turn spent the first-byte limit"
    );
}

/// The limit still tells a dead server from a busy one: a server that does
/// not answer a request it was sent within the limit fails the call.
#[test]
fn a_server_that_does_not_answer_a_sent_request_in_the_first_byte_limit_fails_the_call() {
    let server = Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        pause: Duration::from_millis(1500),
        asked: AtomicUsize::new(0),
        reply: "Nobody can say.",
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server,
        slots: Some(1),
        first_response: Some(Duration::from_secs(1)),
        served: "org/student",
    };
    let stages = "  - id: first
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: student }
";
    let (_, result) = run_retrying(
        &docs(),
        &recipe(MODELS, stages).replace("KIND", "recall"),
        connections(),
        &models,
        None,
        ItemRetry {
            attempts: 1,
            first_pause: Duration::from_millis(1),
        },
    );
    let failure = result.unwrap_err();
    assert!(failure.contains("no response headers"), "{failure}");
}
