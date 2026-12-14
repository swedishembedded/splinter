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
use splinter_factory::execute::{Models, Thinking};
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
    /// When set, the number of requests a request waits to have seen in
    /// flight together before it is answered: whether the host asks the
    /// server that many at once is then decided by its scheduling alone,
    /// not by how fast a loaded machine sends them.
    meet: Option<usize>,
}

/// How long a request waits for the requests it should be asked beside:
/// only a host that never sends them together waits this long.
const STALL: Duration = Duration::from_secs(60);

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
        if let Some(meet) = self.meet {
            let waiting = std::time::Instant::now();
            while self.peak.load(Ordering::SeqCst) < meet && waiting.elapsed() < STALL {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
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
    /// A slow model of another role asking the same endpoint, which holds the
    /// one turn of it for as long as each of its requests takes.
    holder: Option<(&'static str, Arc<Server>)>,
}

impl Models for Classroom {
    fn model(&self, binding: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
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
        if let Some((role, server)) = &self.holder {
            if binding.model == *role {
                let model = Model::new(server.clone(), format!("scripted/{}", binding.model));
                return Ok(model.with_slots(self.slots.unwrap_or(1)));
            }
        }
        self.others.model(binding, _thinking)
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
        meet: Some(2),
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: Some(SLOTS),
        first_response: None,
        served: "org/student",
        holder: None,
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

/// A server that answers each request after `pause`, as a fresh counter.
fn server_pausing(pause: Duration, reply: &'static str) -> Arc<Server> {
    Arc::new(Server {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        pause,
        asked: AtomicUsize::new(0),
        reply,
        meet: None,
    })
}

/// The stage that holds the one turn of the shared endpoint: a tutor that
/// answers each task slowly, under a deadline that outlasts all of them.
const HOLDING: &str = "  - id: held
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: { task: $item }
    with: { model: tutor, deadline_seconds: 120 }
";

/// How long the slow tutor holds the endpoint's one turn per call. Two turns
/// outlast the five-second limits below, so a limit that counted the wait for
/// the turn would expire, while a call that answers at once keeps all five
/// seconds of slack however loaded the machine is.
const TUTOR_TURN: Duration = Duration::from_millis(3000);

/// A call's deadline is the time its work may take, not the time it waits for
/// the endpoint's turn. One slot of a shared endpoint is held by a slow tutor
/// answering under a long deadline; the judge, which answers at once under a
/// deadline of five seconds, is asked in between and measures every answer: a
/// deadline that counted the wait for the turn would drop its verdicts, and
/// the slack that remains is its whole deadline, whatever the machine's load.
#[test]
fn a_verdict_waiting_for_its_endpoints_turn_does_not_spend_its_deadline() {
    let judge = server_pausing(Duration::ZERO, "PASS it says what the reference says");
    let tutor = server_pausing(TUTOR_TURN, "Nobody can say.");
    let models = Classroom {
        others: Roles::new([
            ("org/author", author()),
            ("org/student", crate::teacher_judge::student()),
        ]),
        server: judge,
        slots: Some(1),
        first_response: None,
        served: "org/judge",
        holder: Some(("org/tutor", tutor.clone())),
    };
    // seed: the calibration states the seed of its draw; the answers are all taken.
    let stages = format!(
        "{HOLDING}{}",
        CALIBRATED.replace("min_fails: 2", "min_fails: 2, deadline_seconds: 5")
    );
    let (dir, result) = run(
        &docs(),
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        &models,
        None,
    );
    result.unwrap();
    assert!(
        tutor.asked.load(Ordering::SeqCst) > 1,
        "the tutor held the turn"
    );
    // Every labelled answer is judged: a verdict that timed out in the queue
    // is recorded as the judge giving no reply.
    let dir = dir.path().join("calibrated");
    let calibration = crate::teacher_judge::json_of(&dir.join("calibration.json"));
    assert_eq!(calibration["n"], FACTS.len(), "{calibration}");
    let measurements = std::fs::read_to_string(dir.join("measurements.jsonl")).unwrap();
    let timed_out = measurements
        .lines()
        .filter(|line| line.contains("\"Timeout\""))
        .count();
    assert_eq!(timed_out, 0, "{measurements}");
}

/// The same holds for an answer: the student, answering at once under a
/// deadline of five seconds, is asked while a slow tutor holds the one turn of
/// the endpoint, and every call is answered by its first request, none
/// dropped for the time it waited.
#[test]
fn an_answer_waiting_for_its_endpoints_turn_does_not_spend_its_deadline() {
    let student = server_pausing(Duration::ZERO, "Nobody can say.");
    let tutor = server_pausing(TUTOR_TURN, "Nobody can say.");
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: student.clone(),
        slots: Some(1),
        first_response: None,
        served: "org/judge",
        holder: Some(("org/tutor", tutor)),
    };
    let stages = format!(
        "{HOLDING}  - id: quick
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item }}
    with: {{ model: judge, deadline_seconds: 5 }}
"
    );
    let (dir, result) = run_retrying(
        &docs(),
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        connections(),
        &models,
        None,
        ItemRetry {
            attempts: 1,
            first_pause: Duration::from_millis(1),
        },
    );
    result.unwrap();
    let answered = items(dir.path(), "quick").len();
    assert!(
        answered > 1,
        "{answered} calls do not queue behind one slot"
    );
    assert_eq!(
        student.asked.load(Ordering::SeqCst),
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
        meet: Some(2),
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: server.clone(),
        slots: None,
        first_response: None,
        served: "org/student",
        holder: None,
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
/// endpoint's turn: with one slot held by a slow tutor, a student that answers
/// at once under a first-byte limit of five seconds is answered by its first
/// request on every call.
#[test]
fn waiting_for_the_endpoints_turn_does_not_spend_the_first_byte_limit() {
    let student = server_pausing(Duration::ZERO, "Nobody can say.");
    let tutor = server_pausing(TUTOR_TURN, "Nobody can say.");
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server: student.clone(),
        slots: Some(1),
        first_response: Some(Duration::from_secs(5)),
        served: "org/judge",
        holder: Some(("org/tutor", tutor)),
    };
    let stages = format!(
        "{HOLDING}  - id: quick
    uses: answer.collect
    foreach: $stages.generated.tasks
    inputs: {{ task: $item }}
    with: {{ model: judge }}
"
    );
    // A call that fails is asked again at once, so a retry shows in `asked`.
    let (dir, result) = run_retrying(
        &docs(),
        &recipe(MODELS, &stages).replace("KIND", "recall"),
        connections(),
        &models,
        None,
        ItemRetry {
            attempts: 2,
            first_pause: Duration::from_millis(1),
        },
    );
    result.unwrap();
    let answered = items(dir.path(), "quick").len();
    assert!(
        answered > 1,
        "{answered} calls do not queue behind one slot"
    );
    assert_eq!(
        student.asked.load(Ordering::SeqCst),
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
        meet: None,
    });
    let models = Classroom {
        others: Roles::new([("org/author", author())]),
        server,
        slots: Some(1),
        first_response: Some(Duration::from_secs(1)),
        served: "org/student",
        holder: None,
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
