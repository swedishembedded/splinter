// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runs that share a model server without
// starving one another, for its clients. If your team needs expertise in
// scheduling many agent calls over a few inference servers, you can procure
// our services by sending an email to info@swedishembedded.com.

//! A call takes its turn at the model's endpoint before anything of its own
//! starts, and what it is then asked through is the model as its owner left
//! it: a wrapper given to the model, and a limit it was given after it was
//! limited, are the model's own.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use splinter_agent::limit::EndpointLimits;
use splinter_agent::solve::{Model, SolveOptions};
use splinter_agent::work::{solve_in_workspace, WorkOptions, WorkProtocol};
use splinter_core::experience::Task;
use splinter_sandbox::ResolvedEnvironment;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};
use tokio::sync::Notify;

use crate::workspace_session::workspace;

/// A server that says "yes" after `pause`, telling `started` when a request
/// reaches it.
struct Paused {
    pause: Duration,
    started: Arc<Notify>,
    asked: AtomicUsize,
}

impl Paused {
    fn new(pause: Duration) -> Arc<Self> {
        Arc::new(Self {
            pause,
            started: Arc::new(Notify::new()),
            asked: AtomicUsize::new(0),
        })
    }
}

#[async_trait::async_trait]
impl ModelProvider for Paused {
    fn name(&self) -> &str {
        "paused"
    }
    fn model_name(&self) -> &str {
        "worker-1"
    }
    async fn complete(&self, _req: CompletionRequest) -> anyhow::Result<ResponseStream> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        self.started.notify_one();
        tokio::time::sleep(self.pause).await;
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta("yes".into())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// A server that sends one event and then nothing.
struct Stalling;

#[async_trait::async_trait]
impl ModelProvider for Stalling {
    fn name(&self) -> &str {
        "stalling"
    }
    fn model_name(&self) -> &str {
        "worker-1"
    }
    async fn complete(&self, _req: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let first = futures::stream::iter(vec![Ok(ResponseEvent::TextDelta("a".into()))]);
        Ok(Box::pin(first.chain(futures::stream::pending())))
    }
}

/// A provider that counts the requests asked through it.
struct Counting {
    inner: Arc<dyn ModelProvider>,
    asked: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl ModelProvider for Counting {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }
    fn is_local(&self) -> bool {
        self.inner.is_local()
    }
    async fn complete(&self, req: CompletionRequest) -> anyhow::Result<ResponseStream> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        self.inner.complete(req).await
    }
}

/// A server whose requests stay open until their streams are dropped, and
/// that counts how many are open at once.
struct Holding {
    open: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

/// An open request of a [`Holding`] server.
struct Open(Arc<AtomicUsize>);

impl Drop for Open {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait::async_trait]
impl ModelProvider for Holding {
    fn name(&self) -> &str {
        "holding"
    }
    fn model_name(&self) -> &str {
        "worker-1"
    }
    async fn complete(&self, _req: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let now = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        let open = Open(Arc::clone(&self.open));
        Ok(Box::pin(
            futures::stream::iter(vec![Ok(ResponseEvent::TextDelta("a".into()))])
                .chain(futures::stream::pending())
                .map(move |event| {
                    let _open = &open;
                    event
                }),
        ))
    }
}

fn answered() -> WorkProtocol {
    WorkProtocol {
        answer_file: Some("answers/reply.txt".into()),
        ..WorkProtocol::default()
    }
}

/// A worker's deadline bounds its work, not its wait for the endpoint's turn:
/// a slow model with a long deadline holds the one slot of a server another
/// model, answering at once under a short deadline, shares; the waiter's
/// whole deadline is its slack, however loaded the machine.
#[tokio::test]
async fn a_worker_waiting_for_its_endpoints_turn_does_not_spend_its_deadline() {
    let (_root, archive, environment) = workspace();
    let record = ResolvedEnvironment::Workspace(environment.clone())
        .record()
        .unwrap();
    let task = Task::new("workspace-change", vec![], record, "Fix app.txt.", vec![]).unwrap();
    let limits = EndpointLimits::default();
    let slow = Paused::new(Duration::from_millis(1500));
    let holder = Model::new(slow.clone(), "scripted/slow")
        .with_slots(1)
        .limited_by(&limits, "server");
    let quick = Model::new(Paused::new(Duration::ZERO), "scripted/quick")
        .with_slots(1)
        .limited_by(&limits, "server");
    let protocol = answered();
    let episode = |model: &Model, deadline: Duration| {
        solve_in_workspace(
            &task,
            &environment,
            &archive,
            &[],
            model.provider(),
            WorkOptions::new(model.solving(SolveOptions::new(deadline))),
            &protocol,
        )
    };

    let holding = episode(&holder, Duration::from_secs(60));
    let waiting = async {
        slow.started.notified().await;
        episode(&quick, Duration::from_millis(400)).await
    };
    let (held, waited) = tokio::join!(holding, waiting);

    held.unwrap();
    assert_eq!(
        waited.unwrap().solution.conclusion,
        sven_sdk::RunConclusion::Success,
        "the episode spent its deadline waiting for the server"
    );
}

/// The turn is taken when the worker is about to be built, after the tree is
/// laid out and the shell set up: a call that waits for a turn has already
/// done the work that does not need the server.
#[tokio::test]
async fn a_worker_lays_out_its_tree_before_it_waits_for_its_turn() {
    let (_root, archive, environment) = workspace();
    let record = ResolvedEnvironment::Workspace(environment.clone())
        .record()
        .unwrap();
    let task = Task::new("workspace-change", vec![], record, "Fix app.txt.", vec![]).unwrap();
    let limits = EndpointLimits::default();
    let model = Model::new(Paused::new(Duration::ZERO), "scripted/worker")
        .with_slots(1)
        .limited_by(&limits, "server");
    let mut options = WorkOptions::new(model.solving(SolveOptions::new(Duration::from_secs(60))));
    let laid = Arc::new(AtomicBool::new(false));
    {
        let laid = Arc::clone(&laid);
        options.tree_observer = Some(Arc::new(move |_tree, _baseline| {
            laid.store(true, Ordering::SeqCst);
            Arc::new(|_| {})
        }));
    }
    let turn = options.solve.gate.clone().unwrap().admit().await.unwrap();
    let protocol = answered();
    let episode = solve_in_workspace(
        &task,
        &environment,
        &archive,
        &[],
        model.provider(),
        options,
        &protocol,
    );
    tokio::pin!(episode);
    let waiting = async {
        let until = tokio::time::Instant::now() + Duration::from_secs(5);
        while !laid.load(Ordering::SeqCst) {
            assert!(
                tokio::time::Instant::now() < until,
                "the tree was not laid out while the call waited for its turn"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::select! {
        _ = &mut episode => panic!("the call ran while another held the turn"),
        () = waiting => {}
    }
    drop(turn);
    episode.await.unwrap();
}

/// A wrapper given to a limited model is what an admitted call asks.
#[tokio::test]
async fn a_wrapper_given_to_a_limited_model_is_asked_by_an_admitted_call() {
    let limits = EndpointLimits::default();
    let asked = Arc::new(AtomicUsize::new(0));
    let model = Model::new(Paused::new(Duration::ZERO), "scripted/worker")
        .with_slots(1)
        .limited_by(&limits, "server");
    let model = model.map_provider(|inner| {
        Arc::new(Counting {
            inner,
            asked: Arc::clone(&asked),
        })
    });
    let options = model.transport(SolveOptions::new(Duration::from_secs(60)));
    let turn = options.gate.unwrap().admit().await.unwrap();
    let mut stream = turn
        .provider()
        .complete(CompletionRequest::default())
        .await
        .unwrap();
    while stream.next().await.is_some() {}
    assert_eq!(asked.load(Ordering::SeqCst), 1, "the wrapper was bypassed");
}

/// A silence limit given to a model after it was limited is the one its
/// admitted calls are held to.
#[tokio::test]
async fn a_stream_idle_limit_given_after_the_model_was_limited_reaches_its_admitted_calls() {
    let limits = EndpointLimits::default();
    let model = Model::new(Arc::new(Stalling), "scripted/worker")
        .with_slots(1)
        .limited_by(&limits, "server")
        .with_stream_idle(Duration::from_millis(200));
    let options = model.transport(SolveOptions::new(Duration::from_secs(60)));
    let turn = options.gate.unwrap().admit().await.unwrap();
    let mut stream = turn
        .provider()
        .complete(CompletionRequest::default())
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    let ended = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("the stream idle limit never reached the admitted call");
    assert!(ended
        .unwrap()
        .unwrap_err()
        .to_string()
        .contains("no output"));
}

/// One admitted call holds one slot, however many providers it makes of its
/// turn and however many requests it asks together.
#[tokio::test]
async fn providers_made_of_one_turn_send_one_request_at_a_time_together() {
    let limits = EndpointLimits::default();
    let (open, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let server = Arc::new(Holding {
        open: Arc::clone(&open),
        peak: Arc::clone(&peak),
    });
    let model = Model::new(server, "scripted/worker")
        .with_slots(1)
        .limited_by(&limits, "server");
    let options = model.transport(SolveOptions::new(Duration::from_secs(60)));
    let turn = options.gate.unwrap().admit().await.unwrap();
    let (a, b) = (turn.provider(), turn.provider());
    let first = a.complete(CompletionRequest::default()).await.unwrap();
    let second = tokio::time::timeout(
        Duration::from_millis(300),
        b.complete(CompletionRequest::default()),
    )
    .await;
    assert!(
        second.is_err(),
        "a second request of the call was sent beside the first"
    );
    assert_eq!(peak.load(Ordering::SeqCst), 1);
    drop(first);
}
