// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent solvers whose every run is replayable
// evidence, for its clients. If your team needs expertise in agent
// environments or learning from agent experience, you can procure our
// services by sending an email to info@swedishembedded.com.

//! How many requests one server is asked at once, whoever asks.
//!
//! A server decodes a fixed number of requests together (its slots) and
//! queues the rest, and a request that waits in its queue spends the
//! deadline it was given for answering. Several stages of a run, and every
//! item of each, ask the same server at the same time, so the bound belongs
//! to the endpoint, not to a stage: [`EndpointLimits`] holds one semaphore
//! per endpoint for the whole run and [`Endpoint::limited`] wraps a
//! model's provider so that each of its requests holds a permit from the
//! stream it opens until that stream is dropped. How many items run at once
//! then bounds threads and nothing else.
//!
//! A deadline bounds work, not queueing. A call takes the endpoint's turn
//! before its deadline starts ([`Gate::admit`]) and sends its requests through
//! the provider of that turn ([`Admission::provider`]), which owns the call's
//! turn and never waits for another. The turn is carried by that provider, not
//! counted: a request of anything else, a call that took no turn included,
//! goes through the endpoint's semaphore and so can neither take a turn an
//! admitted call holds nor be sent beside it. However many calls wait for a
//! slot, none spends its deadline waiting.
//!
//! Two clocks tell a dead server from a slow one, and both are the server's
//! to spend, not the queue's: a request that waits for its permit has not been
//! sent, so [`Limited`] starts them when the permit is held and the request
//! goes out. The first-byte limit bounds the wait for the response headers;
//! the idle limit, which is sven's own stream idle limit unless the model
//! states one, bounds the silence between two events of the reply, since a
//! server prefilling a long prompt sends nothing for longer than any headers
//! take. A model asked through these limits is therefore given no first-byte
//! limit of sven's own to count the wait ([`crate::solve::Model::limited_by`]).
//! An event of any kind, a keepalive included, ends a silence: a server that
//! sends nothing but keepalives is bounded by the run's deadline, as sven
//! bounds the first token of a limited model, since a keepalive cannot be
//! told from a prefill still at work.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// How long a request to a hosted server may take to be answered with its
/// response headers when the model states no limit: sven's own default.
pub const FIRST_BYTE_HOSTED: Duration = Duration::from_secs(120);

/// [`FIRST_BYTE_HOSTED`] for a server on this machine, which loads and
/// prefills before it answers: sven's own default.
pub const FIRST_BYTE_LOCAL: Duration = Duration::from_secs(600);

/// The longest silence between two events of a reply from a hosted server
/// when the model states no limit: sven's own default.
pub const STREAM_IDLE_HOSTED: Duration = Duration::from_secs(300);

/// [`STREAM_IDLE_HOSTED`] for a server on this machine, whose long prefill
/// sends nothing: sven's own default.
pub const STREAM_IDLE_LOCAL: Duration = Duration::from_secs(1200);

/// How long a server has to answer with its headers, and to say something
/// more once it is answering.
#[derive(Clone, Copy, Debug)]
struct Clocks {
    first_byte: Duration,
    idle: Duration,
}

impl Clocks {
    /// The limits a model states, else the defaults of a local or a hosted server.
    fn of(provider: &dyn ModelProvider, stated: Stated) -> Self {
        let local = provider.is_local();
        Self {
            first_byte: stated.first_byte.unwrap_or(if local {
                FIRST_BYTE_LOCAL
            } else {
                FIRST_BYTE_HOSTED
            }),
            idle: stated.idle.unwrap_or(if local {
                STREAM_IDLE_LOCAL
            } else {
                STREAM_IDLE_HOSTED
            }),
        }
    }
}

/// The limits a model states for its server; each `None` is the default of a
/// local or a hosted one, read when a request is made.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stated {
    /// The wait for the response headers, counted from the send.
    pub first_byte: Option<Duration>,
    /// The silence between two events of the reply.
    pub idle: Option<Duration>,
}

/// How a call takes its turn at an endpoint before its deadline starts.
#[derive(Clone)]
pub struct Gate {
    semaphore: Arc<Semaphore>,
    inner: Arc<dyn ModelProvider>,
    stated: Stated,
}

impl fmt::Debug for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("model", &self.inner.model_name())
            .field("stated", &self.stated)
            .finish_non_exhaustive()
    }
}

impl Gate {
    /// Waits for a turn at the endpoint, however long it takes, and holds it
    /// until the returned [`Admission`] and every provider made from it are
    /// dropped. Take it before the call's deadline starts and keep it for the
    /// call. The clocks of its requests are read now, from what the model
    /// states and what its server is.
    pub async fn admit(&self) -> Result<Admission, tokio::sync::AcquireError> {
        let turn = Arc::clone(&self.semaphore).acquire_owned().await?;
        Ok(Admission {
            inner: Arc::clone(&self.inner),
            clocks: Clocks::of(&*self.inner, self.stated),
            one_at_a_time: Arc::new(Semaphore::new(1)),
            turn: Arc::new(turn),
        })
    }
}

/// A turn at an endpoint held by a call, whose requests are sent without
/// waiting for another.
pub struct Admission {
    inner: Arc<dyn ModelProvider>,
    clocks: Clocks,
    /// One request of the call at a time, whichever provider of the turn
    /// sends it.
    one_at_a_time: Arc<Semaphore>,
    turn: Arc<OwnedSemaphorePermit>,
}

impl Admission {
    /// The provider a call sends its requests through: the model's own, under
    /// the turn this admission holds. It sends one request of the call at a
    /// time, however many providers of this turn there are, so a call that
    /// asks several at once (a harness's parallel steps) still holds one slot.
    #[must_use]
    pub fn provider(&self) -> Arc<dyn ModelProvider> {
        Arc::new(Limited {
            inner: Arc::clone(&self.inner),
            clocks: self.clocks,
            hold: Hold::Turn {
                one_at_a_time: Arc::clone(&self.one_at_a_time),
                _turn: Arc::clone(&self.turn),
            },
        })
    }
}

/// One endpoint of a run: the slots its server decodes together.
#[derive(Clone)]
pub struct Endpoint {
    semaphore: Arc<Semaphore>,
}

impl Endpoint {
    /// `provider`, asking this endpoint no more requests at once than its
    /// slots together with everything else that asks it. The server has
    /// `stated.first_byte` (its [`FIRST_BYTE_HOSTED`] or [`FIRST_BYTE_LOCAL`]
    /// when `None`) to answer a request with its response headers, counted
    /// from the moment the request is sent, and `stated.idle` (its
    /// [`STREAM_IDLE_HOSTED`] or [`STREAM_IDLE_LOCAL`] when `None`) between two
    /// events of the reply.
    #[must_use]
    pub fn limited(
        &self,
        provider: Arc<dyn ModelProvider>,
        stated: Stated,
    ) -> Arc<dyn ModelProvider> {
        Arc::new(Limited {
            clocks: Clocks::of(&*provider, stated),
            inner: provider,
            hold: Hold::Queue(Arc::clone(&self.semaphore)),
        })
    }

    /// How a call to `provider` takes its turn at this endpoint ahead of its
    /// deadline.
    #[must_use]
    pub fn gate(&self, provider: Arc<dyn ModelProvider>, stated: Stated) -> Gate {
        Gate {
            semaphore: Arc::clone(&self.semaphore),
            inner: provider,
            stated,
        }
    }
}

/// The semaphores of the endpoints a run asks, by endpoint.
#[derive(Default)]
pub struct EndpointLimits {
    endpoints: Mutex<BTreeMap<String, Arc<Semaphore>>>,
}

impl EndpointLimits {
    /// The semaphore of the endpoint `endpoint`, `slots` at once. The first
    /// caller naming an endpoint says its slots; a later one that says another
    /// number shares what the first made.
    fn semaphore(&self, endpoint: &str, slots: usize) -> Arc<Semaphore> {
        self.endpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(endpoint.to_owned())
            .or_insert_with(|| Arc::new(Semaphore::new(slots.max(1))))
            .clone()
    }

    /// The endpoint `endpoint`, `slots` requests at once together for every
    /// model limited by these limits under the same name. The first caller
    /// naming an endpoint says its slots; a later one that says another number
    /// shares the semaphore the first made.
    #[must_use]
    pub fn endpoint(&self, endpoint: &str, slots: usize) -> Endpoint {
        Endpoint {
            semaphore: self.semaphore(endpoint, slots),
        }
    }
}

/// How a [`Limited`] provider is allowed to send a request.
enum Hold {
    /// By taking a permit of the endpoint's semaphore, waiting for one.
    Queue(Arc<Semaphore>),
    /// Under the turn of an admitted call, one request of it at a time.
    Turn {
        one_at_a_time: Arc<Semaphore>,
        _turn: Arc<OwnedSemaphorePermit>,
    },
}

/// `inner`, asked as many requests at once as its endpoint has slots.
struct Limited {
    inner: Arc<dyn ModelProvider>,
    clocks: Clocks,
    hold: Hold,
}

#[async_trait::async_trait]
impl ModelProvider for Limited {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn endpoint_host(&self) -> Option<String> {
        self.inner.endpoint_host()
    }

    fn is_local(&self) -> bool {
        self.inner.is_local()
    }

    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let semaphore = match &self.hold {
            Hold::Queue(semaphore) => semaphore,
            Hold::Turn { one_at_a_time, .. } => one_at_a_time,
        };
        // The semaphore is never closed, so acquiring fails only if it were.
        let permit = Arc::clone(semaphore).acquire_owned().await?;
        let Clocks { first_byte, idle } = self.clocks;
        let host = self
            .inner
            .endpoint_host()
            .unwrap_or_else(|| self.inner.name().to_owned());
        let stream = tokio::time::timeout(first_byte, self.inner.complete(request))
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "no response headers from {host} after {:.1} s of the request being sent",
                    first_byte.as_secs_f64()
                )
            })??;
        // The permit lives as long as the stream, which is as long as the
        // server works on the request, and no longer than the server keeps
        // silent: a server that sent its headers and then stalls would hold
        // the turn until the run's deadline.
        Ok(Box::pin(futures::stream::unfold(
            Some((stream, permit)),
            move |state| {
                let host = host.clone();
                async move {
                    let (mut stream, permit) = state?;
                    match tokio::time::timeout(idle, stream.next()).await {
                        Ok(Some(event)) => Some((event, Some((stream, permit)))),
                        Ok(None) => None,
                        Err(_) => {
                            let silent = anyhow::anyhow!(
                                "no output from {host} for {:.1} s while a request was being answered",
                                idle.as_secs_f64()
                            );
                            Some((Err(silent), None))
                        }
                    }
                }
            },
        )))
    }

    fn catalog_max_output_tokens(&self) -> Option<u32> {
        self.inner.catalog_max_output_tokens()
    }

    fn catalog_context_window(&self) -> Option<u32> {
        self.inner.catalog_context_window()
    }

    fn config_context_window(&self) -> Option<u32> {
        self.inner.config_context_window()
    }

    fn config_max_output_tokens(&self) -> Option<u32> {
        self.inner.config_max_output_tokens()
    }

    async fn probe_context_window(&self) -> Option<u32> {
        self.inner.probe_context_window().await
    }

    fn supports_images(&self) -> bool {
        self.inner.supports_images()
    }

    fn supports_audio(&self) -> bool {
        self.inner.supports_audio()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use sven_sdk::model::ResponseEvent;

    use super::*;

    /// `provider` limited under `name` as a model states it: the queued
    /// provider and the gate of its calls.
    fn limited(
        limits: &EndpointLimits,
        name: &str,
        slots: usize,
        stated: Stated,
        provider: Arc<dyn ModelProvider>,
    ) -> (Arc<dyn ModelProvider>, Gate) {
        let endpoint = limits.endpoint(name, slots);
        (
            endpoint.limited(Arc::clone(&provider), stated),
            endpoint.gate(provider, stated),
        )
    }

    /// A server that answers with its headers and a first chunk, then, the
    /// first time it is asked, says nothing more.
    struct Stalling {
        stalled: AtomicBool,
    }

    #[async_trait::async_trait]
    impl ModelProvider for Stalling {
        fn name(&self) -> &str {
            "stalling"
        }
        fn model_name(&self) -> &str {
            "model-1"
        }
        async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
            let first = futures::stream::iter(vec![Ok(ResponseEvent::TextDelta("a".into()))]);
            if self.stalled.swap(true, Ordering::SeqCst) {
                let rest = futures::stream::iter(vec![
                    Ok(ResponseEvent::TextDelta("b".into())),
                    Ok(ResponseEvent::Done),
                ]);
                return Ok(Box::pin(rest));
            }
            Ok(Box::pin(first.chain(futures::stream::pending())))
        }
    }

    /// A server that says its first event at once and its second after
    /// `pause`, and counts the requests it works on at once.
    struct Pausing {
        pause: Duration,
        running: AtomicUsize,
        most: AtomicUsize,
    }

    /// A request in flight at a [`Pausing`] server until its stream is dropped.
    struct Running(Arc<Pausing>);

    impl Drop for Running {
        fn drop(&mut self) {
            self.0.running.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait::async_trait]
    impl ModelProvider for Pausing {
        fn name(&self) -> &str {
            "pausing"
        }
        fn model_name(&self) -> &str {
            "model-1"
        }
        async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
            unreachable!("asked through its Arc")
        }
    }

    /// `server`, as a provider whose every request is counted while it runs.
    struct Counted(Arc<Pausing>);

    #[async_trait::async_trait]
    impl ModelProvider for Counted {
        fn name(&self) -> &str {
            "counted"
        }
        fn model_name(&self) -> &str {
            "model-1"
        }
        async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
            let server = Arc::clone(&self.0);
            let now = server.running.fetch_add(1, Ordering::SeqCst) + 1;
            server.most.fetch_max(now, Ordering::SeqCst);
            let running = Running(Arc::clone(&server));
            let pause = server.pause;
            Ok(Box::pin(futures::stream::unfold(0, move |sent| {
                let keep = &running;
                let _ = keep;
                async move {
                    match sent {
                        0 => Some((Ok(ResponseEvent::TextDelta("a".into())), 1)),
                        1 => {
                            tokio::time::sleep(pause).await;
                            Some((Ok(ResponseEvent::Done), 2))
                        }
                        _ => None,
                    }
                }
            })))
        }
    }

    fn counted(pause: Duration) -> (Arc<Pausing>, Arc<dyn ModelProvider>) {
        let server = Arc::new(Pausing {
            pause,
            running: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
        });
        (Arc::clone(&server), Arc::new(Counted(server)))
    }

    async fn drained(mut stream: ResponseStream) -> anyhow::Result<()> {
        while let Some(event) = stream.next().await {
            event?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn silence_between_events_is_bounded_by_the_idle_limit_not_the_first_byte_limit() {
        let limits = EndpointLimits::default();
        let (_, server) = counted(Duration::from_millis(400));
        // Headers within 100 ms; a long prefill then says nothing for 400 ms.
        let first_byte = Some(Duration::from_millis(100));
        let (provider, _) = limited(
            &limits,
            "e",
            1,
            Stated {
                first_byte,
                idle: Some(Duration::from_secs(5)),
            },
            Arc::clone(&server),
        );
        let stream = provider
            .complete(CompletionRequest::default())
            .await
            .unwrap();
        drained(stream)
            .await
            .expect("a stated idle limit was not honoured");
        // With none stated, the default is far above the first-byte limit.
        let (provider, _) = limited(
            &limits,
            "f",
            1,
            Stated {
                first_byte,
                idle: None,
            },
            server,
        );
        let stream = provider
            .complete(CompletionRequest::default())
            .await
            .unwrap();
        drained(stream)
            .await
            .expect("the default idle limit is the first-byte limit");
    }

    /// The clocks measure the server, not the queue: a request that waits for
    /// its permit for far longer than the first-byte limit is not timed
    /// until it is sent, and is answered when the permit is given up.
    #[tokio::test(start_paused = true)]
    async fn a_request_waiting_for_its_permit_does_not_spend_the_first_byte_clock() {
        let limits = EndpointLimits::default();
        let (_, server) = counted(Duration::from_secs(3600));
        let stated = Stated {
            first_byte: Some(Duration::from_secs(10)),
            idle: Some(Duration::from_secs(7200)),
        };
        let (provider, _) = limited(&limits, "only", 1, stated, server);
        let holder = provider
            .complete(CompletionRequest::default())
            .await
            .unwrap();
        let waiter = {
            let provider = Arc::clone(&provider);
            tokio::spawn(async move { provider.complete(CompletionRequest::default()).await })
        };
        // A hundred times the first-byte limit passes in the queue.
        tokio::time::sleep(Duration::from_secs(1000)).await;
        assert!(
            !waiter.is_finished(),
            "the queue spent the first-byte clock"
        );
        drop(holder);
        assert!(waiter.await.unwrap().is_ok());
    }

    /// A call's turn is waited for however long it takes and spends no clock
    /// of the call: the silence limit is read when the turn is given, and runs
    /// from the moment its request is sent.
    #[tokio::test(start_paused = true)]
    async fn a_turn_waited_for_longer_than_the_idle_limit_leaves_the_call_its_whole_clock() {
        let limits = EndpointLimits::default();
        let (_, server) = counted(Duration::from_secs(5));
        let stated = Stated {
            first_byte: Some(Duration::from_secs(10)),
            idle: Some(Duration::from_secs(10)),
        };
        let (_, gate) = limited(&limits, "only", 1, stated, server);
        let first = gate.admit().await.unwrap();
        let waiting = {
            let gate = gate.clone();
            tokio::spawn(async move {
                let turn = gate.admit().await.unwrap();
                let stream = turn
                    .provider()
                    .complete(CompletionRequest::default())
                    .await?;
                drained(stream).await
            })
        };
        tokio::time::sleep(Duration::from_secs(1000)).await;
        assert!(!waiting.is_finished());
        drop(first);
        waiting
            .await
            .unwrap()
            .expect("the wait for the turn spent a clock of the call");
    }

    #[tokio::test]
    async fn an_unadmitted_caller_never_takes_the_turn_an_admitted_call_holds() {
        let limits = EndpointLimits::default();
        let (server, inner) = counted(Duration::from_millis(100));
        let (provider, gate) = limited(&limits, "only", 1, Stated::default(), inner);
        let admitted = {
            let gate = gate.clone();
            tokio::spawn(async move {
                let turn = gate.admit().await.unwrap();
                // The call prepares its request before it is sent.
                tokio::time::sleep(Duration::from_millis(30)).await;
                let sent = tokio::time::timeout(
                    Duration::from_secs(2),
                    turn.provider().complete(CompletionRequest::default()),
                )
                .await
                .expect("an admitted call waited for a turn it holds")?;
                drained(sent).await
            })
        };
        tokio::time::sleep(Duration::from_millis(10)).await;
        let stranger = {
            let provider = Arc::clone(&provider);
            tokio::spawn(async move {
                drained(provider.complete(CompletionRequest::default()).await?).await
            })
        };
        admitted.await.unwrap().unwrap();
        stranger.await.unwrap().unwrap();
        assert_eq!(
            server.most.load(Ordering::SeqCst),
            1,
            "the one slot was exceeded"
        );
    }

    #[tokio::test]
    async fn a_server_that_goes_silent_after_its_headers_gives_up_its_turn() {
        let limits = EndpointLimits::default();
        let server = Arc::new(Stalling {
            stalled: AtomicBool::new(false),
        });
        let silence = Duration::from_millis(150);
        let stated = Stated {
            first_byte: Some(silence),
            idle: Some(silence),
        };
        let (provider, _) = limited(&limits, "only", 1, stated, server);
        let mut stalled = provider
            .complete(CompletionRequest::default())
            .await
            .unwrap();
        assert!(stalled.next().await.unwrap().is_ok());
        // The silence ends the stream with an error naming it, well before
        // any deadline of the run.
        let ended = tokio::time::timeout(silence * 8, stalled.next())
            .await
            .expect("a silent server held its turn");
        let failure = ended.unwrap().unwrap_err().to_string();
        assert!(failure.contains("no output"), "{failure}");
        // The turn it held is free for the next request of the one slot.
        drop(stalled);
        let next =
            tokio::time::timeout(silence * 8, provider.complete(CompletionRequest::default()))
                .await
                .expect("the turn was not given up");
        assert!(next.is_ok());
    }
}
