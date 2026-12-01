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
//! per endpoint for the whole run and [`EndpointLimits::limit`] wraps a
//! model's provider so that each of its requests holds a permit from the
//! stream it opens until that stream is dropped. How many items run at once
//! then bounds threads and nothing else.
//!
//! A deadline bounds work, not queueing. A call that holds the endpoint's turn
//! from before its deadline starts ([`Gate::admit`]) is sent its requests
//! without queueing, so however many calls wait for a slot, none spends its
//! deadline waiting: [`Limited`] sends a request of a call admitted this way
//! under the turn the call holds. A request of a call that was not admitted
//! takes a turn of its own.
//!
//! The first-byte limit that tells a dead server from a slow one is the
//! server's to spend, not the queue's: a request that waits for its permit
//! has not been sent, so [`Limited`] starts that clock when the permit is
//! held and the request goes out. A model asked through these limits is
//! therefore given no first-byte limit of sven's own to count the wait
//! ([`crate::solve::Model::limited_by`]). The same limit bounds the silence
//! between two events of a reply, since sven's own clocks for it run from the
//! request and so count the wait for the turn.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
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

#[derive(Debug)]
/// The turns of one endpoint: its semaphore, and the turns held by calls
/// that were admitted before they started.
struct Turns {
    semaphore: Arc<Semaphore>,
    /// Calls that hold a turn ([`Admission`]) and have not finished.
    admitted: AtomicUsize,
    /// Requests sent under a turn an admitted call holds.
    under_admission: AtomicUsize,
}

/// How a call takes its turn at an endpoint before its deadline starts.
#[derive(Clone, Debug)]
pub struct Gate {
    turns: Arc<Turns>,
}

impl Gate {
    /// Waits for a turn at the endpoint, however long it takes, and holds it
    /// until the returned [`Admission`] is dropped. Take it before the
    /// call's deadline starts and keep it for the call.
    pub async fn admit(&self) -> Result<Admission, tokio::sync::AcquireError> {
        let permit = Arc::clone(&self.turns.semaphore).acquire_owned().await?;
        self.turns.admitted.fetch_add(1, Ordering::SeqCst);
        Ok(Admission {
            turns: Arc::clone(&self.turns),
            _permit: permit,
        })
    }
}

/// A turn at an endpoint held by a call, whose requests are sent without
/// waiting for another.
pub struct Admission {
    turns: Arc<Turns>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.turns.admitted.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The semaphores of the endpoints a run asks, by endpoint.
#[derive(Default)]
pub struct EndpointLimits {
    endpoints: Mutex<BTreeMap<String, Arc<Turns>>>,
}

impl EndpointLimits {
    /// The turns of the endpoint `endpoint`, `slots` at once. The first
    /// caller naming an endpoint says its slots; a later one that says another
    /// number shares what the first made.
    fn turns(&self, endpoint: &str, slots: usize) -> Arc<Turns> {
        self.endpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(endpoint.to_owned())
            .or_insert_with(|| {
                Arc::new(Turns {
                    semaphore: Arc::new(Semaphore::new(slots.max(1))),
                    admitted: AtomicUsize::new(0),
                    under_admission: AtomicUsize::new(0),
                })
            })
            .clone()
    }

    /// How a call takes its turn at `endpoint` before its deadline starts,
    /// together with every provider limited by these limits under the same
    /// name.
    #[must_use]
    pub fn gate(&self, endpoint: &str, slots: usize) -> Gate {
        Gate {
            turns: self.turns(endpoint, slots),
        }
    }

    /// `provider`, asking the endpoint `endpoint` no more than `slots` requests
    /// at once together with every other provider limited by these limits
    /// under the same name. The first provider named for an endpoint says its
    /// slots; a later one that says another number shares the semaphore the
    /// first made. The server has `first_byte` (its [`FIRST_BYTE_HOSTED`] or
    /// [`FIRST_BYTE_LOCAL`] when `None`) to answer a request with its response
    /// headers, counted from the moment the request is sent.
    #[must_use]
    pub fn limit(
        &self,
        endpoint: &str,
        slots: usize,
        first_byte: Option<Duration>,
        provider: Arc<dyn ModelProvider>,
    ) -> Arc<dyn ModelProvider> {
        let first_byte = first_byte.unwrap_or(if provider.is_local() {
            FIRST_BYTE_LOCAL
        } else {
            FIRST_BYTE_HOSTED
        });
        Arc::new(Limited {
            inner: provider,
            turns: self.turns(endpoint, slots),
            first_byte,
        })
    }
}

/// `inner`, asked as many requests at once as `semaphore` has permits.
struct Limited {
    inner: Arc<dyn ModelProvider>,
    turns: Arc<Turns>,
    /// How long the server has to answer a sent request with its headers, and
    /// the longest it may then be silent between two events of the reply.
    first_byte: Duration,
}

impl Limited {
    /// Whether this request goes out under the turn of an admitted call, and
    /// counts it so when it does.
    fn under_admission(&self) -> bool {
        let turns = &self.turns;
        turns
            .under_admission
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |running| {
                (running < turns.admitted.load(Ordering::SeqCst)).then_some(running + 1)
            })
            .is_ok()
    }
}

/// Ends a request's hold on the turn of an admitted call.
struct Release {
    turns: Option<Arc<Turns>>,
}

impl Drop for Release {
    fn drop(&mut self) {
        if let Some(turns) = &self.turns {
            turns.under_admission.fetch_sub(1, Ordering::SeqCst);
        }
    }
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
        // A request of a call that holds a turn goes out under it; the
        // others take one. Turns are interchangeable, so the count of requests
        // under admission never passes the count of calls admitted.
        let admitted = self.under_admission();
        let permit = match admitted {
            true => None,
            // The semaphore is never closed, so acquiring fails only if it were.
            false => Some(Arc::clone(&self.turns.semaphore).acquire_owned().await?),
        };
        let idle = self.first_byte;
        let turns = Arc::clone(&self.turns);
        let release = Release {
            turns: admitted.then_some(turns),
        };
        let stream = tokio::time::timeout(self.first_byte, self.inner.complete(request))
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "no response headers from {} after {:.1} s of the request being sent",
                    self.inner
                        .endpoint_host()
                        .unwrap_or_else(|| self.inner.name().to_owned()),
                    self.first_byte.as_secs_f64()
                )
            })??;
        // The turn lives as long as the stream, which is as long as the
        // server works on the request, and no longer than the server keeps
        // silent: a server that sent its headers and then stalls would hold
        // the turn until the run's deadline.
        let host = self
            .inner
            .endpoint_host()
            .unwrap_or_else(|| self.inner.name().to_owned());
        Ok(Box::pin(futures::stream::unfold(
            Some((stream, permit, release)),
            move |state| {
                let host = host.clone();
                async move {
                    let (mut stream, permit, release) = state?;
                    match tokio::time::timeout(idle, stream.next()).await {
                        Ok(Some(event)) => Some((event, Some((stream, permit, release)))),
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
    use std::sync::atomic::AtomicBool;

    use sven_sdk::model::ResponseEvent;

    use super::*;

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

    #[tokio::test]
    async fn a_server_that_goes_silent_after_its_headers_gives_up_its_turn() {
        let limits = EndpointLimits::default();
        let server = Arc::new(Stalling {
            stalled: AtomicBool::new(false),
        });
        let silence = Duration::from_millis(150);
        let provider = limits.limit("only", 1, Some(silence), server);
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
