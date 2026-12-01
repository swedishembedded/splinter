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
//! The first-byte limit that tells a dead server from a slow one is the
//! server's to spend, not the queue's: a request that waits for its permit
//! has not been sent, so [`Limited`] starts that clock when the permit is
//! held and the request goes out. A model asked through these limits is
//! therefore given no first-byte limit of sven's own to count the wait
//! ([`crate::solve::Model::limited_by`]).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};
use tokio::sync::Semaphore;

/// How long a request to a hosted server may take to be answered with its
/// response headers when the model states no limit: sven's own default.
pub const FIRST_BYTE_HOSTED: Duration = Duration::from_secs(120);

/// [`FIRST_BYTE_HOSTED`] for a server on this machine, which loads and
/// prefills before it answers: sven's own default.
pub const FIRST_BYTE_LOCAL: Duration = Duration::from_secs(600);

/// The semaphores of the endpoints a run asks, by endpoint.
#[derive(Default)]
pub struct EndpointLimits {
    semaphores: Mutex<BTreeMap<String, Arc<Semaphore>>>,
}

impl EndpointLimits {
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
        let semaphore = self
            .semaphores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(endpoint.to_owned())
            .or_insert_with(|| Arc::new(Semaphore::new(slots.max(1))))
            .clone();
        let first_byte = first_byte.unwrap_or(if provider.is_local() {
            FIRST_BYTE_LOCAL
        } else {
            FIRST_BYTE_HOSTED
        });
        Arc::new(Limited {
            inner: provider,
            semaphore,
            first_byte,
        })
    }
}

/// `inner`, asked as many requests at once as `semaphore` has permits.
struct Limited {
    inner: Arc<dyn ModelProvider>,
    semaphore: Arc<Semaphore>,
    /// How long the server has to answer a sent request with its headers.
    first_byte: Duration,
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
        // The semaphore is never closed, so acquiring fails only if it were.
        let permit = Arc::clone(&self.semaphore).acquire_owned().await?;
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
        // The permit lives as long as the stream, which is as long as the
        // server works on the request.
        Ok(Box::pin(stream.map(move |event| {
            let _held = &permit;
            event
        })))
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
