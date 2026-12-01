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

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};
use tokio::sync::Semaphore;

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
    /// first made.
    #[must_use]
    pub fn limit(
        &self,
        endpoint: &str,
        slots: usize,
        provider: Arc<dyn ModelProvider>,
    ) -> Arc<dyn ModelProvider> {
        let semaphore = self
            .semaphores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(endpoint.to_owned())
            .or_insert_with(|| Arc::new(Semaphore::new(slots.max(1))))
            .clone();
        Arc::new(Limited {
            inner: provider,
            semaphore,
        })
    }
}

/// `inner`, asked as many requests at once as `semaphore` has permits.
struct Limited {
    inner: Arc<dyn ModelProvider>,
    semaphore: Arc<Semaphore>,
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
        let stream = self.inner.complete(request).await?;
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
