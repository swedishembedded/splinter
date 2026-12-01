// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent solvers whose every run is replayable
// evidence, for its clients. If your team needs expertise in agent
// environments or learning from agent experience, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The most tokens one reply may take, applied where the model is reached.
//!
//! A run's output budget ([`crate::solve::SolveOptions::max_output_tokens`])
//! stops a run once it has spent that much; it does not tell the model how
//! long a single reply may be. A request that names no limit gets its
//! provider's own default, which for a local model is a few hundred tokens and
//! cuts a reply that is a whole batch of tasks off mid-sentence. So a call
//! with a budget wraps its model: every request that names no limit is sent
//! with the budget as its limit.

use std::sync::Arc;

use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};

/// What is kept back from the room a prompt leaves of the context when that
/// room is sent as a limit. The room is an estimate (the prompt is counted by
/// the client, not tokenized), and a server that refuses a request whose
/// prompt and limit together exceed its capacity, as brain's does with
/// `context_length_exceeded`, would refuse one whose estimate was a little
/// low where it would have answered one asked for a little less.
pub(crate) const ROOM_MARGIN_TOKENS: u32 = 64;

/// `inner`, sent every request with a limit no higher than `tokens`.
pub(crate) struct OutputCap {
    inner: Arc<dyn ModelProvider>,
    tokens: u32,
}

impl OutputCap {
    /// `inner`, limited to `tokens` a reply where a request names none or a higher
    /// one, the room its prompt leaves of the context included.
    pub(crate) fn wrap(inner: Arc<dyn ModelProvider>, tokens: u64) -> Arc<dyn ModelProvider> {
        Arc::new(Self {
            inner,
            tokens: u32::try_from(tokens).unwrap_or(u32::MAX),
        })
    }
}

#[async_trait::async_trait]
impl ModelProvider for OutputCap {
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

    async fn complete(&self, mut request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        // A limit that only stands for the room the prompt leaves of the
        // context is no cap: a server sent it answers until its context is
        // full. The tighter of the two is always sent as a real limit, also
        // when the room is the tighter.
        let limit = request
            .max_output_tokens_override
            .map_or(self.tokens, |limit| {
                let limit = if request.output_limit_is_room {
                    limit.saturating_sub(ROOM_MARGIN_TOKENS).max(1)
                } else {
                    limit
                };
                limit.min(self.tokens)
            });
        request.max_output_tokens_override = Some(limit);
        request.output_limit_is_room = false;
        self.inner.complete(request).await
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
    use std::sync::Mutex;

    use super::*;

    /// A provider that remembers the request it was sent.
    #[derive(Default)]
    struct Recording {
        sent: Mutex<Option<CompletionRequest>>,
    }

    #[async_trait::async_trait]
    impl ModelProvider for Recording {
        fn name(&self) -> &str {
            "recording"
        }
        fn model_name(&self) -> &str {
            "model-1"
        }
        async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
            *self.sent.lock().unwrap() = Some(request);
            Ok(Box::pin(futures::stream::empty()))
        }
    }

    /// What a request that names `limit` (as the room its prompt leaves of
    /// the context, or as a real limit) is sent with under a cap of 500.
    async fn sent_with(limit: Option<u32>, is_room: bool) -> (Option<u32>, bool) {
        let recording = Arc::new(Recording::default());
        let capped = OutputCap::wrap(recording.clone(), 500);
        let request = CompletionRequest {
            max_output_tokens_override: limit,
            output_limit_is_room: is_room,
            ..CompletionRequest::default()
        };
        let _reply = capped.complete(request).await.unwrap();
        let sent = recording.sent.lock().unwrap().take().unwrap();
        (sent.max_output_tokens_override, sent.output_limit_is_room)
    }

    #[tokio::test]
    async fn a_reply_is_always_sent_with_the_tighter_of_its_limit_and_the_cap_as_a_real_limit() {
        // The room is below the cap: it is still a limit the server is sent,
        // not left for it to fill its context.
        // The room is the client's estimate of what the prompt leaves, and a
        // server that refuses a prompt and reply over its capacity (brain's
        // does) is sent that much less by the margin.
        assert_eq!(sent_with(Some(100), true).await, (Some(36), false));
        assert_eq!(sent_with(Some(64), true).await, (Some(1), false));
        assert_eq!(sent_with(Some(100), false).await, (Some(100), false));
        assert_eq!(sent_with(Some(9000), true).await, (Some(500), false));
        assert_eq!(sent_with(None, false).await, (Some(500), false));
    }
}
