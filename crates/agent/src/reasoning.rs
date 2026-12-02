// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runtimes that run a model under
// bounded, replayable conditions, for its clients. If your team needs
// expertise in agent execution or typed model calls, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A model asked not to reason that reasons anyway.
//!
//! A request that closes the reasoning block (`enable_thinking: false`) is
//! asked so that the reply cap is spent on the answer. A server that ignores
//! the control still streams its reasoning, which eats the cap and leaves a
//! reply cut off or empty, and the call then fails far from its cause. A
//! provider wrapped in [`ClosedReasoning`] fails the call at the first
//! reasoning delta, naming that cause, as a failure no repetition mends.

use std::sync::Arc;

use futures::StreamExt;
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

/// Why a call failed because the server reasoned.
pub const REASONED_ANYWAY: &str = "the server reasoned although the request asked it not to \
(chat_template_kwargs.enable_thinking is false): it ignores that control, and its reasoning spends \
the reply cap before an answer is written; use a server that honours the control, or let the model \
think (--thinking, or `thinking: true` on the connection). A server on a private network, by its \
address, is sent the control at the default; one addressed by a name is taken to be hosted and is \
sent it only when the connection states `thinking: false` or `thinking: true`, or the run is given \
`--thinking`";

/// `inner`, whose every call fails when the server streams reasoning.
pub struct ClosedReasoning {
    inner: Arc<dyn ModelProvider>,
}

impl ClosedReasoning {
    /// `inner`, failing a call that reasons.
    #[must_use]
    pub fn wrap(inner: Arc<dyn ModelProvider>) -> Arc<dyn ModelProvider> {
        Arc::new(Self { inner })
    }
}

#[async_trait::async_trait]
impl ModelProvider for ClosedReasoning {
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
        let stream = self.inner.complete(request).await?;
        // The stream ends with the failure: nothing the server says after
        // reasoning is read.
        Ok(Box::pin(stream.scan(false, |failed, event| {
            if *failed {
                return futures::future::ready(None);
            }
            *failed =
                matches!(&event, Ok(ResponseEvent::ThinkingDelta(text)) if !text.trim().is_empty());
            futures::future::ready(Some(if *failed {
                Err(anyhow::anyhow!(REASONED_ANYWAY))
            } else {
                event
            }))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A server that streams `events` to every request.
    struct Streaming(Vec<ResponseEvent>);

    #[async_trait::async_trait]
    impl ModelProvider for Streaming {
        fn name(&self) -> &str {
            "scripted"
        }
        fn model_name(&self) -> &str {
            "model-1"
        }
        async fn complete(&self, _: CompletionRequest) -> anyhow::Result<ResponseStream> {
            let events: Vec<anyhow::Result<ResponseEvent>> =
                self.0.iter().cloned().map(Ok).collect();
            Ok(Box::pin(futures::stream::iter(events)))
        }
    }

    async fn run(events: Vec<ResponseEvent>) -> Vec<anyhow::Result<ResponseEvent>> {
        let guarded = ClosedReasoning::wrap(Arc::new(Streaming(events)));
        let request = CompletionRequest::default();
        guarded.complete(request).await.unwrap().collect().await
    }

    /// The first reasoning delta ends the call with the reason, and what the
    /// server went on to say is never read: the failure is not one a repeat
    /// would mend.
    #[tokio::test]
    async fn a_server_that_reasons_after_being_asked_not_to_fails_the_call_with_that_reason() {
        let seen = run(vec![
            ResponseEvent::ThinkingDelta("Let me think.".into()),
            ResponseEvent::TextDelta("42".into()),
            ResponseEvent::Done,
        ])
        .await;
        assert_eq!(seen.len(), 1, "{seen:?}");
        let why = format!("{:#}", seen[0].as_ref().unwrap_err());
        assert!(why.contains("ignores that control"), "{why}");
        assert!(!crate::retry::is_transient_text(&why), "{why}");
    }

    /// A server that honours the control is passed through untouched, though it
    /// streams empty reasoning deltas or the blank line a template leaves.
    #[tokio::test]
    async fn a_server_that_answers_without_reasoning_is_not_touched() {
        let seen = run(vec![
            ResponseEvent::ThinkingDelta(String::new()),
            ResponseEvent::ThinkingDelta("\n\n".into()),
            ResponseEvent::TextDelta("42".into()),
            ResponseEvent::Done,
        ])
        .await;
        assert_eq!(seen.len(), 4);
        assert!(seen.iter().all(Result::is_ok));
    }

    /// The failure names what to change: the connection's own `thinking`
    /// setting, either way.
    #[test]
    fn the_failure_lists_the_connection_settings_that_end_it() {
        for remedy in ["thinking: true", "thinking: false"] {
            assert!(REASONED_ANYWAY.contains(remedy), "{REASONED_ANYWAY}");
        }
    }
}
