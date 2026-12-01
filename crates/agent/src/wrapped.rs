// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runtimes that run a model under
// bounded, replayable conditions, for its clients. If your team needs
// expertise in agent execution or typed model calls, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a provider the host wraps (limited to an endpoint's slots, retried,
//! capped, timed, put under a system prompt) is still the server it wraps.
//! sven sizes its stall limits by where a server runs and names the server
//! in a stall's error; a wrapper that did not say so would make a local
//! server a hosted one, with the hosted limits, in every call.

use std::sync::{Arc, Mutex};

use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseStream};

/// A server on this machine, at a stated host.
struct Local;

#[async_trait::async_trait]
impl ModelProvider for Local {
    fn name(&self) -> &str {
        "openai"
    }
    fn model_name(&self) -> &str {
        "model-1"
    }
    fn endpoint_host(&self) -> Option<String> {
        Some("127.0.0.1:8996".into())
    }
    fn is_local(&self) -> bool {
        true
    }
    async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        Ok(Box::pin(futures::stream::empty()))
    }
}

#[test]
fn every_wrapper_is_the_server_it_wraps() {
    let local: Arc<dyn ModelProvider> = Arc::new(Local);
    let wrapped: Vec<(&str, Arc<dyn ModelProvider>)> = vec![
        (
            "endpoint limit",
            crate::limit::EndpointLimits::default()
                .endpoint("a", 2)
                .limited(local.clone(), crate::limit::Stated::default()),
        ),
        ("retry", crate::retry::Retrying::wrap(local.clone())),
        (
            "timing",
            crate::timed::Timed::wrap(local.clone(), Arc::new(Mutex::default())),
        ),
        (
            "output cap",
            crate::budget::OutputCap::wrap(local.clone(), 64),
        ),
        (
            "system prompt",
            crate::system_prompt::UnderSystemPrompt::wrap(local.clone(), "system"),
        ),
        (
            "system addendum",
            crate::system_prompt::with_system_addendum(local, "more"),
        ),
    ];
    for (name, provider) in wrapped {
        assert!(provider.is_local(), "{name} made a local server hosted");
        assert_eq!(
            provider.endpoint_host().as_deref(),
            Some("127.0.0.1:8996"),
            "{name} lost the server's host"
        );
    }
}
