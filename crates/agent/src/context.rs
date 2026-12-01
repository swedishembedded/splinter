// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent solvers whose every run is replayable
// evidence, for its clients. If your team needs expertise in agent
// environments or learning from agent experience, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What a model's context holds, as the gate that refuses a request over it
//! reads it.
//!
//! The client refuses a request that leaves no room for a reply in the
//! context it knows. A caller that sizes its requests asks the same source
//! the gate does ([`context_window`]): what the provider has learned of its
//! server, else what the server says now. A server that says nothing leaves
//! the context unknown, and a caller then sizes to [`FALLBACK_CONTEXT_TOKENS`]
//! and asks again over half the room when a request is refused for its size
//! ([`is_context_refusal`]).

use sven_sdk::model::ModelProvider;

/// The context a caller sizes its requests to when the server does not say
/// what it holds: what a small model served on one card holds.
pub const FALLBACK_CONTEXT_TOKENS: u32 = 8192;

/// The context window of `provider`: what it already knows, else what its
/// server reports now (a probe a busy server may have answered too late
/// when the provider was built). `None` when neither says.
pub async fn context_window(provider: &dyn ModelProvider) -> Option<u32> {
    match provider.catalog_context_window().filter(|n| *n > 0) {
        Some(known) => Some(known),
        None => provider.probe_context_window().await.filter(|n| *n > 0),
    }
}

/// Whether the text of a failure says a request did not fit the model's
/// context: the server's refusal (an exceeded context length, a full
/// `n_ctx`, a request that needs more tokens than the engine holds), or the
/// client's own gate, which says no room is left for a reply.
#[must_use]
pub fn is_context_refusal(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    let names_context = text.contains("context");
    text.contains("leaves no room for a response")
        || text.contains("n_ctx")
        || text.contains("context_length_exceeded")
        || (names_context
            && ["exceed", "too long", "too large", "maximum"]
                .iter()
                .any(|phrase| text.contains(phrase)))
        || (text.contains("needs ") && text.contains(" tokens") && text.contains("capacity is "))
}
