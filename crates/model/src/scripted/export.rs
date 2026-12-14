// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuned models shipped in the quantized
// file format a deployment runs, for its clients. If your team needs
// expertise in testing export clients against a scripted service, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a scripted `export` job does: a GGUF of the named checkpoint
//! published to the artifact store, and brain's answer naming it.

// Test support: a store that cannot be written is the failure report.
#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};
use splinter_core::digest::Digest;

use crate::scripted::jobs::JobScript;

/// An `export` job: a GGUF of the named checkpoint published to the store.
pub(crate) fn exported(script: &JobScript, params: &Value) -> Value {
    let source = params["base"]
        .as_str()
        .or_else(|| params["checkpoint_digest"].as_str())
        .unwrap_or_default();
    let tier = params["tier"].as_str().unwrap_or("Q8_0");
    let bytes = format!("GGUF scripted export of {source} at {tier}").into_bytes();
    let digest = Digest::of(&bytes);
    std::fs::write(script.store.join(digest.hex()), &bytes).unwrap();
    json!({
        "status": "completed", "objective": "export", "format": "gguf", "tier": tier,
        "architecture": params["arch"].as_str().unwrap_or("qwen3"),
        "artifact_digest": digest.hex(), "bytes": bytes.len(), "tensors": 3, "quantized": 2,
        "kept": 1, "quantized_params": 4096,
        "source": if params["base"].is_string() {
            json!({"base": source})
        } else {
            json!({"checkpoint_digest": source})
        },
    })
}
