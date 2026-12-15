// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that train every weight of
// a model as a job of a shared service and serve the result by name, for its
// clients. If your team needs expertise in testing full-parameter training
// clients against a scripted service, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The checkpoint jobs of the scripted service (`full_train`, `merge`,
//! `speech_sft`): two files and their manifest published to the artifact
//! store, installed in the model store when the script names one, where the
//! endpoint then lists them by name (`local/<name>`) as brain serves an
//! installed checkpoint; and what a `full_train` with `validate_only`
//! answers.

// Test support: a store that cannot be written is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use serde_json::{json, Value};
use splinter_core::digest::Digest;

use crate::scripted::jobs::JobScript;

/// What the scripted base checkpoint's manifest is digested from.
const SCRIPTED_BASE_MANIFEST: &[u8] = b"scripted base checkpoint manifest";

/// The checkpoints installed in the model store `models`, as brain serves
/// them: `local/<name>`, in name order.
pub(crate) fn installed(models: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(models.join("local"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| !name.starts_with('.'))
        .map(|name| format!("local/{name}"))
        .collect();
    names.sort();
    names
}

/// A checkpoint published to the artifact store.
pub(crate) struct PublishedCheckpoint {
    /// Its files, by name.
    pub files: Vec<(&'static str, Vec<u8>)>,
    /// The files as a report lists them.
    pub listed: Vec<Value>,
    /// The digest its manifest is stored under.
    pub manifest: Digest,
}

/// Publishes a checkpoint of two files, one holding `weights`, and its manifest to `store`.
pub(crate) fn publish_checkpoint(store: &std::path::Path, weights: &[u8]) -> PublishedCheckpoint {
    let publish = |bytes: &[u8]| {
        let digest = Digest::of(bytes);
        std::fs::write(store.join(digest.hex()), bytes).unwrap();
        digest
    };
    let files = vec![
        ("config.json", b"{\"model_type\": \"qwen3\"}".to_vec()),
        ("model.safetensors", weights.to_vec()),
    ];
    let listed: Vec<Value> = files
        .iter()
        .map(|(name, bytes)| json!({"name": name, "digest": publish(bytes).hex(), "bytes": bytes.len()}))
        .collect();
    let manifest = json!({"format": "brain-checkpoint-manifest-v1", "files": listed});
    let manifest = publish(manifest.to_string().as_bytes());
    PublishedCheckpoint {
        files,
        listed,
        manifest,
    }
}

/// A checkpoint job (`full_train`, `speech_sft` or `merge`): two files and
/// their manifest published to the store, installed in the model store when
/// the script names one.
pub(crate) fn checkpoint(
    script: &JobScript,
    action: &str,
    params: &Value,
) -> (Vec<(u64, String, Value)>, Value) {
    let weights = format!("scripted {action} weights, seed {}", params["seed"]).into_bytes();
    let PublishedCheckpoint {
        files,
        listed,
        manifest: manifest_digest,
    } = publish_checkpoint(&script.store, &weights);
    let name = params["install_as"].as_str().unwrap_or_default();
    if let (Some(models), false) = (&script.models, name.is_empty()) {
        let dir = models.join("local").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        for (file, bytes) in files {
            std::fs::write(dir.join(file), bytes).unwrap();
        }
    }
    // Every checkpoint job but a merge trains, in steps, as ranks.
    let full = action != "merge";
    let steps = if full { script.steps } else { 0 };
    let frames = (1..=steps)
        .map(|s| (u64::from(s), "frame".to_string(), json!({"type": "step", "step": s, "steps": steps, "loss": 1.0 / f64::from(s), "seconds": f64::from(s)})))
        .collect();
    let report = json!({
        "status": "completed",
        "objective": match action { "full_train" => "full_sft", other => other },
        "weights_sha256": Digest::sha256_of(&weights).as_str(),
        "steps_completed": steps,
        "initial_loss": if full { json!(2.0) } else { Value::Null },
        "final_loss": if full { json!(1.0) } else { Value::Null },
        "checkpoint_digest": manifest_digest.hex(),
        "files": listed,
        "installed_as": if name.is_empty() { Value::Null } else { json!(format!("local/{name}")) },
    });
    let mut report = report;
    if script.reports_install {
        // What brain says of an installation: whether it serves it, and the
        // checkpoint-manifest digests of the base trained on (a job that
        // trains from one) and of the files installed.
        report["served"] = json!(script.serves_installed && !name.is_empty());
        report["installed_manifest_digest"] = json!(manifest_digest.hex());
        if matches!(action, "full_train" | "merge") {
            report["base_manifest_digest"] = json!(Digest::of(SCRIPTED_BASE_MANIFEST).hex());
        }
    }
    if let (true, Some(parallel)) = (full, &script.parallel) {
        report["parallel"] = parallel.clone();
    }
    (frames, report)
}

/// What a `full_train` with `validate_only` answers, in brain's words: the
/// plan the run would train with and what each card is charged; the
/// datasets are `check_dataset`'s to count.
pub(crate) fn validated_full(params: &Value) -> Value {
    json!({
        "status": "valid", "objective": "full_sft", "base": params["base"], "arch": "qwen3",
        "steps": params["steps"], "grad_accum": params["grad_accum"],
        "max_block": params["max_block"], "lr": params["lr"].as_f64().unwrap_or(1e-5),
        "weight_decay": params["weight_decay"], "exit_entropy": Value::Null,
        "train_precision": params["train_precision"].as_str().unwrap_or("fp32"),
        "cards": 1, "sharding": "replicated", "device_bytes": 3u64 << 30,
        "footprint": "replicated on one card: weights, gradients and one step's activations 3 GiB",
    })
}
