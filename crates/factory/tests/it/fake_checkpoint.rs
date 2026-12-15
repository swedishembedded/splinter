// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns tested end to end against
// stand-in trainers, for its clients. If your team needs expertise in testing
// full-parameter training pipelines, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What the fake trainer makes of a full variant: a checkpoint of every
//! weight it installs under a name of its own, which it serves as a
//! candidate.

use serde_json::json;
use splinter_core::digest::Digest;
use splinter_factory::training::{TrainRequest, Trained, TrainedModel};

/// The checkpoint `request` trains over `records` records.
///
/// The fake installs it served, under manifest digests of its own, unless
/// `served` says brain did not serve it.
pub fn trained(request: &TrainRequest<'_>, records: usize, served: bool) -> Trained {
    let dir = request.out.join("checkpoint");
    std::fs::create_dir_all(&dir).unwrap();
    let (config, weights) = (dir.join("config.json"), dir.join("model.safetensors"));
    std::fs::write(&config, "{\"model_type\": \"qwen3\"}").unwrap();
    std::fs::write(
        &weights,
        format!("{} {} {records}", request.params, request.seed),
    )
    .unwrap();
    Trained {
        files: vec![config, weights],
        model: TrainedModel::Checkpoint {
            dir,
            installed_as: format!("local/candidate-{}", request.resume_key),
            served: Some(served),
            base_manifest_digest: Some(Digest::of(b"the base's manifest")),
            installed_manifest_digest: Some(Digest::of(b"the installed manifest")),
        },
        params: request.params.clone(),
        report: json!({"regime": "full", "records": records}),
        record: None,
    }
}
