// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases of fully fine-tuned models
// that deploy without the system that trained them, every file verified and
// its evidence beside it, for its clients. If your team needs expertise in
// shipping full-parameter fine-tunes, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a run's release of a full candidate (every weight trained, its
//! checkpoint kept with the champion) leaves by the ways an adapter leaves.
//!
//! * Exported as a directory plain brain loads as a model: the checkpoint's
//!   files at their places, `checkpoint-manifest.json` naming each with its
//!   SHA-256 (the manifest's own is the export's digest), the release's
//!   record and evaluations and a card; asked again, answered as it is; a
//!   changed file is never exported.
//! * Never merged: it holds every weight already.
//! * Written as a GGUF by brain from the checkpoint's published manifest,
//!   with no merge, the record naming the checkpoint it was made from.
//! * Published to a private model repository with every file of the
//!   checkpoint and a card from the run's evidence.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Value};
use splinter_agent::CancelToken;
use splinter_core::digest::Digest;
use splinter_core::terms::{Terms, UsagePolicy};
use splinter_model::served_train::{ExportSource, ExportedGguf, GgufExport};
use splinter_orchestrator::{Context, OrchestratorError};
use splinter_pipelines::hub::{publish_model, Hub, ModelPublishRequest};
use splinter_pipelines::release::gguf::{export_gguf, EXPORTED_FILE, MERGE_DIR};
use splinter_pipelines::release::merge::merge;
use splinter_pipelines::release::standalone::{
    export_release, ExportedModel, CHECKPOINT_MANIFEST_FILE, EVALUATION_FILE, RELEASE_FILE,
};
use splinter_pipelines::train::{TrainPlan, Trainer};
use splinter_store::factory::products::{ProductManifest, MANIFEST_SCHEMA, VIEW_MANIFEST};

use crate::common::hub::{Emulator, Quirks};
use crate::common::Scratch;
use crate::release_tools::context;

const CONFIG: &[u8] = b"{\"model_type\": \"qwen3\"}";
const WEIGHTS: &[u8] = b"every weight of full-8";

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// A run in `dir` whose promotion stage `release` promoted the full
/// candidate `full-8`, trained from `Qwen/Qwen3-0.6B` on the dataset stage
/// `sft` under `terms`, its checkpoint kept with the champion as the factory
/// writes them.
fn full_run_release(dir: &Path, terms: &Terms) -> String {
    let kept = dir.join("release/champion/checkpoint");
    std::fs::create_dir_all(&kept).unwrap();
    std::fs::write(kept.join("config.json"), CONFIG).unwrap();
    std::fs::write(kept.join("model.safetensors"), WEIGHTS).unwrap();
    let files = json!([
        { "path": "config.json", "digest": Digest::sha256_of(CONFIG) },
        { "path": "model.safetensors", "digest": Digest::sha256_of(WEIGHTS) },
    ]);
    let record = json!({
        "schema": "splinter.release/1", "promote": true, "promoted": "full-8",
        "candidates": [{
            "candidate": "full-8", "purpose": "target", "decision": "improved",
            "difference": 0.25, "eligible": true, "gates": { "target": "improved" },
            "gate_reasons": { "target": "the sign test found it better" },
        }],
        "lineage": [],
        "champion": {
            "base": "brain:local/full-8-0123456789ab", "adapter": null, "adapter_digest": null,
            "candidate": "full-8",
            "checkpoint": { "dir": "champion/checkpoint", "files": files },
        },
        "trained_from": { "training": "full-8", "dataset": "sft", "dataset_product": "sha256:00" },
    });
    std::fs::write(dir.join("release/release.json"), record.to_string()).unwrap();
    let manifest = ProductManifest {
        schema: MANIFEST_SCHEMA.into(),
        stage: Digest::of(b"release"),
        name: "release".into(),
        files: Vec::new(),
        created_at: "2026-12-14T12:00:00.000Z".into(),
    };
    std::fs::write(
        dir.join("release").join(VIEW_MANIFEST),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("full-8")).unwrap();
    let candidate = json!({
        "schema": "splinter.candidate/1", "name": "full-8", "kind": "full",
        "base": "brain:Qwen/Qwen3-0.6B", "artifacts": [], "dataset": Digest::of(b"sft"),
        "method": "full", "params": { "steps": 20 }, "trainer": "brain served-train",
        "seed": 5, "report": { "regime": "full" },
        "served_as": "local/full-8-0123456789ab", "installed_as": "local/full-8-0123456789ab",
        "load_checked": true,
    });
    std::fs::write(dir.join("full-8/candidate.json"), candidate.to_string()).unwrap();
    std::fs::create_dir_all(dir.join("sft")).unwrap();
    let file = json!({ "path": "train.jsonl", "digest": Digest::of(b"") });
    let dataset = json!({
        "schema": "splinter.dataset/1", "name": "sft", "objective": "sft",
        "projection": "native-sft", "admission": "verified-success", "target": "brain:Qwen/Qwen3-0.6B",
        "sources": [], "train": file, "validation": file, "accepted": file, "excluded": file,
        "supervision": file, "waterfall": [], "exclusions": {}, "terms": terms,
    });
    std::fs::write(dir.join("sft/dataset.json"), dataset.to_string()).unwrap();
    dir.display().to_string()
}

fn redistributable() -> Terms {
    UsagePolicy::Redistributable.terms("apache-2.0")
}

#[test]
fn a_full_release_is_exported_as_a_model_brain_loads_alone_with_its_manifest() {
    let scratch = Scratch::new("release-full-export");
    let ctx = context(&scratch);
    let run = full_run_release(&scratch.0.join("runs/vim"), &redistributable());
    let out = scratch.0.join("export");
    let export = export_release(&ctx, &run, &out).unwrap();

    assert_eq!(export.release, format!("{run}#release"));
    assert_eq!(std::fs::read(out.join("config.json")).unwrap(), CONFIG);
    assert_eq!(
        std::fs::read(out.join("model.safetensors")).unwrap(),
        WEIGHTS
    );
    let manifest = std::fs::read(out.join(CHECKPOINT_MANIFEST_FILE)).unwrap();
    let listed = serde_json::from_slice::<Value>(&manifest).unwrap();
    assert_eq!(
        listed["files"][1],
        json!({ "path": "model.safetensors", "digest": Digest::sha256_of(WEIGHTS) })
    );
    assert_eq!(
        export.model,
        ExportedModel::Checkpoint {
            trained_from: "Qwen/Qwen3-0.6B".into(),
            manifest_digest: Digest::sha256_of(&manifest),
            files: 2,
        }
    );
    assert!(
        export
            .serve
            .ends_with(&format!("--checkpoint {}", out.display())),
        "{}",
        export.serve
    );
    assert_eq!(
        read_json(&out.join(RELEASE_FILE))["candidate"]["kind"],
        "full"
    );
    assert!(read_json(&out.join(EVALUATION_FILE))["candidates"].is_array());
    assert_eq!(
        export_release(&ctx, &run, &out).unwrap(),
        export,
        "a whole export is answered as it is"
    );

    std::fs::write(
        scratch
            .0
            .join("runs/vim/release/champion/checkpoint/model.safetensors"),
        b"changed",
    )
    .unwrap();
    let changed = export_release(&ctx, &run, &scratch.0.join("changed")).unwrap_err();
    assert!(changed.to_string().contains("does not match"), "{changed}");
}

/// A trainer that publishes a checkpoint as the digest of its files and
/// exports a checkpoint named by digest as a GGUF of it, as brain does; it
/// merges nothing.
#[derive(Default)]
struct Exporting {
    published: Mutex<Vec<PathBuf>>,
    exported: Mutex<Vec<ExportSource>>,
}

impl Trainer for Exporting {
    fn train(
        &self,
        _: &Context,
        _: &TrainPlan,
        _: &CancelToken,
    ) -> Result<splinter_model::train::Trained, OrchestratorError> {
        Err(OrchestratorError::Refused("trains nothing".into()))
    }

    fn train_preference(
        &self,
        _: &Context,
        _: &TrainPlan,
        _: &CancelToken,
    ) -> Result<splinter_model::train::TrainedPreference, OrchestratorError> {
        Err(OrchestratorError::Refused("trains nothing".into()))
    }

    fn publish_checkpoint(&self, _: &Context, dir: &Path) -> Result<Digest, OrchestratorError> {
        self.published.lock().unwrap().push(dir.to_path_buf());
        let config = std::fs::read(dir.join("config.json")).unwrap();
        let weights = std::fs::read(dir.join("model.safetensors")).unwrap();
        Ok(Digest::of(&[config, weights].concat()))
    }

    fn export_gguf(
        &self,
        _: &Context,
        request: &GgufExport,
        work_dir: &Path,
        out: &Path,
        _: &CancelToken,
    ) -> Result<ExportedGguf, OrchestratorError> {
        self.exported.lock().unwrap().push(request.source.clone());
        std::fs::create_dir_all(work_dir).unwrap();
        let tier = request.tier.clone().unwrap_or_else(|| "Q8_0".into());
        let bytes = format!("GGUF of {:?} at {tier}", request.source).into_bytes();
        std::fs::write(out, &bytes).unwrap();
        Ok(ExportedGguf {
            file: out.to_path_buf(),
            artifact_digest: Digest::of(&bytes),
            bytes: bytes.len() as u64,
            format: "gguf".into(),
            tier,
            architecture: "qwen3".into(),
            tensors: 3,
            quantized: 2,
            kept: 1,
            quantized_params: 4096,
            source: request.source.clone(),
        })
    }
}

#[test]
fn a_full_release_is_never_merged_and_is_written_as_a_gguf_from_its_checkpoint() {
    let scratch = Scratch::new("release-full-gguf");
    let ctx = context(&scratch);
    let run = full_run_release(&scratch.0.join("runs/vim"), &redistributable());
    let trainer = Exporting::default();

    let refused = merge(
        &ctx,
        &trainer,
        &run,
        &scratch.0.join("merged"),
        &CancelToken::default(),
    )
    .unwrap_err();
    assert!(
        refused.to_string().contains("nothing to merge"),
        "{refused}"
    );

    let out = scratch.0.join("gguf");
    let exported =
        export_gguf(&ctx, &trainer, &run, "Q8_0", &out, &CancelToken::default()).unwrap();
    let published = trainer.published.lock().unwrap().clone();
    assert_eq!(published.len(), 1);
    assert!(published[0].ends_with("release/champion/checkpoint"));
    let digest = Digest::of(&[CONFIG, WEIGHTS].concat());
    assert_eq!(
        *trainer.exported.lock().unwrap(),
        vec![ExportSource::Checkpoint(digest.clone())]
    );
    assert_eq!(exported.checkpoint_digest, Some(digest));
    assert_eq!(
        (
            exported.merged.as_ref(),
            exported.merged_weights_digest.as_ref()
        ),
        (None, None)
    );
    assert_eq!(exported.base_model, "Qwen/Qwen3-0.6B");
    assert!(!out.join(MERGE_DIR).exists(), "nothing was merged");
    assert_eq!(out.join("full-8-Q8_0.gguf"), exported.file);
    let record = read_json(&out.join(EXPORTED_FILE));
    assert_eq!(record["candidate"], "full-8");
    assert!(record["merged"].is_null(), "{record}");

    // Asked again: answered from its record, nothing exported again.
    assert_eq!(
        export_gguf(&ctx, &trainer, &run, "Q8_0", &out, &CancelToken::default()).unwrap(),
        exported
    );
    assert_eq!(trainer.exported.lock().unwrap().len(), 1);
}

#[test]
fn a_full_release_is_published_private_with_every_file_of_its_checkpoint() {
    let scratch = Scratch::new("release-full-publish");
    let ctx = context(&scratch);
    let run = full_run_release(&scratch.0.join("runs/vim"), &redistributable());
    let emulator = Emulator::start(Quirks::default());
    let hub = Hub::new(emulator.url(), Some("test-token".into()))
        .unwrap()
        .for_models();
    let request = ModelPublishRequest {
        release: run.clone(),
        repo: "lab/vim-full".into(),
        license: None,
        public: false,
    };
    let published = publish_model(&ctx, &hub, &request).unwrap();
    assert!(published.committed && published.private);
    let kept = "models/lab/vim-full";
    for file in [
        "config.json",
        "model.safetensors",
        CHECKPOINT_MANIFEST_FILE,
        RELEASE_FILE,
        EVALUATION_FILE,
        "README.md",
    ] {
        assert!(published.files.iter().any(|f| f == file), "{file}");
        assert!(emulator.file(kept, file).is_some(), "{file} on the hub");
    }
    assert_eq!(emulator.file(kept, "model.safetensors").unwrap(), WEIGHTS);
    let card = String::from_utf8(emulator.file(kept, "README.md").unwrap()).unwrap();
    for expected in [
        "base_model: Qwen/Qwen3-0.6B",
        "Every weight of the candidate `full-8`",
        "## Evaluation",
        "--checkpoint <this repository>",
    ] {
        assert!(card.contains(expected), "{expected} in\n{card}");
    }
    assert!(!card.contains("- lora"), "{card}");
}
