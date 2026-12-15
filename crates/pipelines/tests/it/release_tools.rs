// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a release leaves the store, and an alias moves back, only with its
//! artifact verified.
//!
//! * A rollback moves an alias to an earlier release of it only on
//!   approval; unapproved it reports the plan and moves nothing; a release
//!   the alias never had is refused; one whose artifact changed is refused;
//!   the history keeps every move.
//! * An adapter release is written as a directory brain serves alone: the
//!   adapter byte for byte, a manifest naming it relative to itself with
//!   its digest, the release's manifest and evaluation, a card; never into
//!   a directory that holds other files (its own complete export is
//!   answered as it is), and never for a full checkpoint.
//! * A merge goes through the trainer (brain's merge job), its weights are
//!   checked against the digest the trainer reported, and its record names
//!   the release and candidate; a recorded merge is answered from its
//!   record, never merged again, and another release's is refused.
//! * A release a run's promotion stage made (`release.json`) is exported
//!   and merged by the same functions: its adapter verified, its record and
//!   evaluations beside it, merged into the base its champion names; a
//!   release that promoted nothing is refused.

#![allow(clippy::unwrap_used)]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Mutex;

use serde_json::{json, Value};
use splinter_agent::CancelToken;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_core::terms::{Distribution, Terms, UsagePolicy};
use splinter_core::training::{Regime, TrainingSummary};
use splinter_eval::gate::{Check, GateConfig, GateReport};
use splinter_model::served_train::{ExportSource, ExportedGguf, GgufExport};
use splinter_model::train::{Trained, TrainedPreference};
use splinter_orchestrator::releases::{
    Provenance, ReleaseGate, ReleaseManifest, ReleasedArtifact, RELEASE_FORMAT,
};
use splinter_orchestrator::{Context, OrchestratorError};
use splinter_pipelines::release::gguf::{export_gguf, EXPORTED_FILE, MERGE_DIR};
use splinter_pipelines::release::merge::{merge, MERGED_FILE};
use splinter_pipelines::release::standalone::{
    export_release, ExportedModel, ADAPTER_FILE, ADAPTER_MANIFEST_FILE, EVALUATION_FILE,
    RELEASE_FILE,
};
use splinter_pipelines::release::{rollback, RollbackRequest};
use splinter_pipelines::train::{ModelCheckpoint, TrainPlan, Trainer};
use splinter_store::artifacts::ArtifactSpec;
use splinter_store::factory::products::{ProductManifest, MANIFEST_SCHEMA, VIEW_MANIFEST};
use splinter_store::lineage::DatasetLineage;

use crate::common::{config, Scratch};

pub(crate) const ALIAS: &str = "default";

pub(crate) fn context(scratch: &Scratch) -> Context {
    Context::new(config(scratch), false).unwrap()
}

/// Releases candidate `name`, an adapter of its own bytes (or a full
/// checkpoint), continuing `parent`, redistributable and unrestricted.
pub(crate) fn release(
    ctx: &Context,
    name: &str,
    parent: Option<&ReleaseId>,
    full: bool,
) -> ReleaseId {
    release_with(
        ctx,
        name,
        parent,
        full,
        UsagePolicy::Redistributable.terms("apache-2.0"),
        Distribution::Unrestricted,
        json!({ "trainer": "spec" }),
    )
}

/// Releases candidate `name` as [`release`] does, under `terms`, released
/// for `distribution`, with `record` as its trainer's record; a
/// `base_license` in `record` is the licence the base's metadata stated.
pub(crate) fn release_with(
    ctx: &Context,
    name: &str,
    parent: Option<&ReleaseId>,
    full: bool,
    terms: Terms,
    distribution: Distribution,
    record: Value,
) -> ReleaseId {
    let base_license = record["base_license"].as_str().map(str::to_owned);
    let dataset = Digest::of(format!("dataset of {name}").as_bytes());
    ctx.workspace()
        .record_dataset(
            &dataset,
            &DatasetLineage {
                recipe: json!({ "view": "spec" }),
                records: 1,
            },
            &[],
        )
        .unwrap();
    ctx.workspace()
        .record_candidate(
            &json!({ "candidate": name }),
            name,
            std::slice::from_ref(&dataset),
            "sft",
            parent.map(|p| &p.0),
        )
        .unwrap();
    let bytes = format!("weights of {name}");
    let kept = ctx
        .artifacts()
        .put_bytes(
            bytes.as_bytes(),
            &ArtifactSpec::new("release", "spec")
                .with_extension(".safetensors")
                .with_sha256(),
        )
        .unwrap()
        .digest;
    let artifact = if full {
        ReleasedArtifact::FullCheckpoint {
            architecture: "qwen3".into(),
            checkpoint_digest: Digest::sha256_of(bytes.as_bytes()),
            checkpoint_artifact: kept,
        }
    } else {
        ReleasedArtifact::Adapter {
            base_model: "Qwen/Qwen3-0.6B".into(),
            base_digest: Digest::sha256_of(b"base"),
            adapter_digest: Digest::sha256_of(bytes.as_bytes()),
            adapter_artifact: kept,
        }
    };
    let why = "written by the release tools spec";
    let manifest = ReleaseManifest {
        format: RELEASE_FORMAT.into(),
        artifact,
        parent: parent.cloned(),
        candidate: name.into(),
        datasets: vec![splinter_core::dataset::DatasetId(dataset)],
        replay: None,
        rehearsal: None,
        training: Some(TrainingSummary {
            from: "local:base".into(),
            steps: 1,
            rank: 4,
            records: 1,
            regime: Regime::Sft,
            base_score: None,
            tuned_score: None,
            preference: None,
            curve: None,
            record,
            terms: Some(terms.clone()),
        }),
        gate: ReleaseGate::Llm {
            report: Box::new(GateReport::new(
                GateConfig::default(),
                Check::unmeasured(why),
                Check::unmeasured(why),
                Check::unmeasured(why),
                Check::unmeasured(why),
            )),
            promotion: None,
        },
        metrics: None,
        terms,
        distribution,
        provenance: Provenance {
            base_license,
            ..Provenance::default()
        },
        generation: None,
        created_at: format!("2026-12-14T12:00:0{}.000Z", name.len() % 10),
    };
    ctx.releases().put(&manifest).unwrap().id
}

/// Three releases, each continuing the one before, the alias moved to each.
pub(crate) fn lineage(ctx: &Context) -> [ReleaseId; 3] {
    let first = release(ctx, "first", None, false);
    let second = release(ctx, "second", Some(&first), false);
    let third = release(ctx, "third", Some(&second), false);
    let store = ctx.releases();
    store.move_alias(ALIAS, None, &first, "t1").unwrap();
    store
        .move_alias(ALIAS, Some(&first), &second, "t2")
        .unwrap();
    store
        .move_alias(ALIAS, Some(&second), &third, "t3")
        .unwrap();
    [first, second, third]
}

fn request(to: Option<&ReleaseId>, approved: bool) -> RollbackRequest {
    RollbackRequest {
        alias: ALIAS.into(),
        to: to.map(|id| id.0.hex()[..12].to_owned()),
        approved,
    }
}

#[test]
fn a_rollback_moves_the_alias_back_only_on_approval_to_a_verified_release() {
    let scratch = Scratch::new("release-rollback");
    let ctx = context(&scratch);
    let [first, second, third] = lineage(&ctx);

    let plan = rollback(&ctx, &request(Some(&first), false)).unwrap();
    assert!(!plan.moved);
    assert_eq!(
        (plan.from.clone(), plan.to.clone()),
        (third.clone(), first.clone())
    );
    assert_eq!(ctx.releases().alias(ALIAS).unwrap(), Some(third.clone()));

    let moved = rollback(&ctx, &request(Some(&first), true)).unwrap();
    assert!(moved.moved);
    assert_eq!(ctx.releases().alias(ALIAS).unwrap(), Some(first.clone()));
    let history: Vec<ReleaseId> = moved.history.iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(
        history,
        [first.clone(), second.clone(), third.clone(), first.clone()]
    );

    // A release this alias never had is not earlier on it.
    let elsewhere = release(&ctx, "elsewhere", None, false);
    let refused = rollback(&ctx, &request(Some(&elsewhere), true)).unwrap_err();
    assert!(refused.to_string().contains("only back"), "{refused}");

    // An artifact that changed under the store is refused.
    let artifact = ctx.releases().get(&second).unwrap().artifact;
    let size = std::fs::metadata(&artifact).unwrap().len() as usize;
    std::fs::set_permissions(&artifact, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::fs::write(&artifact, "x".repeat(size)).unwrap();
    let changed = rollback(&ctx, &request(Some(&second), true)).unwrap_err();
    assert!(changed.to_string().contains("hashes to"), "{changed}");
    assert_eq!(ctx.releases().alias(ALIAS).unwrap(), Some(first));
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn an_adapter_release_is_written_as_a_directory_brain_serves_alone() {
    let scratch = Scratch::new("release-standalone");
    let ctx = context(&scratch);
    let [first, _, third] = lineage(&ctx);
    let out = scratch.0.join("export");
    let export = export_release(&ctx, ALIAS, &out).unwrap();
    assert_eq!(export.release, third.to_string());
    let stored = ctx.releases().get(&third).unwrap();
    assert_eq!(
        std::fs::read(out.join(ADAPTER_FILE)).unwrap(),
        std::fs::read(&stored.artifact).unwrap()
    );
    let manifest = read_json(&out.join(ADAPTER_MANIFEST_FILE));
    assert_eq!(manifest["adapter"], ADAPTER_FILE);
    let ExportedModel::Adapter { adapter_digest, .. } = &export.model else {
        panic!("an adapter release exports an adapter: {:?}", export.model);
    };
    assert_eq!(manifest["digest"], adapter_digest.as_str());
    let released = read_json(&out.join(RELEASE_FILE));
    assert_eq!(released["id"], json!(third));
    assert_eq!(
        released["manifest"]["artifact"]["base_model"],
        "Qwen/Qwen3-0.6B"
    );
    assert!(read_json(&out.join(EVALUATION_FILE))["gate"].is_object());
    assert!(std::fs::read_to_string(out.join("README.md"))
        .unwrap()
        .contains("--serve-adapters"));

    assert_eq!(
        export_release(&ctx, ALIAS, &out).unwrap(),
        export,
        "a complete export of the release is answered as it is"
    );
    assert!(
        export_release(&ctx, &first.0.hex()[..12], &out).is_err(),
        "out holds another release's files"
    );
    let full = release(&ctx, "full", None, true);
    let refused = export_release(&ctx, &full.0.hex()[..12], &scratch.0.join("full")).unwrap_err();
    assert!(refused.to_string().contains("full checkpoint"), "{refused}");
}

/// A trainer that merges by writing a checkpoint of the adapter's bytes,
/// and reports a digest of them, or a wrong one; and exports a checkpoint as
/// a GGUF of its name and tier, as brain's export publishes and the client
/// fetches it.
pub(crate) struct Merging {
    pub(crate) honest: bool,
    pub(crate) asked: Mutex<Vec<(std::path::PathBuf, std::path::PathBuf)>>,
    /// The checkpoints it was asked to export, by the name brain's store gives them.
    pub(crate) exported: Mutex<Vec<String>>,
}

impl Merging {
    /// A trainer that reports the merged weights' own digest when `honest`.
    pub(crate) fn new(honest: bool) -> Self {
        Self {
            honest,
            asked: Mutex::new(Vec::new()),
            exported: Mutex::new(Vec::new()),
        }
    }
}

impl Trainer for Merging {
    fn train(
        &self,
        _: &Context,
        _: &TrainPlan,
        _: &CancelToken,
    ) -> Result<Trained, OrchestratorError> {
        Err(OrchestratorError::Refused("merges only".into()))
    }

    fn train_preference(
        &self,
        _: &Context,
        _: &TrainPlan,
        _: &CancelToken,
    ) -> Result<TrainedPreference, OrchestratorError> {
        Err(OrchestratorError::Refused("merges only".into()))
    }

    fn merge(
        &self,
        _: &Context,
        base: &Path,
        adapter: &Path,
        out_dir: &Path,
        _: &CancelToken,
    ) -> Result<ModelCheckpoint, OrchestratorError> {
        self.asked
            .lock()
            .unwrap()
            .push((base.to_path_buf(), adapter.to_path_buf()));
        std::fs::create_dir_all(out_dir).unwrap();
        let weights = out_dir.join("model.safetensors");
        let bytes = std::fs::read(adapter).unwrap();
        std::fs::write(&weights, &bytes).unwrap();
        let digest = if self.honest {
            Digest::sha256_of(&bytes)
        } else {
            Digest::sha256_of(b"other")
        };
        Ok(ModelCheckpoint {
            dir: out_dir.to_path_buf(),
            weights,
            weights_digest: digest.to_string(),
            steps_completed: 0,
            initial_loss: None,
            final_loss: None,
            parallel: None,
            served: None,
            base_manifest_digest: None,
            installed_manifest_digest: None,
        })
    }

    fn export_gguf(
        &self,
        _: &Context,
        request: &GgufExport,
        work_dir: &Path,
        out: &Path,
        _: &CancelToken,
    ) -> Result<ExportedGguf, OrchestratorError> {
        let ExportSource::Model(source) = &request.source else {
            return Err(OrchestratorError::Refused("exports a model by name".into()));
        };
        self.exported.lock().unwrap().push(source.clone());
        std::fs::create_dir_all(work_dir).unwrap();
        let tier = request.tier.clone().unwrap_or_else(|| "Q8_0".into());
        let bytes = format!("GGUF of {source} at {tier}").into_bytes();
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
fn a_release_exports_as_one_gguf_of_its_merge_related_to_its_candidate() {
    let scratch = Scratch::new("release-gguf");
    let ctx = context(&scratch);
    let [first, _, third] = lineage(&ctx);
    let trainer = Merging::new(true);
    let out = scratch.0.join("gguf");
    let exported =
        export_gguf(&ctx, &trainer, ALIAS, "Q4_K", &out, &CancelToken::default()).unwrap();
    assert_eq!(
        (
            exported.release.as_str(),
            exported.candidate.as_str(),
            exported.tier.as_str()
        ),
        (third.to_string().as_str(), "third", "Q4_K")
    );
    // The merged checkpoint, by the name brain's model store gives it.
    let merged = read_json(&out.join(MERGE_DIR).join(MERGED_FILE));
    assert_eq!(merged["release"], json!(third));
    assert_eq!(
        *trainer.exported.lock().unwrap(),
        vec!["merge/checkpoint".to_owned()]
    );
    assert_eq!(
        merged["weights_digest"],
        json!(exported.merged_weights_digest.as_ref().unwrap())
    );
    let bytes = std::fs::read(&exported.file).unwrap();
    assert_eq!(Digest::of(&bytes), exported.artifact_digest);
    assert!(exported.file.starts_with(&out));
    let record = read_json(&out.join(EXPORTED_FILE));
    assert_eq!(
        (
            &record["release"],
            &record["candidate"],
            &record["artifact_digest"]
        ),
        (
            &json!(third),
            &json!("third"),
            &json!(exported.artifact_digest)
        )
    );

    // Asked again: answered from its record, nothing merged or exported again.
    assert_eq!(
        export_gguf(&ctx, &trainer, ALIAS, "Q4_K", &out, &CancelToken::default()).unwrap(),
        exported
    );
    assert_eq!(
        (
            trainer.asked.lock().unwrap().len(),
            trainer.exported.lock().unwrap().len()
        ),
        (1, 1)
    );
    // Another tier or another release is another directory; a changed file is refused.
    for (release, tier) in [
        (ALIAS.to_owned(), "Q8_0"),
        (first.0.hex()[..12].to_owned(), "Q4_K"),
    ] {
        let refused = export_gguf(
            &ctx,
            &trainer,
            &release,
            tier,
            &out,
            &CancelToken::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(refused.contains("a new directory"), "{refused}");
    }
    std::fs::write(&exported.file, b"changed").unwrap();
    let refused = export_gguf(&ctx, &trainer, ALIAS, "Q4_K", &out, &CancelToken::default())
        .unwrap_err()
        .to_string();
    assert!(refused.contains("hashes to"), "{refused}");
}

#[test]
fn a_merge_goes_through_the_trainer_and_is_related_to_its_release() {
    let scratch = Scratch::new("release-merge");
    let ctx = context(&scratch);
    let [first, _, third] = lineage(&ctx);
    let trainer = Merging::new(true);
    let out = scratch.0.join("merged");
    let merged = merge(&ctx, &trainer, ALIAS, &out, &CancelToken::default()).unwrap();
    assert_eq!(merged.release, third.to_string());
    assert_eq!(merged.candidate, "third");
    let (base, adapter) = trainer.asked.lock().unwrap()[0].clone();
    assert_eq!(base, ctx.config().policy_base);
    assert_eq!(adapter, ctx.releases().get(&third).unwrap().artifact);
    let record = read_json(&out.join(MERGED_FILE));
    assert_eq!(record["release"], json!(third));
    assert_eq!(record["weights_digest"], json!(merged.weights_digest));

    let lying = Merging::new(false);
    let refused = merge(
        &ctx,
        &lying,
        ALIAS,
        &scratch.0.join("lying"),
        &CancelToken::default(),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("brain reported"), "{refused}");
    assert_eq!(
        merge(&ctx, &trainer, ALIAS, &out, &CancelToken::default()).unwrap(),
        merged,
        "a recorded merge is answered from its record"
    );
    assert_eq!(
        trainer.asked.lock().unwrap().len(),
        1,
        "and not merged again"
    );
    let refused = merge(
        &ctx,
        &trainer,
        &first.0.hex()[..12],
        &out,
        &CancelToken::default(),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("another release"), "{refused}");
}

/// A run in `dir` whose promotion stage `release` promoted the candidate
/// `lora`, an adapter of the base `Qwen/Qwen3-0.6B` trained on the dataset
/// stage `sft` under `terms`, as the factory writes them.
pub(crate) fn run_release(dir: &Path, terms: &Terms, promoted: bool) -> String {
    run_release_from(dir, terms, promoted, b"weights of lora", &[])
}

/// [`run_release`] with the adapter `adapter` and the dataset built from
/// `sources` (the session files a `dataset.sessions` stage read).
pub(crate) fn run_release_from(
    dir: &Path,
    terms: &Terms,
    promoted: bool,
    adapter: &[u8],
    sources: &[Digest],
) -> String {
    let digest = Digest::sha256_of(adapter);
    std::fs::create_dir_all(dir.join("release/champion")).unwrap();
    std::fs::write(dir.join("release/champion/adapter.safetensors"), adapter).unwrap();
    let record = json!({
        "schema": "splinter.release/1", "promote": true,
        "promoted": promoted.then_some("lora"),
        "candidates": [{
            "candidate": "lora", "purpose": "target", "decision": "improved",
            "difference": 0.25, "eligible": true,
            "gates": { "target": "improved", "retention": "retained" },
            "gate_reasons": { "target": "the sign test found it better", "retention": "nothing lost" },
        }],
        "lineage": [],
        "champion": {
            "base": "brain:Qwen/Qwen3-0.6B", "adapter": "champion/adapter.safetensors",
            "adapter_digest": digest, "candidate": "lora",
        },
        "trained_from": { "training": "lora", "dataset": "sft", "dataset_product": "sha256:00" },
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
    std::fs::create_dir_all(dir.join("lora")).unwrap();
    let candidate = json!({
        "schema": "splinter.candidate/1", "name": "lora", "kind": "adapter",
        "base": "brain:Qwen/Qwen3-0.6B", "artifacts": [], "dataset": Digest::of(b"sft"),
        "method": "lora", "params": { "rank": 8, "steps": 20 }, "trainer": "brain served-train",
        "seed": 5, "report": { "base_digest": Digest::sha256_of(b"base") },
        "served_as": "lora", "load_checked": true,
    });
    std::fs::write(dir.join("lora/candidate.json"), candidate.to_string()).unwrap();
    std::fs::create_dir_all(dir.join("sft")).unwrap();
    let file = json!({ "path": "train.jsonl", "digest": Digest::of(b"") });
    let dataset = json!({
        "schema": "splinter.dataset/1", "name": "sft", "objective": "sft",
        "projection": "native-sft", "admission": "verified-success", "target": "brain:Qwen/Qwen3-0.6B",
        "sources": sources, "train": file, "validation": file, "accepted": file, "excluded": file,
        "supervision": file, "waterfall": [], "exclusions": {}, "terms": terms,
    });
    std::fs::write(dir.join("sft/dataset.json"), dataset.to_string()).unwrap();
    std::fs::write(dir.join("sft/train.jsonl"), "{\"messages\": []}\n").unwrap();
    dir.display().to_string()
}

#[test]
fn a_runs_promoted_release_is_exported_and_merged_by_the_same_functions() {
    let scratch = Scratch::new("release-run");
    let ctx = context(&scratch);
    let run = run_release(
        &scratch.0.join("runs/vim"),
        &UsagePolicy::Redistributable.terms("apache-2.0"),
        true,
    );
    let out = scratch.0.join("run-export");
    let export = export_release(&ctx, &run, &out).unwrap();
    assert_eq!(export.release, format!("{run}#release"));
    let ExportedModel::Adapter {
        base_model,
        base_digest,
        ..
    } = &export.model
    else {
        panic!(
            "a run's adapter release exports an adapter: {:?}",
            export.model
        );
    };
    assert_eq!(base_model, "Qwen/Qwen3-0.6B");
    assert_eq!(base_digest, &Digest::sha256_of(b"base"));
    assert_eq!(
        std::fs::read(out.join(ADAPTER_FILE)).unwrap(),
        b"weights of lora"
    );
    let released = read_json(&out.join(RELEASE_FILE));
    assert_eq!(released["release"]["promoted"], "lora");
    assert_eq!(released["candidate"]["method"], "lora");
    let evaluation = read_json(&out.join(EVALUATION_FILE));
    assert_eq!(evaluation["candidates"][0]["decision"], "improved");

    let trainer = Merging::new(true);
    let named = format!("{run}#release");
    let merged = merge(
        &ctx,
        &trainer,
        &named,
        &scratch.0.join("run-merged"),
        &CancelToken::default(),
    )
    .unwrap();
    assert_eq!(
        (merged.release.as_str(), merged.candidate.as_str()),
        (named.as_str(), "lora")
    );
    let (base, adapter) = trainer.asked.lock().unwrap()[0].clone();
    assert_eq!(base, ctx.config().model_store.join("Qwen/Qwen3-0.6B"));
    assert!(adapter.ends_with("release/champion/adapter.safetensors"));

    // A release that kept its champion has no adapter of its own.
    let kept = run_release(
        &scratch.0.join("runs/kept"),
        &UsagePolicy::Redistributable.terms("apache-2.0"),
        false,
    );
    let refused = export_release(&ctx, &kept, &scratch.0.join("kept")).unwrap_err();
    assert!(
        refused.to_string().contains("promoted no candidate"),
        "{refused}"
    );
    // A changed adapter is never exported.
    std::fs::write(
        scratch
            .0
            .join("runs/vim/release/champion/adapter.safetensors"),
        b"x",
    )
    .unwrap();
    let changed = export_release(&ctx, &run, &scratch.0.join("changed")).unwrap_err();
    assert!(changed.to_string().contains("does not match"), "{changed}");
}
