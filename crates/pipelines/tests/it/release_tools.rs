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
//!   a directory that holds files, and never for a full checkpoint.
//! * A merge goes through the trainer (brain's merge job), its weights are
//!   checked against the digest the trainer reported, and its record names
//!   the release and candidate.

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
use splinter_model::train::{Trained, TrainedPreference};
use splinter_orchestrator::releases::{
    Provenance, ReleaseGate, ReleaseManifest, ReleasedArtifact, RELEASE_FORMAT,
};
use splinter_orchestrator::{Context, OrchestratorError};
use splinter_pipelines::release::merge::{merge, MERGED_FILE};
use splinter_pipelines::release::standalone::{
    export_adapter, ADAPTER_FILE, ADAPTER_MANIFEST_FILE, EVALUATION_FILE, RELEASE_FILE,
};
use splinter_pipelines::release::{rollback, RollbackRequest};
use splinter_pipelines::train::{ModelCheckpoint, TrainPlan, Trainer};
use splinter_store::artifacts::ArtifactSpec;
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
/// for `distribution`, with `record` as its trainer's record.
pub(crate) fn release_with(
    ctx: &Context,
    name: &str,
    parent: Option<&ReleaseId>,
    full: bool,
    terms: Terms,
    distribution: Distribution,
    record: Value,
) -> ReleaseId {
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
        training: TrainingSummary {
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
        },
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
        provenance: Provenance::default(),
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
    let [_, _, third] = lineage(&ctx);
    let out = scratch.0.join("export");
    let export = export_adapter(&ctx, ALIAS, &out).unwrap();
    assert_eq!(export.release, third);
    let stored = ctx.releases().get(&third).unwrap();
    assert_eq!(
        std::fs::read(out.join(ADAPTER_FILE)).unwrap(),
        std::fs::read(&stored.artifact).unwrap()
    );
    let manifest = read_json(&out.join(ADAPTER_MANIFEST_FILE));
    assert_eq!(manifest["adapter"], ADAPTER_FILE);
    assert_eq!(manifest["digest"], export.adapter_digest.as_str());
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

    assert!(
        export_adapter(&ctx, ALIAS, &out).is_err(),
        "out holds files"
    );
    let full = release(&ctx, "full", None, true);
    let refused = export_adapter(&ctx, &full.0.hex()[..12], &scratch.0.join("full")).unwrap_err();
    assert!(refused.to_string().contains("full checkpoint"), "{refused}");
}

/// A trainer that merges by writing a checkpoint of the adapter's bytes,
/// and reports a digest of them, or a wrong one.
struct Merging {
    honest: bool,
    asked: Mutex<Vec<(std::path::PathBuf, std::path::PathBuf)>>,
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
        })
    }
}

#[test]
fn a_merge_goes_through_the_trainer_and_is_related_to_its_release() {
    let scratch = Scratch::new("release-merge");
    let ctx = context(&scratch);
    let [_, _, third] = lineage(&ctx);
    let trainer = Merging {
        honest: true,
        asked: Mutex::new(Vec::new()),
    };
    let out = scratch.0.join("merged");
    let merged = merge(&ctx, &trainer, ALIAS, &out, &CancelToken::default()).unwrap();
    assert_eq!(merged.release, third);
    assert_eq!(merged.candidate, "third");
    let (base, adapter) = trainer.asked.lock().unwrap()[0].clone();
    assert_eq!(base, ctx.config().policy_base);
    assert_eq!(adapter, ctx.releases().get(&third).unwrap().artifact);
    let record = read_json(&out.join(MERGED_FILE));
    assert_eq!(record["release"], json!(third));
    assert_eq!(record["weights_digest"], json!(merged.weights_digest));

    let lying = Merging {
        honest: false,
        asked: Mutex::new(Vec::new()),
    };
    let refused = merge(
        &ctx,
        &lying,
        ALIAS,
        &scratch.0.join("lying"),
        &CancelToken::default(),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("brain reported"), "{refused}");
    assert!(
        merge(&ctx, &trainer, ALIAS, &out, &CancelToken::default()).is_err(),
        "out exists"
    );
}
