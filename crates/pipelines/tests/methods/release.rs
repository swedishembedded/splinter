// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A release served without Splinter: an adapter trained by brain on the toy base, released in the release store,
//! exported as a standalone directory and served by plain `brain serve --serve-adapters DIR` on the base, which
//! lists it under the digest the release names and answers with it.

#![allow(clippy::unwrap_used)]

use std::time::{Duration, Instant};

use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::terms::{Distribution, UsagePolicy};
use splinter_core::training::{Regime, TrainingSummary};
use splinter_eval::gate::{Check, GateConfig, GateReport};
use splinter_model::answer::{Answerer, Decoding};
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::server::{start, Launch, Offer};
use splinter_model::LocalWeights;
use splinter_orchestrator::releases::{
    Provenance, ReleaseGate, ReleaseManifest, ReleaseStore, ReleasedArtifact, RELEASE_FORMAT,
};
use splinter_pipelines::release::model::ModelRelease;
use splinter_pipelines::release::standalone::{export, ExportedModel, ADAPTER_FILE};
use splinter_store::artifacts::{ArtifactSpec, ArtifactStore};
use splinter_store::lineage::DatasetLineage;
use splinter_store::workspace::Workspace;
use splinter_store::StateRoot;

use crate::lab::Lab;
use crate::world::split;

/// How long plain brain may take to offer an adapter it finds in its directory.
const OFFER_WAIT: Duration = Duration::from_secs(120);

#[test]
#[ignore = "trains a toy model and starts brain: make test/methods runs it"]
fn a_release_exported_alone_is_served_by_plain_brain() {
    let lab = Lab::new();
    let adapter = lab.warm_adapter(&split().train, 4);

    let root = StateRoot::new(lab.dir.path().join("state"));
    let workspace = Workspace::at(&root);
    let dataset = Digest::of(b"the warm-up records");
    workspace
        .record_dataset(
            &dataset,
            &DatasetLineage {
                recipe: json!({ "view": "sft-final" }),
                records: 1,
            },
            &[],
        )
        .unwrap();
    workspace
        .record_candidate(
            &json!({ "candidate": "warm" }),
            "warm",
            std::slice::from_ref(&dataset),
            "sft",
            None,
        )
        .unwrap();
    let kept = ArtifactStore::new(&workspace, &root)
        .put_file(
            &adapter,
            &ArtifactSpec::new("release", "warm")
                .with_extension(".safetensors")
                .with_sha256(),
        )
        .unwrap();
    let why = "a release the serve spec makes";
    let terms = UsagePolicy::Redistributable.terms("apache-2.0");
    let store = ReleaseStore::new(&workspace, &root);
    let id = store
        .put(&ReleaseManifest {
            format: RELEASE_FORMAT.into(),
            artifact: ReleasedArtifact::Adapter {
                base_model: "toy/chat".into(),
                base_digest: Digest::sha256_of(
                    &std::fs::read(lab.base.join("model.brain.safetensors")).unwrap(),
                ),
                adapter_digest: Digest::sha256_of(&std::fs::read(&adapter).unwrap()),
                adapter_artifact: kept.digest,
            },
            parent: None,
            candidate: "warm".into(),
            datasets: vec![splinter_core::dataset::DatasetId(dataset)],
            replay: None,
            rehearsal: None,
            training: Some(TrainingSummary {
                from: "toy/chat".into(),
                steps: 4,
                rank: 4,
                records: 1,
                regime: Regime::Sft,
                base_score: None,
                tuned_score: None,
                preference: None,
                curve: None,
                record: json!({ "trainer": "brain" }),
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
            distribution: Distribution::Unrestricted,
            provenance: Provenance::default(),
            generation: None,
            created_at: "2026-12-14T12:00:00.000Z".into(),
        })
        .unwrap()
        .id;
    let out = lab.dir.path().join("export");
    let exported = export(
        &ModelRelease::from_store(&store.get(&id).unwrap()).unwrap(),
        &out,
    )
    .unwrap();
    let ExportedModel::Adapter { adapter_digest, .. } = exported.model else {
        panic!("an adapter release exports an adapter");
    };
    drop(store);

    // Plain brain on the base, following the exported directory: no Splinter state, no model store.
    let binary = splinter_orchestrator::Config::from_env()
        .brain_binary
        .unwrap();
    let work = lab.dir.path().join("plain");
    std::fs::create_dir_all(&work).unwrap();
    let mut served = start(
        &Launch {
            binary: &binary,
            work: &work,
            models: &lab.dir.path().join("no-store"),
            base: &lab.base,
            offer: Offer::Directory(&out),
            expected_digest: adapter_digest.as_str(),
            startup: Duration::from_secs(300),
            device: Some("cpu"),
            max_batch: Some(2),
            kv_offload_gb: None,
            kv_cache: None,
            artifact_store: None,
            log: None,
        },
        &splinter_agent::CancelToken::default(),
    )
    .unwrap_or_else(|_| panic!("plain brain did not start on the toy base"));
    let endpoints = BrainEndpoints::new(
        vec![format!("http://{}/v1", served.address)],
        served.key.clone(),
    )
    .unwrap();
    let deadline = Instant::now() + OFFER_WAIT;
    let card = loop {
        let cards = endpoints.list(0).unwrap();
        if let Some(card) = cards
            .into_iter()
            .find(|c| c.adapter_digest.as_deref() == Some(adapter_digest.as_str()))
        {
            break card;
        }
        assert!(
            Instant::now() < deadline,
            "brain never offered the exported adapter: {}",
            served.recent_output()
        );
        std::thread::sleep(Duration::from_millis(250));
    };
    assert!(!card.id.is_empty());
    let answerer = Answerer::request(
        &endpoints,
        &LocalWeights {
            base: lab.base.clone(),
            adapter: Some(out.join(ADAPTER_FILE)),
            context_tokens: Some(256),
        },
        Decoding::Greedy,
    )
    .unwrap();
    let prompt = split().held_out[0].clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    // The request names the adapter by the digest the endpoint lists it under; brain answers on it.
    let reply = runtime.block_on(answerer.ask("", &prompt, 8));
    assert!(
        reply.is_ok(),
        "the exported adapter did not answer: {:?}",
        reply.err()
    );
}
