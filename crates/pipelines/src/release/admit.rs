// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on an
// independent, pre-registered verdict, with an alias to roll back along, for
// its clients. If your team needs expertise in safe model release processes,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! A learning-factory run's release taken into the release store
//! (`splinter release admit`).
//!
//! A run's `promotion` stage decides on its own evidence and keeps its
//! champion in the run. Admitting it makes that decision a release like any
//! other: the champion's adapter kept as an artifact under its digest, a
//! manifest whose gate is the run's promotion ([`ReleaseGate::Factory`]) and
//! which states no training summary the run did not measure, the lineage of
//! its candidate and dataset, and the alias moved to it by compare-and-set,
//! so `rollback` moves back along it and a server following the alias swaps
//! onto it.
//!
//! The release is named by the run's record: its candidate is the promoted
//! stage and the digest `champion:RUN` pins, so admitting the same release
//! again stores nothing new and only moves the alias if a process that
//! admitted it died before it did. A release trained on withdrawn data is
//! refused. A full candidate's checkpoint is a directory of files, and a
//! release in the store is one file, so only an adapter is admitted.

use serde::Serialize;
use serde_json::Value;
use splinter_core::release::ReleaseId;
use splinter_core::terms::{Distribution, Terms};
use splinter_factory::promoted::{promoted, PromotedRelease};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_orchestrator::releases::{
    FactoryDataset, FactoryPromotion, Provenance, ReleaseGate, ReleaseManifest, ReleasedArtifact,
    StoredRelease, RELEASE_FORMAT,
};
use splinter_store::artifacts::ArtifactSpec;
use splinter_store::lineage::DatasetLineage;

use crate::withdrawals::list as withdrawals;

/// What to admit, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmitRequest {
    /// The run's release: a run directory (its champion's release) or
    /// `RUN#STAGE`, relative to the working directory or absolute.
    pub run: String,
    /// The alias moved to it.
    pub alias: String,
    /// How widely it may be handed on; unrestricted only when the terms of
    /// its dataset allow every use.
    pub distribution: Distribution,
}

/// What admitting reports.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Admitted {
    /// The release in the store.
    pub release: ReleaseId,
    /// The run's release it was admitted from (`RUN#STAGE`).
    pub run: String,
    /// The promoted candidate.
    pub candidate: String,
    /// The alias.
    pub alias: String,
    /// Where the alias pointed before; `None` when it pointed nowhere.
    pub from: Option<ReleaseId>,
    /// Whether the release was stored by this call (`false`: it was already).
    pub stored: bool,
}

fn refused(why: impl Into<String>) -> OrchestratorError {
    OrchestratorError::Refused(why.into())
}

/// Admits the run's release `request.run` into the release store and moves
/// `request.alias` to it.
///
/// # Errors
/// The run has no release of a promoted candidate, its adapter changed, it
/// is a full candidate, its data is withdrawn, the terms do not allow the
/// distribution asked for, or the alias moved while this was decided.
pub fn admit(ctx: &Context, request: &AdmitRequest) -> Result<Admitted, OrchestratorError> {
    let working_dir = &ctx.config().working_dir;
    let run = promoted(
        working_dir,
        &request.run,
        &splinter_factory::builtins::registry(),
    )
    .map_err(refused)?;
    let name = format!(
        "{}#{}",
        request
            .run
            .split_once('#')
            .map_or(request.run.as_str(), |(r, _)| r),
        run.stage
    );
    let terms = run
        .terms
        .clone()
        .unwrap_or_else(|| Terms::unknown("unstated"));
    refuse_withdrawn(ctx, &run, &terms, &name)?;
    let candidate = candidate_name(&run);
    let store = ctx.releases();
    let from = store.alias(&request.alias)?;
    if let Some(made) = store.of_candidate(&candidate)? {
        return resume(ctx, request, &made, from, name);
    }

    let adapter = run.adapter().ok_or_else(|| {
        refused(format!(
            "{name} promoted a full candidate, whose checkpoint is a directory of files; the \
             release store keeps one file per release, so it leaves the run by `release export` \
             or `publish model` instead"
        ))
    })?;
    let adapter_digest = run
        .champion
        .record
        .adapter_digest
        .clone()
        .ok_or_else(|| refused(format!("{name} records no adapter digest")))?;
    let base_digest = run
        .base_digest
        .clone()
        .ok_or_else(|| refused(format!("{name} records no base digest")))?;
    let kept = ctx.artifacts().put_file(
        adapter,
        &ArtifactSpec::new("adapter", "factory")
            .with_extension(".safetensors")
            .with_sha256(),
    )?;
    if kept.sha256.as_ref() != Some(&adapter_digest) {
        return Err(refused(format!(
            "{name}: the adapter was kept with SHA-256 {:?}, not the {adapter_digest} the run \
             recorded; it changed while it was admitted",
            kept.sha256
        )));
    }

    let promotion = promotion_of(&run, &name)?;
    let dataset = splinter_core::digest::Digest::of(
        format!(
            "factory dataset {} of {name}: {}",
            promotion.dataset.stage, promotion.dataset.product
        )
        .as_bytes(),
    );
    ctx.workspace().record_dataset(
        &dataset,
        &DatasetLineage {
            recipe: serde_json::json!({
                "factory_run": name,
                "stage": promotion.dataset.stage,
                "product": promotion.dataset.product,
            }),
            records: train_records(&run, &promotion.dataset.stage, &name)?,
        },
        &[],
    )?;
    ctx.workspace().record_external_candidate(
        &candidate,
        &[dataset],
        &run.candidate.method,
        None,
    )?;

    let base_model = run.base().model.clone();
    let base = splinter_orchestrator::model_ref::checkpoint_path(ctx.config(), &base_model);
    let manifest = ReleaseManifest {
        format: RELEASE_FORMAT.into(),
        artifact: ReleasedArtifact::Adapter {
            base_model,
            base_digest,
            adapter_digest,
            adapter_artifact: kept.digest,
        },
        parent: None,
        candidate: candidate.clone(),
        // The run's dataset is a product of the run, not one of this state
        // root's datasets: the gate names it.
        datasets: Vec::new(),
        replay: None,
        rehearsal: None,
        training: None,
        gate: ReleaseGate::Factory {
            report: Box::new(promotion),
        },
        metrics: None,
        terms,
        distribution: request.distribution,
        provenance: Provenance {
            base_license: splinter_model::licence::checkpoint_licence(&base),
            ..Provenance::default()
        },
        generation: None,
        created_at: ctx.clock().utc_now(),
    };
    let stored = store.put(&manifest)?;
    store.move_alias(
        &request.alias,
        from.as_ref(),
        &stored.id,
        &ctx.clock().utc_now(),
    )?;
    ctx.repin_policy(&request.alias);
    Ok(Admitted {
        release: stored.id,
        run: name,
        candidate,
        alias: request.alias.clone(),
        from,
        stored: true,
    })
}

/// The candidate a run's release is stored as: the promoted stage and the
/// digest that pins the release's record and weights, so another run's
/// candidate of the same name is another release.
fn candidate_name(run: &PromotedRelease) -> String {
    format!(
        "{}@{}",
        run.record["promoted"].as_str().unwrap_or_default(),
        &run.champion.digest.hex()[..16]
    )
}

/// The run's promotion as its record states it.
fn promotion_of(run: &PromotedRelease, name: &str) -> Result<FactoryPromotion, OrchestratorError> {
    let promoted = run.record["promoted"].as_str().unwrap_or_default();
    let trained = &run.record["trained_from"];
    let field = |key: &str| {
        trained[key]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| refused(format!("{name} records no trained_from.{key}")))
    };
    let evaluations: Vec<Value> = run.record["candidates"]
        .as_array()
        .map(|c| {
            c.iter()
                .filter(|e| e["candidate"].as_str() == Some(promoted))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    Ok(FactoryPromotion {
        run: run.run.display().to_string(),
        stage: run.stage.clone(),
        record: run.champion.digest.clone(),
        candidate: promoted.to_owned(),
        method: run.candidate.method.clone(),
        trainer: run.candidate.trainer.clone(),
        seed: run.candidate.seed,
        params: run.candidate.params.clone(),
        dataset: FactoryDataset {
            stage: field("dataset")?,
            product: field("dataset_product")?,
            sources: sources_of(run),
        },
        evaluations,
    })
}

/// What the run's dataset was built from: its rollout products, or the
/// digest of every session file a `dataset.sessions` stage read.
fn sources_of(run: &PromotedRelease) -> Vec<splinter_core::digest::Digest> {
    run.dataset
        .as_ref()
        .map(|d| d.sources.clone())
        .unwrap_or_default()
}

/// The training records of the run's dataset, counted in its file.
fn train_records(run: &PromotedRelease, stage: &str, name: &str) -> Result<u64, OrchestratorError> {
    let product = run.dataset.as_ref().ok_or_else(|| {
        refused(format!(
            "{name} records no dataset its candidate trained on"
        ))
    })?;
    let path = run.run.join(stage).join(&product.train.path);
    let bytes = std::fs::read(&path).map_err(splinter_orchestrator::error::io(&path))?;
    Ok(bytes
        .split(|b| *b == b'\n')
        .filter(|line| !line.iter().all(u8::is_ascii_whitespace))
        .count() as u64)
}

/// Refuses a release whose dataset holds withdrawn data: built from a
/// withdrawn session file, or under a withdrawn grant.
fn refuse_withdrawn(
    ctx: &Context,
    run: &PromotedRelease,
    terms: &Terms,
    name: &str,
) -> Result<(), OrchestratorError> {
    let withdrawn = withdrawals(ctx)?;
    if withdrawn.covers_terms(terms)
        || sources_of(run)
            .iter()
            .any(|sha| withdrawn.covers_session(sha, terms))
    {
        return Err(refused(format!(
            "{name} was trained on withdrawn data (splinter withdraw list); train again from the \
             base on a dataset built after the withdrawal"
        )));
    }
    Ok(())
}

/// A release admitted before: the alias is moved to it if the process that
/// admitted it died before it did, from the release it was decided against.
fn resume(
    ctx: &Context,
    request: &AdmitRequest,
    made: &StoredRelease,
    from: Option<ReleaseId>,
    name: String,
) -> Result<Admitted, OrchestratorError> {
    if from.as_ref() != Some(&made.id) {
        let history = ctx.releases().alias_history(&request.alias)?;
        if history.iter().any(|(id, _)| id == &made.id) {
            return Err(refused(format!(
                "{name} was admitted as {} and {} has moved on since; move back with `rollback \
                 {} --to {}`",
                made.id, request.alias, request.alias, made.id
            )));
        }
        ctx.releases().move_alias(
            &request.alias,
            from.as_ref(),
            &made.id,
            &ctx.clock().utc_now(),
        )?;
        ctx.repin_policy(&request.alias);
    }
    Ok(Admitted {
        release: made.id.clone(),
        run: name,
        candidate: made.manifest.candidate.clone(),
        alias: request.alias.clone(),
        from,
        stored: false,
    })
}
