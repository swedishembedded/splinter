// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment runs whose every model is pinned
// by what it is, not where it is served, for its clients. If your team needs
// expertise in reproducible machine-learning experiments, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A stage's model roles as a run reaches them: the binding an identity sees
//! (a champion by its content), and the binding a call is made to (a
//! champion served through the trainer).

use splinter_core::factory::execution::ModelBinding;

use super::{stage_error, Factory, RunError};
use crate::champion::Champion;
use crate::recipe::ModelRef;
use crate::recipe::CHAMPION;

impl Factory<'_> {
    /// The champion `model` names, if it names one: a finished run's, read
    /// when the recipe was resolved, or one of this run's own release stages
    /// (`champion:.#STAGE`), read from its committed product the first time
    /// a stage asks (the compiler made every such stage wait for it).
    pub(crate) fn champion(
        &self,
        key: &str,
        model: &ModelRef,
    ) -> Result<Option<Champion>, RunError> {
        if let Some(found) = self.resolved.champions.get(&model.to_string()) {
            return Ok(Some(found.clone()));
        }
        if model.champion_in_run().is_none() {
            return Ok(None);
        }
        let mut own = self
            .own_champions
            .lock()
            .map_err(|_| stage_error(key, "the champions of this run are poisoned"))?;
        if let Some(found) = own.get(&model.to_string()) {
            return Ok(Some(found.clone()));
        }
        let found = crate::champion::load(&self.run, model, &self.resolved.registry)
            .map_err(|e| stage_error(key, e))?;
        own.insert(model.to_string(), found.clone());
        Ok(Some(found))
    }
}

/// The binding a stage's identity sees for `model`, and the champion it is:
/// a connection's model as named; a champion as its base's connection and
/// its digest, since the id it is served under is the server's to choose.
pub(crate) fn binding_of(
    factory: &Factory<'_>,
    key: &str,
    model: &ModelRef,
) -> Result<(ModelBinding, Option<Champion>), RunError> {
    let Some(champion) = factory.champion(key, model)? else {
        let binding = factory
            .resolved
            .connections
            .bind(model)
            .map_err(|e| stage_error(key, e))?;
        return Ok((binding, None));
    };
    let mut binding = factory
        .resolved
        .connections
        .bind(&champion.record.base)
        .map_err(|e| stage_error(key, e))?;
    // By content, not by where its run is: the same champion is the same input.
    binding.model = format!("{CHAMPION}@{}", champion.digest.hex());
    Ok((binding, Some(champion)))
}

/// `binding` as a model is reached: itself, or the champion it is, served
/// from its base and adapter through the trainer.
pub(crate) fn serve(
    factory: &Factory<'_>,
    key: &str,
    binding: &ModelBinding,
    champion: Option<&Champion>,
) -> Result<ModelBinding, RunError> {
    let Some(champion) = champion else {
        return Ok(binding.clone());
    };
    let trainer = factory
        .services
        .trainer
        .ok_or_else(|| stage_error(key, "a champion is served through the trainer"))?;
    let id = trainer
        .serve(&champion.record.base, champion.adapter.as_deref())
        .map_err(|e| stage_error(key, e))?;
    Ok(ModelBinding {
        model: id,
        ..binding.clone()
    })
}

/// `binding`, the connection of the model role `model`, served from the
/// candidate committed at `view` through the trainer: its adapter on
/// `model`, or the full model the trainer installed it as. The candidate
/// must have been trained from `model`, which is not a champion.
pub(crate) fn serve_candidate(
    factory: &Factory<'_>,
    key: &str,
    model: &ModelRef,
    binding: &ModelBinding,
    view: &std::path::Path,
) -> Result<ModelBinding, RunError> {
    let candidate = super::training::candidate_of(view)?;
    if candidate.base != model.to_string() {
        return Err(stage_error(
            key,
            format!(
                "the candidate was trained from {}, not from the base {model}",
                candidate.base
            ),
        ));
    }
    let (served, adapter) = super::training::served_from(view, &candidate, model)
        .map_err(|why| stage_error(key, format!("the candidate {why}")))?;
    if candidate.kind == splinter_core::factory::product::CandidateKind::Adapter
        && adapter.is_none()
    {
        return Err(stage_error(key, "the candidate holds no adapter file"));
    }
    let trainer = factory
        .services
        .trainer
        .ok_or_else(|| stage_error(key, "a candidate is served through the trainer"))?;
    let id = trainer
        .serve(&served, adapter.as_deref())
        .map_err(|e| stage_error(key, e))?;
    Ok(ModelBinding {
        model: id,
        ..binding.clone()
    })
}
