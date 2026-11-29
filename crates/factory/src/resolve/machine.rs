// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments that run unchanged on a
// laptop and on a cluster, for its clients. If your team needs expertise in
// scheduling model-training workloads, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A recipe resolved on this machine: its operators granted what the
//! machine grants them, and its stages scheduled as the machine says where
//! the recipe says nothing ([`crate::machine_config::Execution`]).

use std::collections::BTreeMap;
use std::path::Path;

use crate::connections::Connections;
use crate::graph::CompiledStage;
use crate::ops::{self, names};
use crate::recipe::RecipeError;

use super::{resolve_scheduled, Resolved};

/// [`resolve`] with what this machine grants the repository's operators and
/// how it schedules their work ([`crate::machine_config::Execution`]): a
/// stage whose recipe states no concurrency runs as many at once as the
/// machine says for its operation. Concurrency is no part of a stage's
/// identity, so the same recipe makes the same products on every machine.
///
/// # Errors
/// As [`resolve_in`].
pub fn resolve_on(
    repository: &Path,
    recipe_text: &str,
    connections: Connections,
    machine: &crate::machine_config::MachineConfig,
) -> Result<Resolved, RecipeError> {
    let grants = crate::grants::Grants::from_config(machine);
    let registry = crate::external_op::with_operators(ops::registry(), repository, &grants)
        .map_err(RecipeError)?;
    resolve_scheduled(
        repository,
        recipe_text,
        connections,
        registry,
        &machine.execution.concurrency,
    )
}

/// A fan-out stage's concurrency: the recipe's, else the machine's for its
/// operation, else one at a time.
pub(super) fn scheduled_concurrency(
    stage: &CompiledStage,
    concurrency: &BTreeMap<String, u32>,
) -> u32 {
    match concurrency.get(&stage.operation) {
        Some(n) if stage.foreach.is_some() && !stage.concurrency_stated => *n,
        _ => stage.concurrency,
    }
}

/// A stage's parameters, an attempt stage's `concurrency` the machine's for
/// it where the recipe states none.
pub(super) fn scheduled_params(
    stage: &CompiledStage,
    concurrency: &BTreeMap<String, u32>,
) -> serde_json::Value {
    let mut params = stage.params.clone();
    if stage.operation == names::ATTEMPTS {
        if let (Some(n), Some(map)) = (concurrency.get(&stage.operation), params.as_object_mut()) {
            map.entry("concurrency")
                .or_insert(serde_json::Value::from(*n));
        }
    }
    params
}
