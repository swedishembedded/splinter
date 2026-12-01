// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments that run unchanged on a
// laptop and on a cluster, for its clients. If your team needs expertise in
// scheduling model-training workloads, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A recipe resolved on this machine: its operators granted what the
//! machine grants them, its environments' toolchains found where the
//! machine keeps them ([`Mounted`]), and its stages scheduled as the
//! machine says where the recipe says nothing
//! ([`crate::machine_config::Execution`]).

use std::collections::BTreeMap;
use std::path::Path;

use splinter_core::digest::Digest;
use splinter_model::endpoint::DEFAULT_ATTEMPTS_PER_ENDPOINT;

use crate::connections::Connections;
use crate::environment::Environment;
use crate::external_input::BoundInputs;
use crate::graph::CompiledStage;
use crate::machine_config::{Execution, MountGrant};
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
    resolve_bound(
        repository,
        recipe_text,
        connections,
        machine,
        &BoundInputs::default(),
    )
}

/// [`resolve_on`] with the host paths bound to the recipe's path-less
/// inputs ([`crate::bindings`]); a resumed run gives what it recorded.
///
/// # Errors
/// As [`resolve_on`], and an input that is not bound, is missing, holds a
/// symbolic link, or shares a name with another path bound to it.
pub fn resolve_bound(
    repository: &Path,
    recipe_text: &str,
    connections: Connections,
    machine: &crate::machine_config::MachineConfig,
    bound: &BoundInputs,
) -> Result<Resolved, RecipeError> {
    let grants = crate::grants::Grants::from_config(machine);
    let registry = crate::external_op::with_operators(ops::registry(), repository, &grants)
        .map_err(RecipeError)?;
    resolve_scheduled(
        repository,
        recipe_text,
        connections,
        registry,
        &machine.execution,
        &machine.mounts,
        bound,
    )
}

/// A fan-out stage's concurrency: the recipe's, else the machine's for its
/// operation, else the width each endpoint is asked at once where each item
/// asks a model (one request at a time leaves a multi-slot server idle: the
/// fewest slots a connection of the stage's models states, else
/// [`Execution::attempts_per_endpoint`], else
/// [`DEFAULT_ATTEMPTS_PER_ENDPOINT`]) divided by the requests each item asks
/// at once ([`requests_per_item`]), else one at a time. That is the slots a
/// host declares for a model. The item concurrency bounds threads; the
/// requests a server is asked at once are bounded by its slots across every
/// stage of the run ([`splinter_agent::limit::EndpointLimits`]).
pub(super) fn scheduled_concurrency(
    stage: &CompiledStage,
    execution: &Execution,
    slots_of: &dyn Fn(&str) -> Option<u32>,
) -> u32 {
    if stage.foreach.is_none() || stage.concurrency_stated {
        return stage.concurrency;
    }
    match execution.concurrency.get(&stage.operation) {
        Some(n) => *n,
        None if !stage.models.is_empty() => {
            // The narrowest server a stage asks bounds its items: a wider
            // fan-out only queues at it.
            let stated = stage.models.iter().filter_map(|role| slots_of(role)).min();
            let width = stated.unwrap_or_else(|| {
                execution.attempts_per_endpoint.unwrap_or_else(|| {
                    u32::try_from(DEFAULT_ATTEMPTS_PER_ENDPOINT).unwrap_or(u32::MAX)
                })
            });
            width / requests_per_item(stage, width)
        }
        None => stage.concurrency,
    }
}

/// How many requests each item of a fan-out stage asks at once, of the `width`
/// the server decodes together: the stage's own `requests_in_flight`, which a
/// generation item asks as many of as the server has slots when none is
/// stated, and one for every other operation. Items times this never pass the
/// slots, so the requests do not queue at the server.
fn requests_per_item(stage: &CompiledStage, width: u32) -> u32 {
    if stage.operation != crate::task_ops::GENERATE {
        return 1;
    }
    let stated = stage
        .params
        .get("requests_in_flight")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());
    stated.unwrap_or(width).clamp(1, width.max(1))
}

/// A stage's parameters, an attempt stage's `concurrency` the machine's for
/// it where the recipe states none.
pub(super) fn scheduled_params(stage: &CompiledStage, execution: &Execution) -> serde_json::Value {
    let concurrency = &execution.concurrency;
    let mut params = stage.params.clone();
    if stage.operation == names::ATTEMPTS {
        if let (Some(n), Some(map)) = (concurrency.get(&stage.operation), params.as_object_mut()) {
            map.entry("concurrency")
                .or_insert(serde_json::Value::from(*n));
        }
    }
    params
}

/// A toolchain an environment mounts, as this machine has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mounted {
    /// Where it is on this machine: the backend's to bind, no part of any
    /// identity.
    pub path: std::path::PathBuf,
    /// The digest of the files that identify it, by their relative paths:
    /// what a computation that runs with it depends on.
    pub identity: Digest,
}

/// Every toolchain `environments` mount, found by `mounts`; each one this
/// machine grants no mount for, or whose identifying files cannot be read,
/// is a problem.
pub(super) fn mounted(
    environments: &BTreeMap<String, Environment>,
    mounts: &BTreeMap<String, MountGrant>,
    problems: &mut Vec<String>,
) -> BTreeMap<String, Mounted> {
    let mut found = BTreeMap::new();
    for (path, environment) in environments {
        for mount in &environment.machine_mounts {
            if found.contains_key(&mount.name) {
                continue;
            }
            let Some(grant) = mounts.get(&mount.name) else {
                problems.push(format!(
                    "{path}: the machine mount {name} is not one this machine has; \
                     grant it with `splinter config set mounts.{name} '{{path: DIR, identify: [FILE]}}'`",
                    name = mount.name
                ));
                continue;
            };
            let mut identifying = Vec::new();
            for file in &grant.identify {
                match std::fs::read(grant.path.join(file)) {
                    Ok(bytes) => identifying.push((file.clone(), Digest::of(&bytes))),
                    Err(e) => problems.push(format!(
                        "mounts.{}: {} cannot be read ({e})",
                        mount.name,
                        grant.path.join(file).display()
                    )),
                }
            }
            found.insert(
                mount.name.clone(),
                Mounted {
                    path: grant.path.clone(),
                    identity: splinter_core::digest::digest_of(&identifying),
                },
            );
        }
    }
    found
}
