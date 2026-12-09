// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments whose every model is
// pinned before anything runs, for its clients. If your team needs expertise
// in reproducible model training, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The models a recipe binds: each role's connection checked, a finished
//! run's champion loaded and pinned, and the connections the run's lock pins.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::champion::{self, Champion};
use crate::connections::{Connection, Connections};
use crate::graph::CompiledPlan;
use crate::recipe::ModelRef;

use super::Reader;

/// Every model role bound: a champion loaded (and its base's connection
/// checked), any other model's connection checked.
pub(super) fn bind_models(
    compiled: &CompiledPlan,
    connections: &Connections,
    repository: &Path,
    registry: &crate::registry::Registry,
    reader: &mut Reader<'_>,
) -> BTreeMap<String, Champion> {
    let mut champions = BTreeMap::new();
    for (role, model) in &compiled.models {
        // A champion of this run is read when its stage has committed.
        if model.champion_in_run().is_some() {
            continue;
        }
        if ModelRef::is_champion(model) {
            match champion::load(repository, model, registry) {
                Ok(found) => {
                    if let Err(e) = connections.bind(&found.record.base) {
                        reader.problems.push(format!("model {role} ({model}): {e}"));
                    }
                    reader.files.insert(model.to_string(), found.digest.clone());
                    champions.insert(model.to_string(), found);
                }
                Err(e) => reader.problems.push(format!("model {role}: {e}")),
            }
        } else if let Err(e) = connections.bind(model) {
            reader.problems.push(format!("model {role}: {e}"));
        }
    }
    champions
}

/// The connections the recipe's models are reached through (a champion's
/// through its base): what a run's lock pins. Another connection of the
/// machine or the repository, added or changed, changes no run, and nor does
/// how wide a connection is asked ([`Connection::slots`] is scheduling).
pub(super) fn used_connections<'c>(
    connections: &'c Connections,
    compiled: &CompiledPlan,
    champions: &BTreeMap<String, Champion>,
) -> BTreeMap<&'c str, Connection> {
    let names: BTreeSet<&str> = compiled
        .models
        .values()
        .map(|m| match champions.get(&m.to_string()) {
            Some(champion) => champion.record.base.connection.as_str(),
            None => m.connection.as_str(),
        })
        .collect();
    connections
        .connections
        .iter()
        .filter(|(name, _)| names.contains(name.as_str()))
        .map(|(name, c)| {
            let pinned = Connection {
                slots: None,
                ..c.clone()
            };
            (name.as_str(), pinned)
        })
        .collect()
}
