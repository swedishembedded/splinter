// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning against a
// training service that serves each policy version it trains, for its
// clients. If your team needs expertise in testing streaming training clients
// against a scripted service, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The versions a scripted streaming run serves under ids of their own
//! (`<published id>-v<version>`): the newest few of a run, and any held, which
//! stay served after the run that published them ended.

// Test support: a poisoned lock is the failure report.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use serde_json::Value;

use super::Streams;

/// A version of a run the server keeps served under an id of its own.
#[derive(Clone, Debug)]
pub(super) struct ServedVersion {
    /// The id every version of its run is served under.
    pub(super) published: String,
    pub(super) version: u64,
    /// The versions of its run served at most, held ones apart.
    retain: u64,
    held: bool,
}

/// The id a stream document publishes under, and whether what it publishes is weights.
pub(super) fn published(doc: &Value) -> Option<(&str, bool)> {
    match (
        doc["publish_adapter"].as_str(),
        doc["publish_weights"].as_str(),
    ) {
        (Some(id), None) => Some((id, false)),
        (None, Some(id)) => Some((id, true)),
        _ => None,
    }
}

impl Streams {
    /// Serves `version` of `published` under its own id, and lets go of the versions of that run past what it
    /// retains, held ones excepted.
    pub(super) fn serve_version(&self, published: &str, version: u64, retain: u64) {
        let mut served = self.served.lock().unwrap();
        served.insert(
            format!("{published}-v{version}"),
            ServedVersion {
                published: published.to_string(),
                version,
                retain,
                held: false,
            },
        );
        Self::let_go(&mut served, published);
    }

    /// Holds (or lets go of) the version served under `id`, if the server serves it.
    pub(super) fn hold_version(&self, id: &str, held: bool) {
        let mut served = self.served.lock().unwrap();
        let Some(version) = served.get_mut(id) else {
            return;
        };
        version.held = held;
        let published = version.published.clone();
        Self::let_go(&mut served, &published);
    }

    fn let_go(served: &mut BTreeMap<String, ServedVersion>, published: &str) {
        let newest = served
            .values()
            .filter(|v| v.published == published)
            .map(|v| v.version)
            .max()
            .unwrap_or(0);
        served.retain(|_, v| v.published != published || v.held || v.version + v.retain > newest);
    }

    /// Whether the server serves a version under `id`.
    pub(super) fn serves_version(&self, id: &str) -> bool {
        self.served.lock().unwrap().contains_key(id)
    }
}
