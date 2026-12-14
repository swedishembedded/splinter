// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose cached work survives
// renaming and reorganising an experiment, for its clients. If your team needs
// expertise in content-addressed experiment systems, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A stage's identity as the run computes it: what it consumes named by the
//! role each input plays, never by a key the recipe gives.

use splinter_core::digest::Digest;
use splinter_core::factory::identity::StageIdentity;

use super::Factory;
use crate::graph::Source;
use crate::plan::PlannedStage;

impl Factory<'_> {
    /// The identity of a stage of `consumer` (the key of the stage in the
    /// plan, or of an arm or item of it). An input named by the key of the
    /// stage or recipe input it comes from is renamed by the port of
    /// `consumer` it is bound to (`dataset#0`), so no key a recipe gives a
    /// stage, this one or any before it, is part of what it computes.
    pub(crate) fn identity_of(
        &self,
        operation: &str,
        consumer: &str,
        parameters: serde_json::Value,
        inputs: Vec<(String, Digest)>,
        extra: &str,
        seed: Option<u64>,
    ) -> StageIdentity {
        let planned = self.resolved.plan.stage(consumer);
        let inputs = inputs
            .into_iter()
            .map(|(label, digest)| {
                (
                    planned.map_or(label.clone(), |s| role_of(s, &label)),
                    digest,
                )
            })
            .collect();
        StageIdentity::new(
            operation,
            parameters,
            inputs,
            Factory::implementation(extra),
            seed,
        )
    }

    /// The digest the run pinned the task repository's file `path` at, which
    /// the stage `key` reads.
    pub(crate) fn pinned(&self, key: &str, path: &str) -> Result<Digest, super::RunError> {
        self.resolved
            .lock
            .files
            .get(path)
            .cloned()
            .ok_or_else(|| super::stage_error(key, format!("{path} is not pinned in the lock")))
    }
}

/// The port `label` (a stage or recipe input key) is bound to on `stage`,
/// as `port#index`. A label that is a role already (`port#index`, `item:ID`,
/// `file:PATH`: no key holds `#` or `:`) is kept, whatever stage shares its
/// name.
fn role_of(stage: &PlannedStage, label: &str) -> String {
    if label.contains(['#', ':']) {
        return label.to_owned();
    }
    for (port, sources) in &stage.inputs {
        for (index, source) in sources.iter().enumerate() {
            let bound = match source {
                Source::Stage { stage, .. } => stage == label,
                Source::Input(name) => name == label,
                Source::Item => false,
            };
            if bound {
                return format!("{port}#{index}");
            }
        }
    }
    debug_assert!(
        false,
        "{label} is neither a role nor bound to {}",
        stage.key
    );
    label.to_owned()
}
