// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that never redo work
// whose inputs did not change, for its clients. If your team needs expertise
// in content-addressed build and experiment systems, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What makes a stage's product reusable: its identity.
//!
//! A stage's identity is the digest of everything its output depends on: the
//! schema of the stage, its resolved parameters, the digests of the products
//! it consumes (by the role each plays), the implementation that computes it
//! and its explicit seed. The key a recipe gives the stage is not among them:
//! it names the product in a run, and a stage renamed is the same stage. Two
//! stages with one identity produce interchangeable products, so a completed
//! one is reused; any change makes a new identity and leaves the old product
//! for whichever run still wants it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::digest::{digest_of, Digest};

/// The schema of a [`StageIdentity`].
pub const STAGE_SCHEMA: &str = "splinter.stage/3";

/// Everything a stage's output depends on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StageIdentity {
    /// Always [`STAGE_SCHEMA`].
    pub schema: String,
    /// The operation the stage runs (`attempt.collect`), with its revision
    /// (`attempt.collect@1`).
    pub operation: String,
    /// The resolved parameters, after defaults and file contents (as their
    /// digests) are substituted.
    pub parameters: Value,
    /// The digests of the products the stage consumes, by the role each
    /// plays (the port it is bound to, `dataset#0`), never by the key of
    /// the stage that made it.
    pub inputs: Vec<(String, Digest)>,
    /// The implementation that computes it: Splinter's version plus any
    /// worker or trainer digest the stage runs.
    pub implementation: String,
    /// The explicit seed, when the stage draws randomness.
    pub seed: Option<u64>,
}

impl StageIdentity {
    /// A stage identity; `inputs` is sorted so their order in a recipe does
    /// not change it.
    #[must_use]
    pub fn new(
        operation: impl Into<String>,
        parameters: Value,
        mut inputs: Vec<(String, Digest)>,
        implementation: impl Into<String>,
        seed: Option<u64>,
    ) -> Self {
        inputs.sort();
        Self {
            schema: STAGE_SCHEMA.into(),
            operation: operation.into(),
            parameters,
            inputs,
            implementation: implementation.into(),
            seed,
        }
    }

    /// The stage's identity digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        digest_of(self)
    }
}
