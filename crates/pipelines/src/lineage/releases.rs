// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that can be traced back to
// every byte they were trained on, for its clients. If your team needs
// expertise in auditable machine-learning releases, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Every release of the state root with the lineage it came by.

use serde::Serialize;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;

use super::{lineage, Direction, Lineage, LineageRequest};
use crate::release::{list, ReleaseLine};

/// One release with where it came from.
#[derive(Clone, Debug, Serialize)]
pub struct ReleaseChain {
    /// The release, as `release list` shows it.
    pub release: ReleaseLine,
    /// Its lineage walked up, as `splinter lineage ID --up` walks it.
    pub lineage: Lineage,
}

/// What `release list --lineage` reports.
#[derive(Clone, Debug, Serialize)]
pub struct ReleaseChains {
    /// Every release, oldest first.
    pub releases: Vec<ReleaseChain>,
}

/// Every release under the state root, oldest first, each with its lineage
/// walked up to at most `depth` edges (to the end when `None`): the
/// candidate, dataset, training and sources it came from.
///
/// # Errors
/// The release store cannot be read, or a release's lineage cannot be
/// walked.
pub fn releases(ctx: &Context, depth: Option<usize>) -> Result<ReleaseChains, OrchestratorError> {
    let releases = list(ctx)?
        .releases
        .into_iter()
        .map(|release| {
            let lineage = lineage(
                ctx,
                &LineageRequest {
                    id: release.id.to_string(),
                    direction: Direction::Up,
                    depth,
                },
            )?;
            Ok(ReleaseChain { release, lineage })
        })
        .collect::<Result<_, OrchestratorError>>()?;
    Ok(ReleaseChains { releases })
}
