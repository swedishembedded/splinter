// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets that admit only what the
// people and policies curating them accepted, every exclusion named, for its
// clients. If your team needs expertise in curated fine-tuning data from
// agent experience, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A curation policy as a dataset's source: the review queue of the policy
//! over every trial the specification's sources hold, read once; its
//! accepted decisions (a person's approval, or a proposal a person
//! accepted, which writes one) are the trials the dataset admits, and the
//! snapshot records the policy's version and every trace it accepted.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use super::gather::GatheredRun;
use crate::curation::grading::PolicyRef;
use crate::curation::queue::Group;
use crate::refine::TrialName;
use crate::run::dataset::screen::Curated;
use crate::view::read_trials;

/// The curation policy a snapshot admitted by, and what it accepted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurationSource {
    /// The policy: its name, version and the digest of its file as read.
    pub policy: PolicyRef,
    /// The traces its review queue accepted among the sources' trials,
    /// sorted.
    pub accepted: Vec<Digest>,
}

/// Every trial of the source stages of `runs`, as the review queue names
/// them.
fn trials_of(runs: &[GatheredRun]) -> Result<Vec<TrialName>, String> {
    let mut out = Vec::new();
    for run in runs {
        for stage in &run.stages {
            let view = run.dir.join(&stage.stage);
            for trial in read_trials(&view).map_err(|e| e.to_string())? {
                let trial = trial.map_err(|e| e.to_string())?;
                let slot = trial.slot.to_string();
                if stage.slots.as_ref().is_some_and(|s| !s.contains(&slot)) {
                    continue;
                }
                out.push(TrialName {
                    run: run.dir.clone(),
                    stage: stage.stage.clone(),
                    slot,
                });
            }
        }
    }
    Ok(out)
}

/// The review queue of the curation policy `policy` of `project` over the
/// trials of `runs`: what the projection admits by, and what the snapshot
/// records of it.
pub(super) fn curated(
    project: &std::path::Path,
    policy: &str,
    runs: &[GatheredRun],
) -> Result<(Curated, CurationSource), String> {
    let (read, _) = crate::curate::curation_policy(project, policy)
        .map_err(|e| format!("curation policy {policy}: {e}"))?;
    let selection = trials_of(runs)?;
    let queue = crate::curate::queue(project, policy, &selection)
        .map_err(|e| format!("the review queue of {policy}: {e}"))?;
    let mut accepted = BTreeSet::new();
    let mut standing = BTreeMap::new();
    for entry in queue.entries {
        if entry.group == Group::Approved {
            accepted.insert(entry.trace);
        } else {
            let group = serde_json::to_value(entry.group)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            standing.insert(entry.trace, group);
        }
    }
    let reference = read.reference();
    Ok((
        Curated {
            policy: format!("{} v{}", reference.name, reference.version),
            accepted: accepted.clone(),
            standing,
        },
        CurationSource {
            policy: reference,
            accepted: accepted.into_iter().collect(),
        },
    ))
}
