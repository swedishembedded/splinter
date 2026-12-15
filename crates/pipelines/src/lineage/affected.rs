// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// lineage or deletion obligations for model improvement, you can procure
// our services by sending an email to info@swedishembedded.com.

//! What was made from the data one grant, session file or source covers.
//!
//! The roots are what was taken in under the name: every stored source it
//! covers (by id, or by the grant its terms state), every experience whose
//! intake statement it covers, and every release a learning-factory run made
//! whose dataset read a session file it covers (or came under its grant).
//! A source or experience an erasure took out is a root by the lineage
//! metadata the erasure recorded, so the answer stays the same after the
//! records are gone. From the roots the lineage graph is walked down, and
//! every dataset, candidate and release reached is reported. The answer is
//! derived from the stores on every call, like the rest of lineage, so it
//! holds for datasets made before any withdrawal as well as after.

use std::collections::{BTreeSet, VecDeque};

use serde::Serialize;
use splinter_core::annotation::AnnotationBody;
use splinter_core::withdrawal::Withdrawn;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;

use super::graph::Graph;
use super::{load, NodeKind};

/// What descends from the data a name covers; each list sorted, each id
/// once.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Affected {
    /// The grant, session file or source asked about.
    pub named: Option<Withdrawn>,
    /// The stored sources it covers.
    pub sources: Vec<String>,
    /// The experiences taken in under it or grounded in its sources.
    pub experiences: Vec<String>,
    /// The stored datasets holding records of it.
    pub datasets: Vec<String>,
    /// The candidates trained on those datasets, or from a release that was.
    pub candidates: Vec<String>,
    /// The releases made from those candidates, or continuing a release that
    /// was.
    pub releases: Vec<String>,
}

impl Affected {
    /// Whether no dataset, candidate or release was made from it.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.datasets.is_empty() && self.candidates.is_empty() && self.releases.is_empty()
    }
}

/// Every dataset, candidate and release made from data `named` covers, with
/// the sources and experiences the walk started from.
pub fn affected(ctx: &Context, named: &Withdrawn) -> Result<Affected, OrchestratorError> {
    ctx.workspace().refresh()?;
    let graph = load::load(ctx)?;
    affected_in(ctx, &graph, std::slice::from_ref(named))
}

/// [`affected`] for several names at once over an already loaded `graph`:
/// what any of them covers. `named` is reported only for a single name.
fn affected_in(
    ctx: &Context,
    graph: &Graph,
    named: &[Withdrawn],
) -> Result<Affected, OrchestratorError> {
    let mut roots: Vec<String> = Vec::new();
    let sources = ctx.sources();
    for id in sources.list()? {
        let source = sources.get_source(&id)?;
        if named
            .iter()
            .any(|n| n.covers_source(&source.id, source.terms.as_ref()))
        {
            roots.push(id.as_str().to_string());
        }
    }
    let erasures = ctx.workspace().erasures()?;
    for source in erasures.iter().flat_map(|r| &r.sources) {
        if named.iter().any(|n| source.covered_by(n)) {
            roots.push(source.id.as_str().to_string());
        }
    }
    let covered_sources: BTreeSet<String> = roots.iter().cloned().collect();
    for experience in erasures.iter().flat_map(|r| &r.experiences) {
        if named
            .iter()
            .any(|n| experience.covered_by(n, |source| covered_sources.contains(source.as_str())))
        {
            roots.push(experience.id.as_str().to_string());
        }
    }
    let experiences = ctx.experiences();
    for id in experiences.list()? {
        let notes = experiences.annotations(&id)?;
        let taken = notes.annotations.iter().any(|note| match &note.body {
            AnnotationBody::Intake {
                terms,
                session_sha256,
                ..
            } => named
                .iter()
                .any(|n| n.covers_session(session_sha256, terms)),
            _ => false,
        });
        if taken {
            roots.push(id.as_str().to_string());
        }
    }
    let releases = ctx.releases();
    for id in releases.list()? {
        let manifest = releases.manifest(&id)?;
        let Some(run) = manifest.gate.factory() else {
            continue;
        };
        if named.iter().any(|n| {
            n.covers_terms(&manifest.terms)
                || run
                    .dataset
                    .sources
                    .iter()
                    .any(|sha| n.covers_session(sha, &manifest.terms))
        }) {
            roots.push(id.0.as_str().to_string());
        }
    }

    let mut reached: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = roots.into_iter().collect();
    while let Some(id) = queue.pop_front() {
        if !reached.insert(id.clone()) {
            continue;
        }
        for (_, below) in graph.down(&id) {
            if !reached.contains(&below) {
                queue.push_back(below);
            }
        }
    }

    let mut out = Affected {
        named: match named {
            [one] => Some(one.clone()),
            _ => None,
        },
        ..Affected::default()
    };
    for id in reached {
        let list = match graph.node(&id).map(|node| node.kind) {
            Some(NodeKind::Source) => &mut out.sources,
            Some(NodeKind::Experience) => &mut out.experiences,
            Some(NodeKind::Dataset) => &mut out.datasets,
            Some(NodeKind::Candidate) => &mut out.candidates,
            Some(NodeKind::Release) => &mut out.releases,
            _ => continue,
        };
        list.push(id);
    }
    Ok(out)
}
