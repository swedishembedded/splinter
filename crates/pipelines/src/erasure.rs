// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, including erasure of what a customer withdrew, for its clients.
// If your team needs expertise in deletion obligations for model
// improvement, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Erasing what every recorded withdrawal covers (`splinter withdraw
//! erase`).
//!
//! [`plan`] lists it from the stores: every source a withdrawal covers (the
//! session copies), every experience taken in under it or grounded in such
//! a source, every dataset holding either (its records file), and the
//! releases trained on such data, which are flagged and left in place.
//! [`erase`] erases the sources, experiences and records files physically
//! ([`splinter_store::erasure`]) and keeps the withdrawals and the lineage
//! metadata, with an [`ErasureRecord`] of what it took out (ids, terms,
//! session and content digests, no content) so `withdraw affected` still
//! reaches what descended from it. Nothing is unlearned: a release trained on the data stays as it
//! was and is never continued. Copies outside the state root (archives,
//! exports, published models) are beyond its reach.

use serde::Serialize;
use splinter_core::annotation::AnnotationBody;
use splinter_core::dataset::DatasetId;
use splinter_core::experience::ExperienceId;
use splinter_core::release::ReleaseId;
use splinter_core::source::SourceId;
use splinter_core::withdrawal::{ErasedExperience, ErasedSource, ErasureRecord};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_store::erasure::{Erasure, StoreErased};

use crate::withdrawals::{list, Held};

/// What the copies outside the state root are, for the report.
pub const BEYOND_REACH: &str = "archives taken before the erasure, exports and published models \
     are outside the state root and keep what they hold";

/// What an erasure would take, or took.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ErasurePlan {
    /// The sources a withdrawal covers.
    pub sources: Vec<SourceId>,
    /// The experiences taken in under a withdrawal or grounded in a
    /// withdrawn source.
    pub experiences: Vec<ExperienceId>,
    /// The datasets whose records file holds withdrawn data.
    pub datasets: Vec<DatasetId>,
    /// The releases trained on withdrawn data: flagged, never continued, not
    /// erased.
    pub releases: Vec<ReleaseId>,
}

impl ErasurePlan {
    /// Whether nothing is to be erased.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty() && self.experiences.is_empty() && self.datasets.is_empty()
    }
}

/// What `withdraw erase` reports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ErasureReport {
    /// What is (or was) erased.
    pub plan: ErasurePlan,
    /// What the stores did; `None` for a plan only.
    pub erased: Option<StoreErased>,
    /// What the erasure cannot reach.
    pub beyond_reach: &'static str,
}

/// Everything the recorded withdrawals cover that is still stored.
///
/// # Errors
/// A store cannot be read.
pub fn plan(ctx: &Context) -> Result<ErasurePlan, OrchestratorError> {
    let withdrawals = list(ctx)?;
    let mut plan = ErasurePlan::default();
    if withdrawals.is_empty() {
        return Ok(plan);
    }
    let sources = ctx.sources();
    for id in sources.list()? {
        let source = sources.get_source(&id)?;
        if withdrawals.covers_source(&source.id, source.terms.as_ref()) {
            plan.sources.push(id);
        }
    }
    let experiences = ctx.experiences();
    for id in experiences.list()? {
        let taken = experiences
            .annotations(&id)?
            .annotations
            .iter()
            .any(|note| match &note.body {
                AnnotationBody::Intake {
                    terms,
                    session_sha256,
                    ..
                } => withdrawals.covers_session(session_sha256, terms),
                _ => false,
            });
        let grounded = experiences
            .get(&id)?
            .evidence
            .iter()
            .filter_map(|span| span.part.as_ref())
            .any(|part| {
                plan.sources.contains(&part.source) || withdrawals.covers_source(&part.source, None)
            });
        if taken || grounded {
            plan.experiences.push(id);
        }
    }
    let mut held = Held::new(ctx)?;
    let artifacts = ctx.artifacts();
    for id in ctx.datasets().list()? {
        let records = ctx.datasets().manifest(&id)?.dataset;
        if !artifacts.written_off(&records)? && held.dataset(&id)? {
            plan.datasets.push(id);
        }
    }
    for id in ctx.releases().list()? {
        if held.release(&id)? {
            plan.releases.push(id);
        }
    }
    Ok(plan)
}

/// Lists what the recorded withdrawals cover and, with `apply`, erases it.
///
/// Erasing a packed database repacks it, after which `ctx`'s database
/// handle names the old files: the caller opens a new context to go on.
///
/// # Errors
/// A store cannot be read or written, or the repack was refused (see
/// [`splinter_store::workspace::Workspace::erase`]).
pub fn erase(ctx: &Context, apply: bool) -> Result<ErasureReport, OrchestratorError> {
    let plan = plan(ctx)?;
    let erased = if apply && !plan.is_empty() {
        let mut artifacts = Vec::with_capacity(plan.datasets.len());
        for id in &plan.datasets {
            let records = ctx.datasets().manifest(id)?.dataset;
            artifacts.push((
                records,
                format!("the records file of dataset {id}, which held withdrawn data"),
            ));
        }
        // Recorded first: a crash before the erasure finishes leaves a record
        // naming records still stored, which lineage reads the same way.
        ctx.workspace().put_erasure(&record_of(ctx, &plan)?)?;
        Some(ctx.workspace().erase(&Erasure {
            experiences: plan.experiences.clone(),
            sources: plan.sources.clone(),
            artifacts,
        })?)
    } else {
        None
    };
    Ok(ErasureReport {
        plan,
        erased,
        beyond_reach: BEYOND_REACH,
    })
}

/// The lineage metadata of what `plan` erases, read before it is gone.
fn record_of(ctx: &Context, plan: &ErasurePlan) -> Result<ErasureRecord, OrchestratorError> {
    let mut record = ErasureRecord {
        at: ctx.clock().utc_now(),
        ..ErasureRecord::default()
    };
    for id in &plan.sources {
        let source = ctx.sources().get_source(id)?;
        record.sources.push(ErasedSource {
            id: source.id,
            terms: source.terms,
            contents: source.parts.into_iter().map(|p| p.content).collect(),
        });
    }
    let experiences = ctx.experiences();
    for id in &plan.experiences {
        let intakes = experiences
            .annotations(id)?
            .annotations
            .into_iter()
            .filter_map(|note| match note.body {
                AnnotationBody::Intake {
                    terms,
                    session_sha256,
                    ..
                } => Some((session_sha256, terms)),
                _ => None,
            })
            .collect();
        let mut sources: Vec<SourceId> = experiences
            .get(id)?
            .evidence
            .into_iter()
            .filter_map(|span| span.part.map(|part| part.source))
            .collect();
        sources.sort();
        sources.dedup();
        record.experiences.push(ErasedExperience {
            id: id.clone(),
            intakes,
            sources,
        });
    }
    Ok(record)
}
