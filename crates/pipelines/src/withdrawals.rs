// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or deletion obligations for model improvement, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Withdrawing what was taken in, and keeping it out of what is built next.
//!
//! [`withdraw`] records that a grant, a session file or a source is taken
//! back ([`splinter_core::withdrawal`]). [`withhold_withdrawn`] is what a
//! dataset build asks of its corpus: every experience that came from what was
//! withdrawn is taken out before any view reads it, and counted. A withdrawal
//! changes no stored experience, source or dataset, and no model: datasets and
//! models made earlier still hold what they held. What it guarantees is the
//! datasets built after it, and [`Held`]: a dataset or release that holds
//! withdrawn data is found, flagged and never trained on or continued, so
//! the way on is a model trained from the base on data built after.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use splinter_core::annotation::AnnotationBody;
use splinter_core::dataset::DatasetId;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_core::source::SourceId;
use splinter_core::withdrawal::{Withdrawal, Withdrawals, Withdrawn};
use splinter_data::Corpus;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_store::error::StoreError;

/// What recording a withdrawal reports.
#[derive(Clone, Debug, Serialize)]
pub struct Recorded {
    /// The withdrawal as recorded.
    pub withdrawal: Withdrawal,
    /// Its address in the store.
    pub address: Digest,
}

/// Records that `withdrawn` was taken back, for `reason` (may be empty).
/// Recording it again is recorded again, with its own time: a withdrawal is
/// never rewritten.
pub fn withdraw(
    ctx: &Context,
    withdrawn: Withdrawn,
    reason: &str,
) -> Result<Recorded, OrchestratorError> {
    if let Withdrawn::Grant { grant_ref } = &withdrawn {
        if grant_ref.trim().is_empty() {
            return Err(OrchestratorError::Refused(
                "a grant reference is empty".into(),
            ));
        }
    }
    let withdrawal = Withdrawal {
        withdrawn,
        at: ctx.clock().utc_now(),
        reason: reason.trim().to_string(),
    };
    let address = ctx.workspace().put_withdrawal(&withdrawal)?;
    Ok(Recorded {
        withdrawal,
        address,
    })
}

/// Every withdrawal on record, in the order recorded.
pub fn list(ctx: &Context) -> Result<Withdrawals, OrchestratorError> {
    Ok(ctx.workspace().withdrawals()?)
}

/// Takes out of `corpus` every experience that came from what was withdrawn,
/// and returns how many: an observed session's experience whose intake
/// statement is under a withdrawn grant or names a withdrawn file, and one
/// whose evidence lies in a withdrawn source (itself or by its grant).
pub fn withhold_withdrawn(ctx: &Context, corpus: &mut Corpus) -> Result<usize, OrchestratorError> {
    let withdrawals = list(ctx)?;
    if withdrawals.is_empty() {
        return Ok(0);
    }
    let sources = ctx.sources();
    let mut withdrawn_sources: BTreeSet<SourceId> = BTreeSet::new();
    let mut checked: BTreeSet<SourceId> = BTreeSet::new();
    for entry in corpus.entries() {
        for span in &entry.experience.evidence {
            let Some(part) = &span.part else { continue };
            if !checked.insert(part.source.clone()) {
                continue;
            }
            match sources.get_source(&part.source) {
                Ok(found) => {
                    if withdrawals.covers_source(&found.id, found.terms.as_ref()) {
                        withdrawn_sources.insert(found.id);
                    }
                }
                Err(StoreError::UnknownSource(_)) => {
                    if withdrawals.covers_source(&part.source, None) {
                        withdrawn_sources.insert(part.source.clone());
                    }
                }
                Err(other) => return Err(other.into()),
            }
        }
    }
    Ok(corpus.withhold(|entry| {
        let by_intake = entry.notes.iter().any(|note| match &note.body {
            AnnotationBody::Intake {
                terms,
                session_sha256,
                ..
            } => withdrawals.covers_session(session_sha256, terms),
            _ => false,
        });
        by_intake
            || entry
                .experience
                .evidence
                .iter()
                .filter_map(|span| span.part.as_ref())
                .any(|part| withdrawn_sources.contains(&part.source))
    }))
}

/// What still holds withdrawn data, found by walking up from a dataset or a
/// release: the datasets whose records came from what a withdrawal names,
/// and the releases trained on one of them, continuing one, or replaying
/// one. It reads what the stores record, so it answers for what was made
/// before the withdrawal; nothing it finds is changed.
pub struct Held<'c> {
    ctx: &'c Context,
    withdrawals: Withdrawals,
    /// The part contents of every withdrawn source.
    contents: BTreeSet<Digest>,
    datasets: BTreeMap<DatasetId, bool>,
    releases: BTreeMap<ReleaseId, bool>,
}

impl<'c> Held<'c> {
    /// The withdrawals on record in `ctx`, ready to be asked about.
    ///
    /// # Errors
    /// A store cannot be read.
    pub fn new(ctx: &'c Context) -> Result<Self, OrchestratorError> {
        let withdrawals = list(ctx)?;
        let mut contents = BTreeSet::new();
        if !withdrawals.is_empty() {
            let sources = ctx.sources();
            for id in sources.list()? {
                let source = sources.get_source(&id)?;
                if withdrawals.covers_source(&source.id, source.terms.as_ref()) {
                    contents.extend(source.parts.iter().map(|p| p.content.clone()));
                }
            }
            // An erased source's contents are known from its erasure record.
            for erasure in ctx.workspace().erasures()? {
                for source in erasure.sources {
                    if withdrawals.covers_source(&source.id, source.terms.as_ref()) {
                        contents.extend(source.contents);
                    }
                }
            }
        }
        Ok(Self {
            ctx,
            withdrawals,
            contents,
            datasets: BTreeMap::new(),
            releases: BTreeMap::new(),
        })
    }

    /// Whether nothing is withdrawn, so nothing can hold it.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.withdrawals.is_empty()
    }

    /// Whether the stored dataset `id` holds a record of withdrawn data: an
    /// experience taken in under what was withdrawn or grounded in a
    /// withdrawn source, or a withdrawn source's content.
    ///
    /// # Errors
    /// A store cannot be read.
    pub fn dataset(&mut self, id: &DatasetId) -> Result<bool, OrchestratorError> {
        if self.is_empty() {
            return Ok(false);
        }
        if let Some(known) = self.datasets.get(id) {
            return Ok(*known);
        }
        let manifest = self.ctx.datasets().manifest(id)?;
        let mut held = manifest.sources.iter().any(|c| self.contents.contains(c));
        let experiences = self.ctx.experiences();
        for experience in &manifest.experiences {
            if held {
                break;
            }
            // An experience a dataset names is gone only when it was erased,
            // which only withdrawn data is.
            if !experiences.contains(experience)? {
                held = true;
                break;
            }
            let notes = experiences.annotations(experience)?;
            held = notes.annotations.iter().any(|note| match &note.body {
                AnnotationBody::Intake {
                    terms,
                    session_sha256,
                    ..
                } => self.withdrawals.covers_session(session_sha256, terms),
                _ => false,
            }) || experiences
                .get(experience)?
                .evidence
                .iter()
                .filter_map(|span| span.part.as_ref())
                .any(|part| self.source_withdrawn(&part.source));
        }
        self.datasets.insert(id.clone(), held);
        Ok(held)
    }

    /// Whether the source `id` is withdrawn, itself or by the grant its
    /// stored terms name (by its id alone when it is not stored here).
    fn source_withdrawn(&self, id: &SourceId) -> bool {
        match self.ctx.sources().get_source(id) {
            Ok(source) => self
                .withdrawals
                .covers_source(&source.id, source.terms.as_ref()),
            Err(_) => self.withdrawals.covers_source(id, None),
        }
    }

    /// Whether the release `id` holds withdrawn data: trained on a dataset
    /// that does, continuing or replaying a release that does, or
    /// rehearsing a dataset that does.
    ///
    /// # Errors
    /// A store cannot be read.
    pub fn release(&mut self, id: &ReleaseId) -> Result<bool, OrchestratorError> {
        if self.is_empty() {
            return Ok(false);
        }
        if let Some(known) = self.releases.get(id) {
            return Ok(*known);
        }
        // A release names only what existed before it, so the walk ends; the
        // entry guards a corrupt store against looping.
        self.releases.insert(id.clone(), false);
        let manifest = self.ctx.releases().manifest(id)?;
        let mut datasets: Vec<DatasetId> = manifest.datasets.clone();
        datasets.extend(manifest.rehearsal.iter().map(|r| r.dataset.clone()));
        let mut releases: Vec<ReleaseId> = manifest.parent.iter().cloned().collect();
        for source in manifest.replay.iter().flat_map(|r| &r.sources) {
            releases.push(source.release.clone());
            datasets.extend(source.datasets.iter().cloned());
        }
        // A factory run's release names its dataset by the run's product: the
        // session files it read, and the terms they came under.
        let mut held = manifest.gate.factory().is_some_and(|run| {
            self.withdrawals.covers_terms(&manifest.terms)
                || run
                    .dataset
                    .sources
                    .iter()
                    .any(|sha| self.withdrawals.covers_session(sha, &manifest.terms))
        });
        for dataset in &datasets {
            if held {
                break;
            }
            held = self.dataset(dataset)?;
        }
        if !held {
            for release in &releases {
                if self.release(release)? {
                    held = true;
                    break;
                }
            }
        }
        self.releases.insert(id.clone(), held);
        Ok(held)
    }

    /// Refuses training on withdrawn data: a dataset that holds it, or
    /// continuing a release that does. The refusal names what holds it and
    /// the way out: a dataset built again (a build after the withdrawal
    /// leaves it out) and training from the base model. Nothing is
    /// unlearned: a model that holds withdrawn data is left behind, not
    /// edited.
    ///
    /// # Errors
    /// [`OrchestratorError::Refused`] naming what holds withdrawn data; a
    /// store that cannot be read.
    pub fn refuse_training(
        &mut self,
        datasets: &[DatasetId],
        parent: Option<&ReleaseId>,
    ) -> Result<(), OrchestratorError> {
        for dataset in datasets {
            if self.dataset(dataset)? {
                return Err(OrchestratorError::Refused(format!(
                    "dataset {dataset} holds records of withdrawn data (splinter withdraw \
                     list); build the dataset again, which leaves them out, and train on that"
                )));
            }
        }
        if let Some(parent) = parent {
            if self.release(parent)? {
                return Err(OrchestratorError::Refused(format!(
                    "release {parent} was trained on withdrawn data (splinter withdraw list) \
                     and continuing it keeps what it learned; train from the base model on a \
                     dataset built after the withdrawal"
                )));
            }
        }
        Ok(())
    }
}
