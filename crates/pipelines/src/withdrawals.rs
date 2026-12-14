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
//! datasets built after it.

use std::collections::BTreeSet;

use serde::Serialize;
use splinter_core::annotation::AnnotationBody;
use splinter_core::digest::Digest;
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
