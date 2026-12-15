// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or deletion obligations for model improvement, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a run does with the withdrawals its controller knows
//! ([`super::Services::withdrawals`]): a `dataset.sessions` stage leaves out
//! the sessions they cover, `model.train` refuses a dataset that holds one,
//! and a champion trained on one is refused.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_core::digest::Digest;
use splinter_core::factory::product::DatasetProduct;
use splinter_core::terms::Terms;
use splinter_core::withdrawal::{Withdrawal, Withdrawals, Withdrawn};
use splinter_knowledge::capture::{session_terms, Secrets};

use super::{stage_error, RunError};
use crate::champion::Champion;
use crate::ops::SessionsDatasetParams;
use crate::session_files::{read_session, session_files};

/// The withdrawals a `dataset.sessions` stage leaves out: the grants and
/// files its parameters list, and every one its controller knows.
pub(crate) fn of_stage(params: &SessionsDatasetParams, known: Option<&Withdrawals>) -> Withdrawals {
    let listed = params
        .withdrawn_grants
        .iter()
        .map(|grant_ref| Withdrawn::Grant {
            grant_ref: grant_ref.clone(),
        })
        .chain(
            params
                .withdrawn_sessions
                .iter()
                .map(|sha256| Withdrawn::Session {
                    sha256: sha256.clone(),
                }),
        )
        .map(|withdrawn| Withdrawal {
            withdrawn,
            at: String::new(),
            reason: String::new(),
        });
    Withdrawals::new(
        listed
            .chain(known.map(|w| w.records().to_vec()).unwrap_or_default())
            .collect(),
    )
}

/// The digest of every session file under `root` that `known` withdraws,
/// by its file or by the grant its usage record states; a file that is no
/// session is left to the stage to report.
pub(crate) fn sessions_under(
    root: &Path,
    known: Option<&Withdrawals>,
    params: &SessionsDatasetParams,
) -> Result<Vec<Digest>, String> {
    let Some(known) = known.filter(|w| !w.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut withdrawn = Vec::new();
    for (name, file) in session_files(root)? {
        let Ok(read) =
            read_session(&file, Secrets::of(false)).map_err(|e| format!("{name}: {e}"))?
        else {
            continue;
        };
        let Ok(terms) = session_terms(&read.trajectory, params.usage_policy) else {
            continue;
        };
        if known.covers_session(&read.sha256, &terms) {
            withdrawn.push(read.sha256);
        }
    }
    withdrawn.sort();
    Ok(withdrawn)
}

/// Refuses training on a dataset `product` that holds withdrawn data: built
/// from a session file a withdrawal names, or under a withdrawn grant.
/// `what` and `name` say which dataset it is.
///
/// # Errors
/// The refusal, naming the dataset and the way on.
pub(crate) fn permit_unwithdrawn(
    withdrawals: Option<&Withdrawals>,
    what: &str,
    name: &str,
    product: &DatasetProduct,
) -> Result<(), String> {
    if holds_withdrawn(withdrawals, product) {
        return Err(format!(
            "{what} ({name}) holds withdrawn data (splinter withdraw list): build it again from \
             sessions taken in after the withdrawal, which leaves it out"
        ));
    }
    Ok(())
}

/// Whether `product` was built from a withdrawn session file or under a
/// withdrawn grant.
pub(crate) fn holds_withdrawn(withdrawals: Option<&Withdrawals>, product: &DatasetProduct) -> bool {
    let Some(withdrawals) = withdrawals.filter(|w| !w.is_empty()) else {
        return false;
    };
    let terms = product
        .terms
        .clone()
        .unwrap_or_else(|| Terms::unknown("unstated"));
    withdrawals.covers_terms(&terms)
        || product
            .sources
            .iter()
            .any(|sha| withdrawals.covers_session(sha, &terms))
}

/// Refuses a champion whose release promoted a candidate trained on
/// withdrawn data: serving it or continuing its adapter keeps what it
/// learned from it.
///
/// # Errors
/// The refusal, naming the champion and the way on; a release record that
/// cannot be read.
fn permit_champion(withdrawals: Option<&Withdrawals>, champion: &Champion) -> Result<(), String> {
    if withdrawals.is_none_or(Withdrawals::is_empty) || champion.record.candidate.is_none() {
        return Ok(());
    }
    let record = champion.release.join(crate::champion::RELEASE_FILE);
    let release: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&record).map_err(|e| format!("{}: {e}", record.display()))?,
    )
    .map_err(|e| format!("{}: {e}", record.display()))?;
    let Some(dataset) = release["trained_from"]["dataset"].as_str() else {
        return Ok(());
    };
    let Some(run) = champion.release.parent() else {
        return Ok(());
    };
    let path = run.join(dataset).join(crate::view::DATASET_FILE);
    let product: DatasetProduct = serde_json::from_slice(
        &std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    if holds_withdrawn(withdrawals, &product) {
        return Err(format!(
            "{} was trained on withdrawn data (splinter withdraw list) and serving or continuing \
             it keeps what it learned; name a champion trained from the base on data built \
             after the withdrawal",
            champion.reference
        ));
    }
    Ok(())
}

/// Refuses the run when one of its `champions` was trained on withdrawn
/// data: it is neither served nor continued, and nothing is spent on it.
///
/// # Errors
/// The first refusal, as the champion's model's.
pub(crate) fn permit_champions(
    withdrawals: Option<&Withdrawals>,
    champions: &BTreeMap<String, Champion>,
) -> Result<(), RunError> {
    for (reference, champion) in champions {
        permit_champion(withdrawals, champion)
            .map_err(|why| stage_error(&format!("_models/{reference}"), why))?;
    }
    Ok(())
}
