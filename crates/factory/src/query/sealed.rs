// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model examinations whose sealed material
// never leaks into what is trained or shown, for its clients. If your team
// needs expertise in protected model evaluation, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Which stages hold sealed exam material: a protected evaluation, whose
//! product (the examiner's signed verdict, item by item where the examiner
//! keeps items, and what it was handed) is the examiner's. Its result says
//! so (`protected: true`); a stage nested under it (its arms, its pinned
//! tasks) is sealed with it. Every stage of a run that read a sealed
//! collection (a final collection sealed after the run began; a run
//! cannot begin on one) is sealed too: its trials are the examiner's
//! tasks.

use std::path::Path;

use super::QueryError;
use crate::run::eval::RESULT_FILE;

/// Refuses `stage` of `run` when it, or a stage it is nested under, is a
/// protected evaluation.
///
/// # Errors
/// [`QueryError::Sealed`], or [`QueryError::Refused`] for a key that leads
/// outside the run.
pub(super) fn refuse(run: &Path, stage: &str) -> Result<(), QueryError> {
    if let Some(collection) = sealed_input(run) {
        return Err(QueryError::Sealed(format!(
            "{stage} (its run read the sealed collection {collection})"
        )));
    }
    let mut prefix = String::new();
    for part in stage.split('/') {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(part);
        let dir = super::stage_dir(run, &prefix)?;
        if is_protected(&dir) {
            return Err(QueryError::Sealed(stage.to_owned()));
        }
    }
    Ok(())
}

/// The sealed collection the run `run` read, by the files its lock pins
/// in the repository it was started from; none when it read none.
fn sealed_input(run: &Path) -> Option<String> {
    let origin: crate::run::RunOrigin =
        serde_json::from_slice(&std::fs::read(run.join(crate::run::ORIGIN_FILE)).ok()?).ok()?;
    let lock: crate::resolve::Lock =
        serde_json::from_slice(&std::fs::read(run.join(crate::run::LOCK_FILE)).ok()?).ok()?;
    lock.files
        .keys()
        .filter(|path| path.ends_with(".yaml") || path.ends_with(".yml"))
        .find(|path| {
            crate::collection::read_file(&origin.repository, path).is_ok_and(|file| file.sealed)
        })
        .cloned()
}

/// Whether the stage view `dir` is a protected evaluation's.
pub(super) fn is_protected(dir: &Path) -> bool {
    std::fs::read(dir.join(RESULT_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|result| {
            result["schema"] == splinter_core::factory::product::EVAL_SCHEMA
                && result["protected"] == true
        })
}
